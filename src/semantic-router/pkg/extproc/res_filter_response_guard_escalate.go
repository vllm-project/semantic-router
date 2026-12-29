package extproc

import (
	"errors"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// A response_guard rule with action: escalate has a stronger model of the
// decision go on from the answer that ends a turn. Whether a model was up to
// its work shows there, not in the request: the rule's signals read the answer
// against what was asked, and one they find in doubt goes to the model the rule
// names, with the conversation and a note to look at the work, finish it and
// answer. The client gets that answer in place of the first, and the rest of
// the instruction goes on with the model that gave it, as it does with another
// vendor's after a refusal (handOverAfterRefusal). An instruction is escalated
// once: the stronger model's answers are not sent up again.

// escalationNote is the Router's user turn after the first answer. The check
// can be wrong, so it asks for a look at the work before a change to it, and
// the client reads only the answer it asks for.
const escalationNote = "Your last answer was checked against the request, and the check did not pass. The check can be wrong. " +
	"Look at the state of the work as it is now, test it against what the request says, and finish whatever is missing. " +
	"Then give your full answer to the request. It takes the place of your last answer, which nobody has read, " +
	"so do not mention that answer, this message or the check."

// escalationOutcomeTarget is the target of the Replay outcome an escalation
// leaves.
const escalationOutcomeTarget = "response_guard_escalation"

// Why a first answer stands although its second call was made, beside the
// reasons of a call that failed (failedAttempt.replayReason).
const (
	escalationRefused    = terminalReasonProviderRefusal
	escalationEmpty      = "empty_answer"
	escalationUnreadable = "upstream_invalid_response"
)

// answerEscalation is what a guard's escalate rules made of the answer that
// ended a turn: their run over it, the model that gave it, and whether another
// model's answer took its place.
type answerEscalation struct {
	check    *responseGuardRun
	from     string
	answered bool
}

// standing is the escalate rules' run over an answer that stands, which the
// guard's other rules go on with; nil when they read none or it was replaced.
func (e *answerEscalation) standing() *responseGuardRun {
	if e == nil || e.answered {
		return nil
	}
	return e.check
}

// escalates reports whether a rule of the request's guard can have another
// model go on from its answer. None can for the answer of the model it names,
// of a Looper or its hop, or once the instruction has been escalated.
func (r *OpenAIRouter) escalates(ctx *RequestContext) bool {
	if ctx.LooperRequest || ctx.LooperStreamingActive || ctx.Hop != nil || ctx.VSRSelectedDecision == nil {
		return false
	}
	guard, from := requestResponseGuard(ctx), attemptWindowModel(ctx)
	if guard == nil || !slices.ContainsFunc(guard.Rules, func(rule config.ResponseGuardRule) bool { return escalatesFrom(rule, from) }) {
		return false
	}
	owner := ctx.committedSessionDecision
	if owner == nil || owner.SessionID == "" {
		return true
	}
	noted, ok := readHeldFailover(heldFailoverKey(owner.SessionID), r.sessionMemoTTL(), time.Now())
	return !ok || !noted.Escalated || noted.User != owner.UserID || noted.DecisionTurn != owner.DecisionTurn
}

func escalatesFrom(rule config.ResponseGuardRule, model string) bool {
	return rule.Action == config.ResponseGuardEscalate && rule.To != model
}

// readEscalateRules reads the guard's escalate rules over the answer of the
// request's model, in order, and returns the model the first one that is met
// names, or "".
func (r *OpenAIRouter) readEscalateRules(ctx *RequestContext, answer string) string {
	guard, from := requestResponseGuard(ctx), attemptWindowModel(ctx)
	ctx.answerEscalation = &answerEscalation{check: r.newResponseGuardRun(ctx, answer), from: from}
	for index, rule := range guard.Rules {
		if escalatesFrom(rule, from) && ctx.answerEscalation.check.readRule(guard, index) == config.ResponseGuardEscalate {
			return rule.To
		}
	}
	return ""
}

// escalateAnswer has another model go on from first when the guard finds it in
// doubt, and returns that model's answer and what the client reads of it. It
// returns nil when first stands: it does not end its turn, no rule is met, or
// the second call gives nothing. The call that gave first has settled, and the
// second settles as one of its own. The diagnostics past firstDiagnostics
// describe first.
func (r *OpenAIRouter) escalateAnswer(ctx *RequestContext, first *llmprotocol.Response, firstDiagnostics int) (*llmprotocol.Response, []byte) {
	if !llmprotocol.FinalAnswer(*first) || !r.escalates(ctx) {
		return nil, nil
	}
	to := r.readEscalateRules(ctx, semanticAssistantContent(first))
	if to == "" {
		return nil, nil
	}
	// A fallback candidate that gave first takes its session over before
	// another model does.
	r.finishNativeFallbackResponse(ctx, "")
	report := escalationReport{to: to, started: time.Now(), first: escalatedCall{usage: first.Usage, cost: callCostOf(ctx)}}
	budget := ctx.spend.reported()
	// The call runs on a copy of the request's state, which the request takes
	// over with the answer. Without one nothing of the call is left on it.
	call := *ctx
	call.ProtocolDiagnostics = slices.Clip(ctx.ProtocolDiagnostics[:min(firstDiagnostics, len(ctx.ProtocolDiagnostics))])
	request := len(call.ProtocolDiagnostics)
	call.protocolDiagnosticsReported = min(ctx.protocolDiagnosticsReported, request)
	call.TraceContext = principal.Apart(ctx.TraceContext)

	candidate, reason, err := r.goOnFrom(&call, first, to)
	second := call.SemanticResponse
	var body []byte
	if candidate == nil {
		ctx.spend.withdraw(budget)
	} else {
		// The call was paid for, whether or not the client gets its answer.
		report.second.usage = second.Usage
		report.second.cost = r.settleSecondCall(&call, report.first, time.Since(report.started))
		callCostOf(&call).setOn(ctx)
		if reason == "" {
			if body, err = r.encodeSecondAnswer(&call, second); err != nil {
				reason = escalationUnreadable
			}
		}
	}
	report.reason, report.err = reason, err
	ctx.answerEscalation.answered = reason == ""
	r.recordEscalation(ctx, report)
	if reason != "" {
		if candidate != nil {
			recordSessionLastModel(ctx)
		}
		return nil, nil
	}
	call.TraceContext = ctx.TraceContext
	// What both models' requests lose in translation is one loss.
	call.ProtocolDiagnostics = deduplicateReencodedResponseDiagnostics(call.ProtocolDiagnostics, 0, request)
	*ctx = call
	r.recordReplayUpstream(ctx, second)
	r.recordServedModel(ctx, candidate)
	r.handOver(ctx, ctx.answerEscalation.from, candidate.ref, heldFailover{Escalated: true})
	return second, body
}

// goOnFrom asks the model to for the answer in place of first, as the
// response-phase fallback asks a candidate, and has ctx describe that model and
// its answer. The candidate is nil when no answer came, and the reason says why
// the client does not get the one that did.
func (r *OpenAIRouter) goOnFrom(ctx *RequestContext, first *llmprotocol.Response, to string) (*fallbackCandidate, string, error) {
	callCtx := selectionRequestContext(ctx)
	ref := config.ModelRefNamed(ctx.VSRSelectedDecision.ModelRefs, to)
	if bound, _ := nonPortableContextBinding(ctx); bound || ref == nil || !r.heldCandidateServes(ctx, ctx.VSRSelectedDecision, *ref) {
		return nil, "model_cannot_serve", errors.New("the model cannot serve the conversation")
	}
	ctx.VSRSelectedCandidate = ref
	ctx.FallbackRequest = goOnRequest(ctx, first)
	candidate, prepared, err := r.prepareFallbackCandidate(callCtx, ref, ctx, true)
	if err != nil {
		return nil, firstNonEmpty(prepared.Reason, fallbackSkipReason(err)), err
	}
	defer inflight.End(candidate.model, inflight.Begin(candidate.model))
	dispatch := candidate.dispatch
	body, status, err := r.dispatchProviderHTTP(callCtx, ctx, dispatch, providerCall{
		name: "response_guard_escalation", body: candidate.body,
		headers: fallbackRequestHeaders(ctx, dispatch.profile, r.fallbackOrchestratorForContext(ctx)),
		// Bounded as the structured output pass's second call is.
		timeout: r.structuredOutputTimeout(ctx, dispatch),
	})
	if err != nil {
		return nil, failedCandidateAttempt(dispatch, status, body, err).replayReason(), err
	}
	if ctx.BenchmarkInferenceCalls > 0 {
		ctx.BenchmarkInferenceCalls++
	}
	ctx.answeredBy(candidate)
	// Its reasoning is signed for a conversation with the note in it, which the
	// client never sends: a provider that checks refuses the block next turn.
	ctx.withholdReasoning = true
	second, err := r.decodeClientResponse(body, ctx)
	switch {
	case err != nil:
		return nil, escalationUnreadable, err
	case second.Error != nil:
		return candidate, "upstream_error_response", second.Error
	case responseRefused(second):
		return candidate, escalationRefused, nil
	}
	if ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 {
		// The answer the Router keeps carries the identifiers the client reads.
		*second = protocolcodec.AnthropicReplyIdentifiers(dispatch.targetFormat, *second)
	}
	if strings.TrimSpace(semanticAssistantContent(second)) == "" {
		return candidate, escalationEmpty, nil
	}
	return candidate, "", nil
}

// goOnRequest is the request as it was dispatched, then first as the
// assistant's turn and the Router's note as the user's. Another model has no
// use for first's reasoning, and can refuse its signature.
func goOnRequest(ctx *RequestContext, first *llmprotocol.Response) *llmprotocol.Request {
	request := *ctx.SemanticRequest
	if ctx.FallbackRequest != nil {
		request = *ctx.FallbackRequest
	}
	request.Messages = slices.Clone(request.Messages)
	say := func(role llmprotocol.Role, text string) {
		if strings.TrimSpace(text) != "" {
			request.Messages = append(request.Messages, llmprotocol.Message{
				Role: role, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}},
			})
		}
	}
	say(llmprotocol.RoleAssistant, semanticAssistantContent(first))
	say(llmprotocol.RoleUser, escalationNote)
	request.Generation++
	return &request
}

// encodeSecondAnswer renders the answer of an escalation for the client, which
// has received nothing of the first.
func (r *OpenAIRouter) encodeSecondAnswer(ctx *RequestContext, second *llmprotocol.Response) ([]byte, error) {
	second.Generation++ // The provider's bytes have the usage of its call alone.
	// Decoding rendered the answer once and reported what that loses.
	reported := len(ctx.ProtocolDiagnostics)
	defer func() { ctx.ProtocolDiagnostics = ctx.ProtocolDiagnostics[:reported] }()
	if ctx.IsStreamingResponse {
		return r.encodeReplayedStream(ctx, second)
	}
	return r.encodeClientResponse(*second, ctx)
}

// settleSecondCall settles the call that gave ctx its answer at its own
// model's price, and has the answer, the request and its record report what
// both calls used and cost. It returns the second call's cost.
func (r *OpenAIRouter) settleSecondCall(ctx *RequestContext, first escalatedCall, took time.Duration) callCost {
	callCost{}.setOn(ctx)
	r.reportNonStreamingUsage(ctx, took, r.takeNeutralResponseUsage(ctx))
	secondCost := callCostOf(ctx)
	cost := first.cost.plus(secondCost)
	cost.setOn(ctx)

	usage, err := llmprotocol.AddUsage(first.usage, ctx.SemanticResponse.Usage)
	if err != nil {
		usage = llmprotocol.Usage{State: llmprotocol.UsageUnavailable}
	}
	ctx.SemanticResponse.Usage = usage
	both := responseUsageFromSemanticUsage(usage)
	if both.invalid {
		both = responseUsageMetrics{}
	}
	ctx.reasoningTokens = both.reasoningTokens

	// The rates of no one model price both calls, so their record takes the sum
	// of the two costs as a charge, or no price without it.
	recorded := *ctx
	if both.billedCost = nil; cost.known {
		both.billedCost = &cost.amount
	} else {
		recorded.RequestModel = ""
	}
	record := r.buildReplayUsageCost(&recorded, both)
	record.CostAccounting.CostSource = cost.source
	record.ProviderCache = nil // It breaks down the prompt cache of one model.
	if budget := ctx.spend.reported(); budget != nil {
		report := *budget
		record.CostAccounting.Budget = &report
	}
	r.writeRouterReplayUsageCost(ctx, record)
	return secondCost
}

// callCost is what a call cost, at its model's rates or as its provider billed
// it, or what several cost together, known only when each one's is.
type callCost struct {
	amount           float64
	currency, source string
	known            bool
}

func callCostOf(ctx *RequestContext) callCost {
	return callCost{amount: ctx.RequestCost, currency: ctx.RequestCostCurrency, source: ctx.RequestCostSource, known: ctx.RequestCostPriced}
}

func (c callCost) setOn(ctx *RequestContext) {
	ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostSource, ctx.RequestCostPriced = c.amount, c.currency, c.source, c.known
}

func (c callCost) plus(other callCost) callCost {
	if !c.known || !other.known || normalizeReplayCurrency(c.currency) != normalizeReplayCurrency(other.currency) {
		return callCost{}
	}
	c.amount += other.amount
	if c.source != other.source {
		c.source = store.CostSourcePriced
	}
	return c
}

// escalatedCall is what one of an escalation's two calls used and cost.
type escalatedCall struct {
	usage llmprotocol.Usage
	cost  callCost
}

// describe adds what is known of the call to a replay outcome's metadata,
// under names that start with which call it was.
func (call escalatedCall) describe(metadata map[string]string, which string) {
	values := map[string]string{
		"input_tokens": tokenCountText(call.usage.InputTotal), "output_tokens": tokenCountText(call.usage.OutputTotal),
	}
	if call.cost.known {
		values["cost"], values["currency"] = strconv.FormatFloat(call.cost.amount, 'f', -1, 64), call.cost.currency
	}
	for name, value := range values {
		if value != "" {
			metadata[which+"_"+name] = value
		}
	}
}

// escalationReport is how an escalation went.
type escalationReport struct {
	to            string
	started       time.Time
	first, second escalatedCall
	// reason is why the first answer stands, empty when it does not.
	reason string
	err    error
}

// recordEscalation logs an escalation and appends it to the request's replay
// record: answered or kept, with the tokens and cost of each call. What the
// rules read of an answer the client does not get goes before it, under the
// model that gave that answer; what they read of one that stands is part of the
// guard's own outcomes (recordRouterReplayResponseGuard).
func (r *OpenAIRouter) recordEscalation(ctx *RequestContext, report escalationReport) {
	now, from := time.Now().UTC(), ctx.answerEscalation.from
	outcome := routerreplay.Outcome{
		Timestamp: now, Source: "router", Target: escalationOutcomeTarget, TargetRef: report.to, Verdict: "answered", Reason: report.reason,
		Metadata: map[string]string{"decision": ctx.VSRSelectedDecisionName, "first_model": from},
	}
	report.first.describe(outcome.Metadata, "first")
	report.second.describe(outcome.Metadata, "second")
	fields := map[string]interface{}{
		"request_id": ctx.RequestID, "decision": ctx.VSRSelectedDecisionName, "from": from, "to": report.to,
		"duration_ms": time.Since(report.started).Milliseconds(),
	}
	var outcomes []routerreplay.Outcome
	if report.reason == "" {
		for _, read := range ctx.answerEscalation.check.replayOutcomes(ctx, now) {
			read.Metadata["model"] = from
			outcomes = append(outcomes, read)
		}
		fields["verdict"] = outcome.Verdict
		logging.ComponentEvent("extproc", "response_guard_escalated", fields)
	} else {
		outcome.Verdict = "kept"
		fields["verdict"], fields["reason"] = outcome.Verdict, report.reason
		if report.err != nil {
			fields["error"] = report.err.Error()
		}
		logging.ComponentWarnEvent("extproc", "response_guard_escalated", fields)
	}
	if recorder := r.responseGuardReplayRecorder(ctx); recorder != nil {
		appendResponseGuardOutcomes(ctx, recorder, append(outcomes, outcome))
	}
}
