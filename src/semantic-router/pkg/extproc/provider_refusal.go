package extproc

import (
	"context"
	"slices"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A provider can refuse to answer: Anthropic ends such a reply with
// stop_reason refusal and OpenAI with finish_reason content_filter, which the
// codecs read as StopContentFilter, or OpenAI writes a refusal in place of the
// answer, which they read as ContentRefusal, whatever the finish_reason. The
// Router records each refusal, and under on_refusal: switch_vendor asks the
// decision's next candidate from another vendor once in place of a refusal
// the client has received nothing of: a buffered reply here, a stream that
// refuses before its answer starts in the standalone gateway's call
// (routingSession.ResponseRefusal). When a stream's answer had reached the
// client before it was refused, the session is handed to another vendor for
// the rest of the instruction instead (handOverAfterRefusal), and the
// instruction after it starts again from the model the session was held on.

// The outcomes of a provider's refusal, as llm_provider_refusals_total and
// the Router's log name them.
const (
	refusalRetried       = "retried"
	refusalPassed        = "passed"
	refusalNextTurn      = "next_turn"
	refusalNoOtherVendor = "no_other_vendor"
	refusalRetryFailed   = "retry_failed"
)

const (
	// refusalSwitchReason is protection's reason for a turn held on another
	// vendor's model because the provider refused its instruction's answer
	// after that answer had started.
	refusalSwitchReason = "refusal_switch"
	// terminalReasonProviderRefusal is the Replay terminal reason of a
	// request whose client received a provider's refusal.
	terminalReasonProviderRefusal = "provider_refusal"
	// refusedAttemptMessage is what the fallback audit records for the
	// refused call a retry replaced.
	refusedAttemptMessage = "provider refusal"
)

// providerRefusal is a refusal of the request's answer: the model and vendor
// that refused, whether the refusal streamed and whether any of the answer
// reached the client before it, and what the Router did with it.
type providerRefusal struct {
	model, vendor string
	streamed      bool
	afterContent  bool
	// outcome is what the Router did, settled once settle records it; a
	// retry in flight names it retried before that.
	outcome string
	settled bool
}

// responseRefused reports whether an answer is a provider's refusal: it
// stopped with content_filter, or carries a refusal and nothing else.
func responseRefused(response *llmprotocol.Response) bool {
	if response == nil {
		return false
	}
	if response.StopReason == llmprotocol.StopContentFilter {
		return true
	}
	refusal := false
	for _, item := range response.Output {
		for _, content := range item.Content {
			switch content.Kind {
			case llmprotocol.ContentRefusal:
				refusal = true
			case llmprotocol.ContentReasoning:
			default:
				return false
			}
		}
	}
	return refusal
}

// onRefusal is what the request's decision does with a provider's refusal.
func onRefusal(ctx *RequestContext) string {
	return config.OnRefusalOf(ctx.Routing.SelectedRecipe(), ctx.VSRSelectedDecision)
}

// noteProviderRefusal records that model refused the request's answer, once
// per request, and returns the refusal.
func (r *OpenAIRouter) noteProviderRefusal(ctx *RequestContext, model string, streamed, afterContent bool) *providerRefusal {
	if ctx.providerRefusal == nil {
		ctx.providerRefusal = &providerRefusal{model: model, vendor: r.modelVendor(ctx, model), streamed: streamed, afterContent: afterContent}
	}
	return ctx.providerRefusal
}

// settle records what the Router did with the refusal: the metric and the
// log line, once.
func (refusal *providerRefusal) settle(ctx *RequestContext, outcome string) {
	if refusal.settled {
		return
	}
	refusal.settled, refusal.outcome = true, outcome
	metrics.RecordProviderRefusal(refusal.model, outcome)
	logging.ComponentEvent("extproc", "provider_refusal", map[string]interface{}{
		"request_id":    ctx.RequestID,
		"model":         refusal.model,
		"streamed":      refusal.streamed,
		"after_content": refusal.afterContent,
		"outcome":       outcome,
	})
}

// refusalFinishReason is x-vsr-finish-reason: refusal when the client's
// answer is a provider's refusal, refusal_retried when another vendor's
// model answered in its place, empty otherwise.
func refusalFinishReason(ctx *RequestContext) string {
	refusal := ctx.providerRefusal
	switch {
	case refusal == nil || refusal.outcome == "":
		return ""
	case refusal.outcome == refusalRetried:
		return headers.FinishReasonRefusalRetried
	}
	return headers.FinishReasonRefusal
}

// refusalReachedClient reports whether the client's answer is a provider's
// refusal.
func refusalReachedClient(ctx *RequestContext) bool {
	return refusalFinishReason(ctx) == headers.FinishReasonRefusal
}

// modelVendor is the vendor of the model the request was sent to, as the
// failover reads a candidate's: its card's publisher, else its backend.
func (r *OpenAIRouter) modelVendor(ctx *RequestContext, model string) string {
	if publisher := r.primaryPublisher(ctx, model); publisher != "" {
		return publisher
	}
	return r.fallbackBackendName(ctx, model)
}

// otherVendorCandidate is the request's eligible candidate from a vendor
// other than vendor nearest in rung to the selected candidate, the first of
// the decision's order among those as near; nil when it has none. It passes
// over the candidates the request's fallback already tried.
func (r *OpenAIRouter) otherVendorCandidate(ctx *RequestContext, vendor string) *config.ModelRef {
	refs, rung := ctx.VSREligibleModelRefs, 0
	if selected := ctx.VSRSelectedCandidate; selected != nil {
		if listed := candidateWithIdentity(refs, *selected); listed != nil {
			rung = listed.Rung
		}
	}
	var nearest *config.ModelRef
	for index := range refs {
		ref := &refs[index]
		if refVendor := r.candidateVendor(ctx, *ref); refVendor == "" || refVendor == vendor {
			continue
		}
		if ctx.FallbackRecord != nil && slices.Contains(ctx.FallbackRecord.VisitedModels, candidateModelIdentity(*ref)) {
			continue
		}
		if nearest == nil || abs(ref.Rung-rung) < abs(nearest.Rung-rung) {
			nearest = ref
		}
	}
	return nearest
}

// refusedAttempt is the fallback audit's record of the refused call a retry
// replaced.
func (r *OpenAIRouter) refusedAttempt(ctx *RequestContext, model string, duration time.Duration) fallback.AttemptOutcome {
	return fallback.AttemptOutcome{
		Model: model, Backend: r.primaryBackendForAccounting(ctx, model), Publisher: r.primaryPublisher(ctx, model),
		StatusCode: 200, ErrorMessage: refusedAttemptMessage, Duration: duration, Discarded: true,
	}
}

// refusalToRetry notes that model's buffered answer is its provider's refusal,
// when it is, and returns the refusal with the decision's candidate from
// another vendor to ask instead. It returns none when the client gets the
// answer: it was not refused, the decision passes refusals on, the request
// asked another vendor already or it has no candidate of one.
func (r *OpenAIRouter) refusalToRetry(ctx *RequestContext, model string, response *llmprotocol.Response) (*providerRefusal, *config.ModelRef) {
	if ctx.LooperRequest || ctx.Hop != nil || !responseRefused(response) || r.refusedAgain(ctx, model, false, false) {
		return nil, nil
	}
	refusal := r.noteProviderRefusal(ctx, model, false, false)
	if onRefusal(ctx) != config.OnRefusalSwitchVendor {
		refusal.settle(ctx, refusalPassed)
		return nil, nil
	}
	candidate := r.otherVendorCandidate(ctx, refusal.vendor)
	if candidate == nil || ctx.SemanticRequest == nil || r.fallbackOrchestratorForContext(ctx) == nil {
		refusal.settle(ctx, refusalNoOtherVendor)
		return nil, nil
	}
	return refusal, candidate
}

// refusedAgain reports whether the request met a refusal before this one of
// model's: it asks another vendor once. A refusal by the vendor it asked is
// one of its own, which the client gets.
func (r *OpenAIRouter) refusedAgain(ctx *RequestContext, model string, streamed, afterContent bool) bool {
	first := ctx.providerRefusal
	if first == nil || first.outcome == "" {
		return false
	}
	if first.outcome == refusalRetried {
		ctx.providerRefusal = nil
		r.noteProviderRefusal(ctx, model, streamed, afterContent).settle(ctx, refusalPassed)
	}
	return true
}

// askOtherVendor asks candidate in place of the answer refusal is about, and
// settles refusal. It returns nil when candidate fails: the client then gets
// the refusal, whose call takes its spend reservation back.
func (r *OpenAIRouter) askOtherVendor(
	callCtx context.Context, ctx *RequestContext, orch *fallback.Orchestrator,
	refusal *providerRefusal, candidate *config.ModelRef, commit fallback.CommitState,
) (*ext_proc.ProcessingResponse, fallback.EvaluationResult) {
	reserved := ctx.spend.reservation()
	// The answer's headers are written with the retry's: name it retried
	// until the retry fails.
	refusal.outcome = refusalRetried
	answer, evaluation, err := r.executeFallbackCandidate(callCtx, candidate, commit, ctx, orch)
	if err != nil || answer == nil {
		refusal.settle(ctx, refusalRetryFailed)
		r.noteFailedVendor(ctx, ctx.FallbackRecord)
		ctx.spend.restore(reserved)
		return nil, evaluation
	}
	refusal.settle(ctx, refusalRetried)
	return answer, evaluation
}

// retryRefusedAnswer asks the decision's next candidate from another vendor
// once for a buffered answer its provider refused, and answers with that
// candidate's answer. It returns nil when there is none to ask
// (refusalToRetry) or when it fails: the client then gets the refusal.
func (r *OpenAIRouter) retryRefusedAnswer(ctx *RequestContext, response *llmprotocol.Response) *ext_proc.ProcessingResponse {
	callCtx := ctx.TraceContext
	if callCtx == nil {
		callCtx = context.Background()
	}
	orch, commit := r.fallbackOrchestratorForContext(ctx), fallbackCommitState(ctx)
	if pending := ctx.nativeFallbackResponse; pending != nil {
		// The gateway asked a fallback candidate, whose answer this is.
		attempt := r.nativeFallbackAttempt(ctx, pending)
		answer, _ := r.retryRefusedCandidate(callCtx, ctx, orch, response, &attempt, commit,
			dispatchState{rateLimit: ctx.RateLimitCtx, diagnostics: ctx.ProtocolDiagnostics})
		pending.successCounted = attempt.SuccessCounted
		if answer != nil {
			ctx.nativeFallbackResponse = nil
			r.recordFallbackExecution(ctx)
		}
		return answer
	}
	model := firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel)
	refusal, candidate := r.refusalToRetry(ctx, model, response)
	if candidate == nil {
		return nil
	}
	var refusedFor time.Duration
	if !ctx.ProcessingStartTime.IsZero() {
		refusedFor = time.Since(ctx.ProcessingStartTime)
	}
	record := ensureFallbackRecord(orch, ctx, model)
	record.Attempts = append(record.Attempts, r.refusedAttempt(ctx, model, refusedFor))
	defer r.recordFallbackExecution(ctx)
	answer, _ := r.askOtherVendor(callCtx, ctx, orch, refusal, candidate, commit)
	return answer
}

// retryRefusedCandidate is retryRefusedAnswer for the answer of a candidate
// of the request's fallback. outcome is that call's, and before is the
// dispatch state the retry starts from, as every candidate of the chain does.
func (r *OpenAIRouter) retryRefusedCandidate(
	callCtx context.Context, ctx *RequestContext, orch *fallback.Orchestrator, response *llmprotocol.Response,
	outcome *fallback.AttemptOutcome, commit fallback.CommitState, before dispatchState,
) (*ext_proc.ProcessingResponse, fallback.EvaluationResult) {
	refusal, candidate := r.refusalToRetry(ctx, outcome.Model, response)
	if candidate == nil {
		return nil, fallback.EvaluationResult{}
	}
	// The candidate's backend answered, which its circuit breaker counts now
	// and once; the audit keeps the call as refused.
	record := ctx.FallbackRecord
	refused := len(record.Attempts)
	orch.EvaluateAttempt(callCtx, record, *outcome, commit)
	outcome.SuccessCounted = true
	record.Attempts[refused].ErrorMessage, record.Attempts[refused].Discarded = refusedAttemptMessage, true

	rateLimit, diagnostics := ctx.RateLimitCtx, slices.Clone(ctx.ProtocolDiagnostics)
	ctx.RateLimitCtx, ctx.ProtocolDiagnostics = before.rateLimit, before.diagnostics
	answer, evaluation := r.askOtherVendor(callCtx, ctx, orch, refusal, candidate, commit)
	if answer != nil {
		return answer, evaluation
	}
	ctx.RateLimitCtx, ctx.ProtocolDiagnostics = rateLimit, diagnostics
	// The client gets the refusal after all, so the caller records its call
	// as the one that served, after the failed retry.
	record.Attempts = slices.Delete(record.Attempts, refused, refused+1)
	for index := range record.Attempts[refused:] {
		record.Attempts[refused+index].AttemptID = ""
	}
	return nil, fallback.EvaluationResult{}
}

// noteStreamedRefusal records a streamed answer the provider refused, once
// the stream has ended. A stream that refused before any of its answer
// reached its client was retried or passed on before it started
// (sessionFallback.refused); here, the client already holds part of the
// answer, so under switch_vendor the rest of the instruction goes to another
// vendor (handOverAfterRefusal).
func (r *OpenAIRouter) noteStreamedRefusal(ctx *RequestContext) {
	state := ctx.SemanticStreamState
	if state == nil || ctx.LooperRequest || ctx.Hop != nil || !state.refused() {
		return
	}
	model := firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel)
	if r.refusedAgain(ctx, model, true, state.sawContent) {
		return
	}
	refusal := r.noteProviderRefusal(ctx, model, true, state.sawContent)
	if onRefusal(ctx) != config.OnRefusalSwitchVendor || !r.handOverAfterRefusal(ctx, refusal) {
		refusal.settle(ctx, refusalPassed)
		return
	}
	refusal.settle(ctx, refusalNextTurn)
}

// handOverAfterRefusal hands the session of the refused request's
// instruction to another vendor (handOver), and reports whether it did.
func (r *OpenAIRouter) handOverAfterRefusal(ctx *RequestContext, refusal *providerRefusal) bool {
	return r.handOver(ctx, refusal.model, refusal.vendor, true) != nil
}

// handOver hands the session of the request's instruction from model to the
// request's candidate from a vendor other than vendor, as a fallback that
// answered would (recordServedFallback): the instruction's later turns, such as
// the continuation Claude Code sends once and its tool turns, are held on that
// model, and the next instruction starts again from the model the instruction
// was held on (restoreHeldModel). It returns that candidate, or nil when the
// request was neither held nor decided under protection's key, when it has no
// candidate from another vendor, or when a newer decision of the session owns
// it now.
func (r *OpenAIRouter) handOver(ctx *RequestContext, model, vendor string, refusal bool) *config.ModelRef {
	owner := ctx.committedSessionDecision
	if owner == nil || owner.SessionID == "" || vendor == "" {
		return nil
	}
	other := r.otherVendorCandidate(ctx, vendor)
	if other == nil || !sessiontelemetry.RecordSessionServedModelForDecision(owner.SessionID, owner.DecisionTurn, model, other.Model, other) {
		return nil
	}
	switch {
	case ctx.toolTurnHold != nil:
		r.noteHeldFailover(owner, ctx.toolTurnHold.candidate, other.Model, refusal)
	case owner.SelectedCandidate != nil:
		r.noteHeldFailover(owner, *owner.SelectedCandidate, other.Model, refusal)
	}
	return other
}

// heldAfterRefusal reports whether owner's session holds candidate because
// the provider refused its instruction's answer (handOverAfterRefusal).
func (r *OpenAIRouter) heldAfterRefusal(ctx *RequestContext, owner string, candidate config.ModelRef) bool {
	noted, ok := r.heldFailoverOf(ctx, owner)
	return ok && noted.Refusal && noted.User == extractUserID(ctx) && noted.Served == candidate.Model
}
