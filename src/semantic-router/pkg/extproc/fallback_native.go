package extproc

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

var _ routing.FallbackSession = (*routingSession)(nil)

// Fallback hands the request's cross-model fallback to the caller, which
// sends the calls it prepares. From here on the response phases do not fall
// back, so the request keeps one fallback authority.
func (s *routingSession) Fallback() routing.Fallback {
	s.ctx.fallbackExecutedByCaller = true
	if s.fallback == nil {
		s.fallback = &sessionFallback{session: s}
	}
	return s.fallback
}

// sessionFallback is the native gateway's cross-model fallback for one
// request. It runs the response-phase fallback's policy (pkg/fallback),
// candidate order, request preparation and request-context bookkeeping; only
// the sending moves to the caller. Like the session's phases, its methods run
// on the request's goroutine.
//
// Successful headers switch the response context to the candidate so the
// body phases can decode and account for its answer. Those phases decide
// whether the candidate actually served the request.
type sessionFallback struct {
	session *routingSession
	// primary is the context's dispatch state before the first candidate,
	// put back whenever a candidate does not succeed.
	primary *dispatchState
	// current is the candidate whose call is in flight; nil for the primary.
	current *fallbackCandidate
	sent    time.Time
	// leftOut says that the call in flight has been sent again without the
	// thinking its provider refused.
	leftOut bool
}

// dispatchState is the part of the request context that preparing a
// candidate changes; the response-phase fallback saves and restores the same.
type dispatchState struct {
	selected    *config.ModelRef
	request     *llmprotocol.Request
	rateLimit   *ratelimit.Context
	diagnostics llmprotocol.Diagnostics
}

// inFlight is where the request of the call in flight is kept, as it was made for
// its model.
func (f *sessionFallback) inFlight() **llmprotocol.Request {
	if f.current != nil {
		return &f.current.projectedRequest
	}
	return &f.session.ctx.responseGroundingRequest
}

// format is that of the call in flight.
func (f *sessionFallback) format() llmprotocol.WireFormat {
	if f.current != nil {
		return f.current.dispatch.targetFormat
	}
	return f.session.ctx.TargetFormat
}

func (f *sessionFallback) CanUsePrimaryStatus(status int) bool {
	ctx := f.session.ctx
	// A length refusal changes which model windows are eligible, even when
	// the status itself is retryable, and one of where the conversation comes
	// from is no overload. Keep inspecting these bodies.
	if status == http.StatusBadRequest || status == http.StatusRequestEntityTooLarge ||
		status == http.StatusServiceUnavailable && (sentEncryptedReasoning(ctx) || sentItemIDs(ctx)) {
		return false
	}
	orch := f.session.router.fallbackOrchestratorForContext(ctx)
	return nativeFallbackApplies(orch, ctx) && slices.Contains(orch.Policy().RetryableStatusCodes, status)
}

// Next records the failed call and prepares the next eligible candidate, or
// ends the chain when the policy, the candidates or the budget run out.
func (f *sessionFallback) Next(callCtx context.Context, outcome routing.Outcome) (routing.FallbackStep, error) {
	if f.session.ended || f.session.closed {
		return routing.FallbackStep{}, errSessionEnded
	}
	if outcome.Failure == routing.FailureRefusal {
		return f.refused(callCtx, outcome), nil
	}
	for _, without := range []func(routing.Outcome) *routing.Call{
		f.withoutRefusedThinking, f.withoutPinningIDs, f.withoutRefusedReasoning, f.withoutRefusedName, f.withoutRefusedDisplay, f.withoutRefusedEffort,
	} {
		if again := without(outcome); again != nil {
			if sent := f.session.ctx.sentPrompt; sent != nil { // The provider caches this one.
				sent.body, sent.at = again.Request.Body, time.Now()
			}
			return routing.FallbackStep{Call: again, Again: true}, nil
		}
	}
	r, ctx := f.session.router, f.session.ctx
	failed := f.current
	orch := r.fallbackOrchestratorForContext(ctx)
	failure := attemptFailure{
		status: outcome.Status, local: outcome.Local, failure: outcome.Failure,
		hint: readRetryHint(outcome.Header.Get), took: outcome.Duration,
	}
	if !nativeFallbackApplies(orch, ctx) {
		return f.retryAlone(callCtx, orch, outcome, failure), nil
	}
	record := ensureFallbackRecord(orch, ctx, f.model())
	evaluation := orch.EvaluateAttempt(callCtx, record, f.failedAttempt(outcome), fallbackCommitState(ctx))
	if evaluation.CanFallback && failed == nil && !totalTimeoutSpent(orch, ctx, record) &&
		r.sameModelRetry(ctx, orch, record, failure) && waitSameModelRetry(callCtx, failure.wait()) {
		if step, _, err := f.prepare(callCtx, orch, ctx.VSRSelectedCandidate); err == nil {
			return step, nil
		}
	}
	r.noteFailedVendor(ctx, record)
	if !evaluation.CanFallback || totalTimeoutSpent(orch, ctx, record) {
		return f.endAfter(failed, outcome), nil
	}
	for {
		index, err := r.nextFallbackCandidate(orch, ctx, record,
			func(model string) (string, error) { return r.fallbackBackendName(ctx, model), nil })
		if err != nil {
			return f.endAfter(failed, outcome), nil
		}
		step, prepared, err := f.prepare(callCtx, orch, &ctx.VSREligibleModelRefs[index])
		if err == nil {
			return step, nil
		}
		// A candidate that cannot be prepared is skipped, unless the request's
		// time has run out or the request cannot pay for it, as in the
		// response-phase fallback.
		if !prepared.CanFallback {
			if record.FinalStatus == "" {
				record.FinalStatus = fallbackHaltStatus(err)
			}
			return f.refusal(failed, outcome)
		}
	}
}

// retryAlone is what follows a failed call when there is no fallback, as for a
// decision with one model: the routed model's retry, or the end.
func (f *sessionFallback) retryAlone(callCtx context.Context, orch *fallback.Orchestrator, outcome routing.Outcome, failure attemptFailure) routing.FallbackStep {
	r, ctx, failed := f.session.router, f.session.ctx, f.current
	switch {
	case failed != nil:
		if retriesRoutedModel(ctx, failed.model) {
			orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, f.failedAttempt(outcome), fallbackCommitState(ctx))
		}
	case orch != nil && ctx.SemanticRequest != nil && r.retriesFailure(ctx, failure) && waitSameModelRetry(callCtx, failure.wait()):
		record, attempt := ensureFallbackRecord(orch, ctx, f.model()), f.failedAttempt(outcome)
		attempt.Retryable = true
		record.Attempts = append(record.Attempts, attempt)
		if step, _, err := f.prepare(callCtx, orch, ctx.VSRSelectedCandidate); err == nil {
			return step
		}
	}
	return f.endAfter(failed, outcome)
}

// refused asks the decision's candidate from another vendor once, in place
// of the primary's stream its provider refused before any of the answer
// (routingSession.ResponseRefusal). With no such candidate, or one that
// cannot be prepared, the client gets the refusal as it was sent.
func (f *sessionFallback) refused(callCtx context.Context, outcome routing.Outcome) routing.FallbackStep {
	r, ctx := f.session.router, f.session.ctx
	model := f.model()
	refusal := r.noteProviderRefusal(ctx, model, true, false)
	orch := r.fallbackOrchestratorForContext(ctx)
	chainCtx, cancel := chainContext(callCtx, orch, ctx)
	defer cancel()
	candidate := r.nextOtherVendor(chainCtx, ctx, orch, refusal)
	if candidate == nil {
		return f.end()
	}
	ctx.FallbackRecord.Attempts = append(ctx.FallbackRecord.Attempts, r.refusedAttempt(ctx, model, outcome.Duration))
	refusal.outcome = refusalRetried
	ctx.spend.setRefusedAside()
	step, _, err := f.prepare(callCtx, orch, candidate)
	if err != nil {
		refusal.settle(ctx, refusalRetryFailed)
		ctx.spend.takeRefusedBack()
		return f.end()
	}
	refusal.settle(ctx, refusalRetried)
	return step
}

// endAfter ends the chain after the call outcome describes. When a candidate
// made that call, the client gets the candidate's outcome, not the primary's:
// see failedAttemptResponse. The primary's own failure goes on as it is, and its
// retry's with what it says about another try.
func (f *sessionFallback) endAfter(failed *fallbackCandidate, outcome routing.Outcome) routing.FallbackStep {
	step := f.end()
	if failed == nil {
		return step
	}
	r, ctx := f.session.router, f.session.ctx
	answer := r.failedAttemptResponse(ctx, failedOutcomeAttempt(failed, outcome))
	if retriesRoutedModel(ctx, failed.model) {
		for _, name := range retryHeaders {
			appendImmediateResponseHeader(answer, name, outcome.Header.Get(name))
		}
	}
	appendConfigVersionToImmediateResponse(answer, ctx)
	appendRoutedResponseHeaders(answer, ctx)
	if effect, err := routingEffect(answer); err == nil {
		step.Immediate = routing.RenderImmediate(effect.Immediate, routing.DefaultLimits)
	}
	return step
}

// refusal answers a chain that ended at a candidate refused for want of the
// request's delegated credential with the request's 401, as the
// response-phase fallback answers it; any other halt ends after the failed
// call.
func (f *sessionFallback) refusal(failed *fallbackCandidate, outcome routing.Outcome) (routing.FallbackStep, error) {
	r, ctx := f.session.router, f.session.ctx
	refused := r.fallbackCredentialRefusal(ctx)
	if refused == nil {
		return f.endAfter(failed, outcome), nil
	}
	step := f.end()
	appendConfigVersionToImmediateResponse(refused, ctx)
	appendRoutedResponseHeaders(refused, ctx)
	effect, err := routingEffect(refused)
	if err != nil {
		return routing.FallbackStep{}, err
	}
	step.Immediate = routing.RenderImmediate(effect.Immediate, routing.DefaultLimits)
	return step, nil
}

// prepare builds the candidate's call from the primary's dispatch state.
func (f *sessionFallback) prepare(
	callCtx context.Context, orch *fallback.Orchestrator, ref *config.ModelRef,
) (routing.FallbackStep, fallback.EvaluationResult, error) {
	s, ctx := f.session, f.session.ctx
	f.restore()
	if f.primary == nil {
		f.primary = &dispatchState{
			selected: ctx.VSRSelectedCandidate, request: ctx.SemanticRequest,
			rateLimit: ctx.RateLimitCtx, diagnostics: ctx.ProtocolDiagnostics,
		}
	}
	ctx.VSRSelectedCandidate = ref
	candidate, prepared, err := s.router.prepareFallbackCandidate(callCtx, ref, ctx, false)
	if err != nil {
		f.restore()
		orch.ReleaseUncalled(ctx.FallbackRecord)
		logSkippedFallbackCandidate(ctx, ref, prepared, err)
		return routing.FallbackStep{}, prepared, err
	}
	call, err := s.candidateCall(candidate)
	if err != nil {
		f.restore()
		orch.ReleaseUncalled(ctx.FallbackRecord)
		prepared = fallback.EvaluationResult{CanFallback: true}
		logSkippedFallbackCandidate(ctx, ref, prepared, err)
		return routing.FallbackStep{}, prepared, err
	}
	call.Reliability = nil
	if override := callReliability(ctx.VSRSelectedDecision); override != nil {
		call.Reliability = []*routing.Reliability{override}
	}
	now := time.Now()
	call.ResponseStartDeadline = f.candidateDeadline(orch, now)
	s.readCandidate(call, candidate)
	candidate.trackInflight(ctx)
	f.current, f.sent, f.leftOut = candidate, now, false
	return routing.FallbackStep{Call: call}, prepared, nil
}

// candidateDeadline gives the candidate one deadline for its initial call,
// retries and backoff, independent of the provider's per-try timeout. Without a
// fallback there is only the retry, with the timeouts of the first try.
func (f *sessionFallback) candidateDeadline(orch *fallback.Orchestrator, now time.Time) time.Time {
	policy := orch.Policy()
	var deadline time.Time
	if !policy.Enabled {
		return deadline
	}
	if policy.PerAttemptTimeout > 0 {
		deadline = now.Add(policy.PerAttemptTimeout)
	}
	if started := f.session.ctx.ProcessingStartTime; policy.TotalTimeout > 0 && !started.IsZero() {
		chainDeadline := started.Add(policy.TotalTimeout)
		if deadline.IsZero() || chainDeadline.Before(deadline) {
			deadline = chainDeadline
		}
	}
	return deadline
}

// restore puts back the primary's dispatch state after a candidate that did
// not succeed.
func (f *sessionFallback) restore() {
	f.current = nil
	if f.primary == nil {
		return
	}
	ctx := f.session.ctx
	ctx.VSRSelectedCandidate = f.primary.selected
	ctx.SemanticRequest = f.primary.request
	ctx.RateLimitCtx = f.primary.rateLimit
	ctx.ProtocolDiagnostics = f.primary.diagnostics
}

// end closes the chain without a candidate's success: the caller returns the
// primary's failed response, which the primary's context describes.
func (f *sessionFallback) end() routing.FallbackStep {
	f.restore()
	f.session.router.recordFallbackExecution(f.session.ctx)
	return routing.FallbackStep{}
}

// nativeFallbackApplies mirrors shouldAttemptFallback for a caller that runs
// the chain: a response that reaches the caller has not been committed. A
// request-graph hop follows its resolved policy too.
func nativeFallbackApplies(orch *fallback.Orchestrator, ctx *RequestContext) bool {
	return orch != nil && orch.Policy().Enabled && ctx.SemanticRequest != nil &&
		ctx.hasOtherCandidates()
}

// chainContext bounds a call the Router makes for the native chain by what
// the policy's total budget has left, as the response-phase fallback's are.
func chainContext(parent context.Context, orch *fallback.Orchestrator, ctx *RequestContext) (context.Context, context.CancelFunc) {
	if orch == nil || !orch.Policy().Enabled || orch.Policy().TotalTimeout <= 0 || ctx.ProcessingStartTime.IsZero() {
		return context.WithCancel(parent)
	}
	return context.WithDeadline(parent, ctx.ProcessingStartTime.Add(orch.Policy().TotalTimeout))
}

// totalTimeoutSpent ends the chain once the policy's total budget is spent,
// recording it as the response-phase fallback does.
func totalTimeoutSpent(orch *fallback.Orchestrator, ctx *RequestContext, record *fallback.ExecutionRecord) bool {
	total := orch.Policy().TotalTimeout
	if total <= 0 || ctx.ProcessingStartTime.IsZero() {
		return false
	}
	elapsed := time.Since(ctx.ProcessingStartTime)
	if elapsed < total {
		return false
	}
	record.TotalDuration = elapsed
	record.FinalStatus = "total_deadline_exceeded"
	fallback.CorrelateExecution(record)
	return true
}

// failedAttempt describes a failed call as the response-phase fallback
// records it: the primary's from its upstream response, a candidate's from
// its dispatch.
func (f *sessionFallback) failedAttempt(outcome routing.Outcome) fallback.AttemptOutcome {
	attempt := fallback.AttemptOutcome{
		Model:      f.model(),
		Backend:    f.backend(),
		Publisher:  f.publisher(),
		StatusCode: outcome.Status,
		LocalReply: outcome.Local,
		Duration:   outcome.Duration,
		Discarded:  true,
	}
	body := failedReplyBody(outcome)
	if !outcome.Local {
		format, _ := responseWireFormats(f.session.ctx)
		if f.current != nil {
			format = f.current.dispatch.targetFormat
		}
		f.session.router.noteLengthRefusal(f.session.ctx, &attempt, format, body)
		// A skipped or undecodable body is not an empty one.
		noteEscalationFailure(f.session.ctx, &attempt, body, !outcome.BodySkipped && (len(body) > 0 || len(outcome.Body) == 0))
	}
	if f.current != nil {
		attempt.ErrorMessage = string(body)
		attempt.RetrySameModel = retriesRoutedModel(f.session.ctx, f.current.model)
		return attempt
	}
	message := fmt.Sprintf("upstream returned status %d", outcome.Status)
	if len(body) > 0 {
		message = fmt.Sprintf("upstream returned status %d: %s", outcome.Status, body)
	}
	attempt.Error, attempt.ErrorMessage = errors.New(message), message
	return attempt
}

type nativeFallbackResponse struct {
	candidate *fallbackCandidate
	status    int
	duration  time.Duration
	// successCounted is fallback.AttemptOutcome's.
	successCounted bool
}

// beginResponse sets up decoding and accounting for the candidate's body.
func (f *sessionFallback) beginResponse(status int) {
	candidate := f.current
	if candidate == nil {
		return
	}
	f.current, f.primary = nil, nil
	ctx := f.session.ctx
	ctx.SemanticRequest = candidate.request
	ctx.responseGroundingRequest = candidate.projectedRequest
	// A candidate's request carries its output format: only the primary
	// dispatch held it back.
	ctx.structuredOutputPass = nil
	ctx.TargetFormat = candidate.dispatch.targetFormat
	ctx.ResponseVendor = resolveResponseVendor(candidate.dispatch.profile)
	ctx.RequestModel = candidate.model
	ctx.VSRSelectedModel = candidate.model
	candidate.takeOver(ctx)
	// The response phases credit this success to the request's backend.
	ctx.primaryBackendName = candidate.dispatch.backendName
	ctx.replayUpstream = dispatchUpstream(candidate.dispatch)
	ctx.ResponsePath = headers.ResponsePathFallback
	ctx.nativeFallbackResponse = &nativeFallbackResponse{candidate: candidate, status: status, duration: time.Since(f.sent)}
	if ctx.FallbackRecord != nil {
		ctx.nativeFallbackAnswer = len(ctx.FallbackRecord.Attempts)
	}
}

// finishNativeFallbackResponse closes the pending attempt once. A failure
// after headers keeps the provider's HTTP status and the reason the Router
// could not deliver its answer.
func (r *OpenAIRouter) finishNativeFallbackResponse(ctx *RequestContext, failure string) {
	if ctx == nil || ctx.nativeFallbackResponse == nil {
		return
	}
	pending := ctx.nativeFallbackResponse
	ctx.nativeFallbackResponse = nil
	record := ctx.FallbackRecord
	candidate := pending.candidate
	attempt := r.nativeFallbackAttempt(ctx, pending)
	// The response phases settled the candidate's usage before its attempt
	// closes, as far as its call reported any, so the request's cost is its
	// call's even when the attempt fails here.
	usage := settledAttemptUsage(ctx)
	noteAttemptUsage(&attempt, usage)
	r.noteAttemptCost(&attempt, usage)
	if failure != "" {
		attempt.ErrorMessage, attempt.Discarded = failure, true
		record.Attempts = append(record.Attempts, attempt)
		record.TotalDuration = time.Since(record.StartTime)
		record.FinalStatus = failure
	} else if orch := r.fallbackOrchestratorForContext(ctx); orch != nil {
		if orch.EvaluateAttempt(ctx.TraceContext, record, attempt, fallbackCommitState(ctx)).Succeeded {
			r.recordServedFallback(ctx, candidate)
			if !attempt.RetrySameModel {
				metrics.RecordModelRouting(record.InitialModel, candidate.model)
			}
		}
	}
	r.recordFallbackExecution(ctx)
}

// nativeFallbackAttempt describes the call of the candidate that answered.
func (r *OpenAIRouter) nativeFallbackAttempt(ctx *RequestContext, pending *nativeFallbackResponse) fallback.AttemptOutcome {
	candidate := pending.candidate
	return fallback.AttemptOutcome{
		Model: candidate.model, Backend: candidate.dispatch.backendName, Publisher: r.dispatchPublisher(candidate.dispatch),
		StatusCode: pending.status, Duration: pending.duration, RetrySameModel: retriesRoutedModel(ctx, candidate.model),
		SuccessCounted: pending.successCounted,
	}
}

func (f *sessionFallback) model() string {
	if f.current != nil {
		return f.current.model
	}
	ctx := f.session.ctx
	if ctx.VSRSelectedModel != "" {
		return ctx.VSRSelectedModel
	}
	return ctx.RequestModel
}

func (f *sessionFallback) backend() string {
	if f.current != nil {
		return f.current.dispatch.backendName
	}
	return f.session.router.primaryBackendForAccounting(f.session.ctx, f.model())
}

func (f *sessionFallback) publisher() string {
	if f.current != nil {
		return f.session.router.dispatchPublisher(f.current.dispatch)
	}
	return f.session.router.primaryPublisher(f.session.ctx, f.model())
}

// fallbackBackendName resolves a candidate's backend for the circuit breaker,
// as the response-phase fallback does.
func (r *OpenAIRouter) fallbackBackendName(ctx *RequestContext, model string) string {
	dispatch, err := r.resolveProviderDispatch(model, ctx.VSRSelectedDecisionName, r.candidateReasoningChoice(ctx, model))
	if err == nil {
		return dispatch.backendName
	}
	for _, ref := range ctx.VSREligibleModelRefs {
		if candidateModelIdentity(ref) == model && ref.Model != "" {
			if base, baseErr := r.resolveProviderDispatch(ref.Model, ctx.VSRSelectedDecisionName, false); baseErr == nil {
				return base.backendName
			}
		}
	}
	return model
}

// fallbackCommitState is what a failed attempt leaves for the next candidate.
// No attempt runs a tool: a request carries only tools its client runs, and a
// tool result in its history ran on the client before the request, so a
// candidate gets it as history and runs nothing again. Once any of the answer,
// such as a streamed tool call, has reached the client, nothing falls back.
func fallbackCommitState(ctx *RequestContext) fallback.CommitState {
	return fallback.CommitState{BodyReplayable: ctx.SemanticRequest != nil}
}

// candidateCall builds the upstream request for a prepared candidate from the
// client request as the header phase left it, with the provider dispatch the
// primary's body phase would have produced for that candidate: routing
// headers, path, provider metadata, credentials, decision headers and body.
// Starting from the client request keeps the primary provider's credentials
// and headers off the candidate's request.
func (s *routingSession) candidateCall(candidate *fallbackCandidate) (*routing.Call, error) {
	if s.ctx.UpstreamSpan != nil {
		s.ctx.UpstreamSpan.End()
	}
	response := s.router.buildProviderDispatchResponse(candidate.dispatch, s.ctx)
	common := response.GetRequestBody().GetResponse()
	if common == nil || common.HeaderMutation == nil {
		return nil, fmt.Errorf("fallback candidate %q has no provider dispatch", candidate.model)
	}
	appendContentLengthHeader(&common.HeaderMutation.SetHeaders, len(candidate.body))
	common.BodyMutation = &ext_proc.BodyMutation{Mutation: &ext_proc.BodyMutation_Body{Body: candidate.body}}
	effect, err := routingEffect(response)
	if err != nil {
		return nil, err
	}
	header := s.clientHeader.Clone()
	if err := routing.ApplyHeaderMutation(&header, effect.Header, false, routing.DefaultLimits); err != nil {
		return nil, err
	}
	return &routing.Call{
		Route:   header.Get(routing.RouteHeader),
		Request: routing.Request{Header: header, Body: routing.ApplyBodyMutation(nil, effect.Body)},
	}, nil
}
