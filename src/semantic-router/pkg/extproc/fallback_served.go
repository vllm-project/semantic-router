package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// recordServedFallback makes Replay and protection follow the fallback
// candidate that answered in place of the routed model. The record names the
// candidate and the reasoning it was sent with, while the failed attempts stay
// in its fallback outcome. The protection key the dispatch took for the routed
// model passes to the candidate, so the next request is held on the model
// whose prompt cache it can read rather than sent to the failing one again.
// The session's anchor, the model its instruction was held on or routed to,
// is noted so that its next instruction can return there (restoreHeldModel).
// A fallback that completes after a newer decision of the session leaves
// that decision, and notes no failover for its own instruction. A retry of
// the routed model that answered is no fallback: the session stays put.
func (r *OpenAIRouter) recordServedFallback(ctx *RequestContext, candidate *fallbackCandidate) {
	if ctx == nil || candidate == nil || candidate.dispatch == nil || retriesRoutedModel(ctx, candidate.model) {
		return
	}
	if ctx.routingMemory != nil {
		ctx.routingMemory.failedOver = true
	}
	if ctx.responseThread != nil && candidate.ref != nil {
		ctx.responseThread.served(candidate.ref.Model, time.Now())
	}
	if owner := ctx.committedSessionDecision; owner != nil && candidate.ref != nil &&
		sessiontelemetry.RecordSessionServedModelForDecision(owner.SessionID, owner.DecisionTurn, owner.SelectedModel, candidate.ref.Model, candidate.ref) {
		if hold := ctx.toolTurnHold; hold != nil {
			ctx.failoverAnchor = r.rememberHeldFailover(owner, hold.candidate, candidate.ref.Model)
		} else if owner.SelectedCandidate != nil {
			ctx.failoverAnchor = r.rememberHeldFailover(owner, *owner.SelectedCandidate, candidate.ref.Model)
		}
	}
	r.recordServedModel(ctx, candidate)
}

// recordServedModel has the request and its record name the candidate whose
// answer the client gets, and the reasoning it was sent with.
func (r *OpenAIRouter) recordServedModel(ctx *RequestContext, candidate *fallbackCandidate) {
	ctx.dispatchReasoningMode, ctx.dispatchReasoningEffort = candidate.dispatch.reasoningMode, candidate.dispatch.reasoningEffort
	recorder := r.responseGuardReplayRecorder(ctx)
	if recorder == nil {
		return
	}
	served := routerreplay.ServedModel{
		Model:           candidate.model,
		ReasoningMode:   candidate.dispatch.reasoningMode,
		ReasoningEffort: candidate.dispatch.reasoningEffort,
	}
	if err := recorder.UpdateServedModel(ctx.RouterReplayID, served); err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_served_model_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}
