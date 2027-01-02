package extproc

import (
	"maps"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A session keeps its context tier: once a turn of a session the client
// declares has been served by a model, a later turn whose selection falls on
// a model with a smaller context window moves to a candidate as wide, when
// the decision has one. An agent sizes its conversation to the window it was
// served with, and a smaller one forces it to compact or fail. The tier is the
// widest window among the models that have served the session, read from the
// session memory the Router already keeps, so a turn that a fallback or a
// narrower decision served on a smaller window does not lower it, and it ends
// with that memory, needing no state of its own. It pins no model: any
// candidate as wide stays open, wider windows included, and fallback,
// failover and final admission keep every candidate selection left eligible.

const selectionMethodContextTier = "session_context_tier"

// sessionContextTier is the widest context window among the models that
// have served a session the client declares (a session header, the Responses
// API's retained state, or a harness's own session), and the model that set
// it. It reads the session memory kept under the session's key, which the
// recipe and the authenticated user scope; a Responses API thread, which has
// no session memory, reads the model its previous response came from. A
// session the Router only derives from a fingerprint of the conversation's
// first messages, which unrelated conversations can share, has no tier, nor
// have models whose windows are unknown.
func (r *OpenAIRouter) sessionContextTier(ctx *RequestContext, selCtx *selection.SelectionContext) (string, int) {
	if ctx == nil || selCtx == nil || selCtx.AgenticSession == nil || selCtx.SessionID == "" ||
		!isTrustedStickySessionProvenance(ctx.SessionProvenance) {
		return "", 0
	}
	session := selCtx.AgenticSession
	served := slices.Sorted(maps.Keys(session.MemoryModelTurnCnts))
	if ctx.responseThread != nil {
		served = append(served, session.PreviousModel)
	}
	widest, tier := "", 0
	for _, model := range served {
		model = strings.TrimSpace(model)
		if window := r.contextWindowSize(model); window > tier {
			widest, tier = model, window
		}
	}
	return widest, tier
}

// countServedTurn counts the request's turn, once, for the model whose whole
// answer the client gets: a fallback candidate's, or the routed one's. A stream
// is counted at its last event, before the client can send its next turn.
func countServedTurn(ctx *RequestContext, candidate *fallbackCandidate) {
	if ctx == nil || ctx.committedSessionDecision == nil || ctx.servedTurnCounted {
		return
	}
	if answer := ctx.SemanticResponse; answer != nil && (answer.Error != nil || len(answer.Output) == 0) {
		return // An error in a 200, or nothing at all.
	}
	ctx.servedTurnCounted = true
	owner := ctx.committedSessionDecision
	model := owner.SelectedModel
	if candidate == nil && ctx.nativeFallbackResponse != nil {
		candidate = ctx.nativeFallbackResponse.candidate
	}
	if candidate != nil && candidate.ref != nil && !retriesRoutedModel(ctx, candidate.model) {
		model = candidate.ref.Model
	}
	sessiontelemetry.RecordSessionServedTurn(owner.SessionID, model)
}

// holdSessionContextTier moves a selection whose context window is below the
// session's tier to the candidate on the tier the selector ranks first, among
// the candidates selection left eligible (selection.ContextTierCandidates) and
// the decision's context compression serves.
// The selection stands when the session has no tier, the selected model's
// window is unknown or reaches the tier, no eligible candidate reaches it, a
// session lock holds the selection, the client released the session for a
// fresh decision, or a provider's refusal handed the instruction to the selected
// model (handOverAfterRefusal): a tier never turns a request the decision can
// serve into a refusal. A decision whose algorithm runs several models keeps
// its selection.
func (r *OpenAIRouter) holdSessionContextTier(
	ctx *RequestContext, selCtx *selection.SelectionContext, decision *config.Decision,
	selected *config.ModelRef, eligible []config.ModelRef,
) (*config.ModelRef, bool) {
	if selected == nil || r.shouldUseLooper(decision) {
		return selected, false
	}
	tierModel, tier := r.sessionContextTier(ctx, selCtx)
	window := r.contextWindowSize(selected.Model)
	if tier <= 0 || window <= 0 || window >= tier {
		return selected, false
	}
	open := selectionEligibleModelRefs(ctx, eligible)
	held := selection.ContextTierCandidates(ctx.dispatchSelection.OrderCandidates(open), r.modelContextWindows(open), tier)
	held = slices.DeleteFunc(held, func(ref config.ModelRef) bool { return !r.compressionServes(ctx, decision, ref.Model) })
	var target *config.ModelRef
	reason := ""
	switch {
	case len(held) == 0:
		reason = "no_candidate_reaches_tier"
	case failoverHardLocked(ctx):
		reason = "hard_locked"
	case ctx.pendingSessionDecision != nil && ctx.pendingSessionDecision.Released:
		reason = "released"
	case r.handedOverAfterRefusal(ctx, *selected):
		reason = "handed_over_after_refusal"
	default:
		step := held[0]
		target = &step
	}
	if !ctx.contextPreview {
		fields := map[string]interface{}{
			"request_id":      ctx.RequestID,
			"decision":        selCtx.DecisionName,
			"tier_model":      tierModel,
			"context_tier":    tier,
			"selected_model":  selected.Model,
			"selected_window": window,
			"held_candidates": len(held),
			"applied":         target != nil,
		}
		if target != nil {
			fields["held_model"] = target.Model
		} else {
			fields["reason"] = reason
		}
		logging.ComponentEvent("extproc", "session_context_tier_held", fields)
	}
	if target == nil {
		return selected, false
	}
	ctx.VSRSelectedCandidate = (&selection.SelectionResult{}).WithCandidate(*target).SelectedCandidate
	if pending := ctx.pendingSessionDecision; pending != nil {
		pending.SelectedModel, pending.SelectedCandidate = target.Model, ctx.VSRSelectedCandidate
	}
	return target, true
}

// handedOverAfterRefusal reports whether protection keeps the session on selected
// for the rest of an instruction whose answer a provider refused. Without
// protection nothing acts on the hand-over's note, and nothing ends it.
func (r *OpenAIRouter) handedOverAfterRefusal(ctx *RequestContext, selected config.ModelRef) bool {
	learning, pending := r.Config.RouterLearning, ctx.pendingSessionDecision
	return pending != nil && learning.Enabled && learning.Protection.EffectiveEnabled() &&
		r.heldAfterRefusal(ctx, pending.SessionID, selected)
}

// selectionEligibleModelRefs is the part of eligible, in its order, that
// selection left eligible: its capability, selector and policy filters.
func selectionEligibleModelRefs(ctx *RequestContext, eligible []config.ModelRef) []config.ModelRef {
	kept := make([]config.ModelRef, 0, len(eligible))
	for _, ref := range eligible {
		if (ctx.VSREligibleModelRefs != nil && !modelRefInEligibility(ref, ctx.VSREligibleModelRefs)) ||
			(ctx.VSRPolicyEligibleModelRefs != nil && !modelRefInEligibility(ref, ctx.VSRPolicyEligibleModelRefs)) {
			continue
		}
		kept = append(kept, ref)
	}
	return kept
}

// compressionServes reports whether the decision's context compression, where it
// fits the prompt to its model, has a budget for the request on model. It refuses
// an output limit above the model's max_output_tokens, and a tool loop has no
// other model to go to then.
func (r *OpenAIRouter) compressionServes(ctx *RequestContext, decision *config.Decision, model string) bool {
	cfg := contextOverflowConfig(r.Config, ctx)
	if cfg == nil || decisionUsesAutomaticOutput(ctx.SemanticRequest, decision) {
		return true
	}
	demand, err := selection.EffectiveCandidateDemand(ctx.SemanticRequest, decision)
	if err == nil {
		_, err = r.contextOverflowInputBudget(model, demand.MaxOutputTokens, cfg)
	}
	return err == nil
}
