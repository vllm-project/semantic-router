package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// stageAgenticSessionDecision snapshots the selection without publishing a new
// owner. Plugins, credentials and final encoding can still reject this request.
func stageAgenticSessionDecision(
	selCtx *selection.SelectionContext,
	result *selection.SelectionResult,
	selectedModelRef *config.ModelRef,
	ctx *RequestContext,
) {
	if selCtx == nil || selectedModelRef == nil || ctx == nil || selCtx.SessionID == "" {
		return
	}

	if ctx.VSRProgressGateError != nil || ctx.hostedToolExecution != nil {
		return // A hosted tool executor serves one call, not the session.
	}
	policy := sessionPolicyMapForTelemetry(ctx, result)
	activeToolLoop := false
	released := false
	ownerKey := selectionSessionStateKey(selCtx)
	previousModel := ctx.PreviousModel
	if selCtx.AgenticSession != nil {
		activeToolLoop = selCtx.AgenticSession.ActiveToolLoop
		released = selCtx.AgenticSession.ReleaseHonored
		// A thread's observation is a selector input. A decision owned by
		// the shared session still follows that session's previous model.
		if ctx.responseThread == nil || ownerKey != routingSessionStateKey(ctx) {
			previousModel = selCtx.AgenticSession.PreviousModel
		}
	}
	ctx.pendingSessionDecision = &sessiontelemetry.SessionDecisionParams{
		SessionID:          ownerKey,
		UserID:             selCtx.UserID,
		PreviousModel:      previousModel,
		SelectedModel:      selectedModelRef.Model,
		SelectedCandidate:  (&selection.SelectionResult{}).WithCandidate(*selectedModelRef).SelectedCandidate,
		DecisionName:       selectionDecisionStateKey(selCtx),
		TurnIndex:          ctx.TurnIndex,
		DecisionTurn:       replayUserTurnIndex(ctx) + 1,
		ActiveToolLoop:     activeToolLoop,
		UserTurn:           !activeToolLoop,
		Released:           released,
		Policy:             policy,
		HoldWindow:         stagedToolTurnWindow(selCtx, selectedModelRef, activeToolLoop, ctx),
		ConsumedSweep:      ctx.consumedSweep,
		RequestFingerprint: ctx.requestFingerprint,
	}
}

// commitAgenticSessionDecision runs after final provider encoding, never on an
// immediate response. No rollback is needed, so a failed request cannot undo a
// newer dispatch's ownership. Clearing the staged value makes commitment once-only.
func commitAgenticSessionDecision(ctx *RequestContext) error {
	if err := selectionRequestContext(ctx).Err(); err != nil {
		return err
	}
	if ctx != nil && ctx.pendingSessionDecision != nil {
		ctx.pendingSessionDecision.Timestamp = time.Now()
		if d := ctx.toolWindowTrace; d != nil {
			d.Sequence = sessiontelemetry.RecordSessionDecisionWithSequence(*ctx.pendingSessionDecision)
			d.Committed = d.Sequence > 0
		} else {
			sessiontelemetry.RecordSessionDecision(*ctx.pendingSessionDecision)
		}
		ctx.committedSessionDecision, ctx.pendingSessionDecision = ctx.pendingSessionDecision, nil
	}
	return nil
}

func sessionPolicyMapForTelemetry(
	ctx *RequestContext,
	result *selection.SelectionResult,
) map[string]interface{} {
	if policy, ok := protectionLearningPolicyForContext(ctx); ok {
		return policy.ToMap()
	}
	if result != nil && result.SessionPolicy != nil {
		return result.SessionPolicy.ToMap()
	}
	return nil
}
