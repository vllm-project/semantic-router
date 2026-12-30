package extproc

import (
	"slices"
	"strings"
	"time"

	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

const (
	// toolTurnHoldReason is the protection reason of a held tool turn.
	toolTurnHoldReason = "tool_loop_continuation"
	// harnessTurnHoldReason is the protection reason of a held turn the
	// agent's harness wrote.
	harnessTurnHoldReason = "harness_turn_continuation"
	// selectionMethodHoldDecision is the selection method a held tool turn
	// reports: the held model, without the decision's algorithm.
	selectionMethodHoldDecision = "hold_decision"
)

// toolTurnHold is what a tool-loop continuation reuses under
// hold_decision_on_tool_turns: the decision and model its protection key
// holds from the request that gave the user instruction the loop serves.
type toolTurnHold struct {
	decision  *config.Decision
	candidate config.ModelRef
	// rung is the held step's rung, as a keep routes it: the held model
	// first, then the others of its rung as its failover, or, on a ladder,
	// the nearest rungs with another model for a step alone on its rung. A
	// decision without a ladder has all its models on rung 0.
	rung retentionMove
	// continuation marks the first request of a compacted conversation that
	// carries its instruction in flight again, which keeps the step it was
	// held on whatever its turn.
	continuation bool
	// harness marks a turn the agent's harness wrote (requestTurnKind), such
	// as a subagent's report, which goes on with the instruction it follows.
	harness bool
	// unavailable marks an instruction the decision model gave no reading,
	// which its recipe's no_reading policy keeps on its session's step, and
	// start one whose session held none, which starts on the policy's step
	// (noReadingHold).
	unavailable bool
	start       bool
	// refusal marks a turn held on another vendor's model the session was
	// handed to after the provider refused its instruction's answer
	// (handOverAfterRefusal).
	refusal bool
	// handoff marks a turn that moves its loop along the decision's handoff,
	// from the opener the instruction was decided on or back to it
	// (planHandoff).
	handoff plannedHandoff
	opener  config.ModelRef
}

// holdOn is the decision a tool turn held on step routes by: decision, or a
// copy that lists step when decision lists its model at another reasoning
// setting only, as after a move to a step the ladder does not list or a
// keep of the current model, and the step's rung. It reports false when
// decision does not list step's model.
func (r *OpenAIRouter) holdOn(decision *config.Decision, step config.ModelRef) (*config.Decision, retentionMove, bool) {
	held := *decision
	if !decision.Moves() {
		held.ModelRefs = refsHoldingStep(decision.ModelRefs, step)
		listed := candidateWithIdentity(held.ModelRefs, step)
		if listed == nil {
			return nil, retentionMove{}, false
		}
		return &held, retentionMove{from: step, to: step, rung: ladderRung(held.ModelRefs, listed.Rung, *listed), ladder: headers.LadderMoveHold}, true
	}
	place, onLadder := r.placeOnLadder(decision.ModelRefs, step)
	if !onLadder {
		return nil, retentionMove{}, false
	}
	var rung retentionMove
	if listed := candidateWithIdentity(decision.ModelRefs, step); listed != nil {
		rung = ladderStep(decision.ModelRefs, step, *listed, 0)
	} else {
		rung = addedStep(decision.ModelRefs, step, step, place.low, 0)
		held.ModelRefs = append(slices.Clone(decision.ModelRefs), rung.to)
	}
	rung.ladder = headers.LadderMoveHold
	return &held, rung, true
}

// heldToolTurn reports the hold a request takes. Protection runs with
// hold_decision_on_tool_turns, and the request continues an active tool loop
// of the user turn whose decision its key holds, by the turn it counts or by
// the tool call it answers (answersInstruction), for the same user, or is the
// first request of a compacted conversation that carries its instruction in
// flight again (continueConversation), or ends with a turn the
// agent's harness wrote (requestTurnKind); those two hold whatever their
// turn. The decision is still the recipe's and lists the held model, which
// can serve the request. A recipe whose rules route by tool results is
// evaluated on every turn. A held turn's new content still meets the
// recipe's tool-result guards first (toolTurnGuardPasses).
func (r *OpenAIRouter) heldToolTurn(
	originalModel string,
	facts classification.ConversationFacts,
	ctx *RequestContext,
	candidates []config.Decision,
) (toolTurnHold, bool) {
	cfg := r.Config.RouterLearning.Protection
	if !r.Config.RouterLearning.Enabled || !cfg.EffectiveEnabled() || !cfg.HoldDecisionOnToolTurns ||
		ctx.LooperRequest || ctx.Hop != nil || !r.requestModelActsAsAuto(originalModel) {
		return toolTurnHold{}, false
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		return toolTurnHold{}, false
	}
	continuation, harness := ctx.continuesCompaction(), ctx.harnessTurn()
	anyTurn := continuation || harness
	if !anyTurn && !conversationFactsIndicateActiveToolLoop(facts) {
		return toolTurnHold{}, false
	}
	snapshot, ok := routerSessionSnapshotForKey(ctx, sessionStateKey(ctx, identity.memoryKey))
	if !ok || (!anyTurn && snapshot.DecisionTurn != facts.TurnIndex+1 && !ctx.answersInstruction(snapshot.DecisionTurn) && !ctx.toolLoopAnswersHarnessTurn()) || strings.TrimSpace(snapshot.CurrentModel) == "" ||
		snapshot.UserID != extractUserID(ctx) {
		return toolTurnHold{}, false
	}
	hold, ok := r.holdOnSnapshot(ctx, snapshot.LastDecisionName, heldCandidate(snapshot), candidates)
	if !ok {
		return toolTurnHold{}, false
	}
	if classifier := r.classifierForRequest(ctx); classifier == nil || classifier.ReadsToolResults() {
		return toolTurnHold{}, false
	}
	hold.continuation, hold.harness = continuation, harness && !continuation
	owner := sessionStateKey(ctx, identity.memoryKey)
	hold.refusal = r.heldAfterRefusal(ctx, owner, hold.candidate)
	r.planHandoff(ctx, owner, facts, &hold)
	return hold, true
}

// holdOnSnapshot holds candidate on the decision whose state key a session
// last held it under, when that decision is still a candidate, selects a
// model in apply or bypass mode, lists the candidate's model and the
// candidate can serve the request.
func (r *OpenAIRouter) holdOnSnapshot(ctx *RequestContext, decisionKey string, candidate config.ModelRef, candidates []config.Decision) (toolTurnHold, bool) {
	listed := decisionWithStateKey(ctx.Routing.SessionScope(), decisionKey, candidates)
	if listed == nil || listed.Adaptations.ProtectionMode() == config.DecisionAdaptationModeObserve ||
		listed.GetFastResponseConfig() != nil || listed.Action != nil || r.shouldUseLooper(listed) {
		return toolTurnHold{}, false
	}
	held, rung, ok := r.holdOn(listed, candidate)
	// An image is no reason to decide anew: where the model reads none and another
	// of the decision's does, that one serves the turn (selectHeldCandidate).
	view := *ctx
	view.VSRSelectedCandidate = &candidate
	if !ok || !r.heldCandidateServes(&view, held, candidate) {
		return toolTurnHold{}, false
	}
	return toolTurnHold{decision: held, candidate: candidate, rung: rung}, true
}

// routerSessionSnapshotForKey reads protection state the way selection does:
// from the request's preview snapshot when it has one, else live memory.
func routerSessionSnapshotForKey(ctx *RequestContext, key string) (sessiontelemetry.RouterSessionSnapshot, bool) {
	if ctx.learningPreview != nil {
		return ctx.learningPreview.session(key)
	}
	return ctx.sessions.Snapshot(key, time.Now())
}

// decisionWithStateKey is the recipe decision whose state key is key.
func decisionWithStateKey(recipe config.RecipeName, key string, candidates []config.Decision) *config.Decision {
	if strings.TrimSpace(key) == "" {
		return nil
	}
	for index := range candidates {
		if config.RoutingDecisionKey(recipe, candidates[index].Name) == key {
			return &candidates[index]
		}
	}
	return nil
}

// heldCandidate is the candidate a key holds, or its model when the stored
// candidate names another.
func heldCandidate(snapshot sessiontelemetry.RouterSessionSnapshot) config.ModelRef {
	if candidate := snapshot.CurrentCandidate; candidate != nil && candidate.Model == snapshot.CurrentModel {
		return *candidate
	}
	return config.ModelRef{Model: snapshot.CurrentModel}
}

// candidateWithIdentity is the ref among refs that is candidate: the same
// model, adapter and reasoning settings.
func candidateWithIdentity(refs []config.ModelRef, candidate config.ModelRef) *config.ModelRef {
	for index := range refs {
		if selection.CandidateIdentity(refs[index]) == selection.CandidateIdentity(candidate) {
			return &refs[index]
		}
	}
	return nil
}

// heldCandidateServes reports whether the held decision still lists the
// candidate and the candidate can serve this request: its context window,
// its capabilities and the recipe's candidate requirements, as selection
// checks a learning candidate under that decision.
func (r *OpenAIRouter) heldCandidateServes(ctx *RequestContext, held *config.Decision, candidate config.ModelRef) bool {
	if candidateWithIdentity(held.ModelRefs, candidate) == nil {
		return false
	}
	selected := ctx.VSRSelectedDecision
	ctx.VSRSelectedDecision = held
	defer func() { ctx.VSRSelectedDecision = selected }()
	return len(r.eligibleLearningModelRefs([]config.ModelRef{candidate}, ctx)) == 1
}

// applyToolTurnHold routes a held tool turn: the held decision as if it had
// matched, with its plugins, and the held model, without signals or the
// decision's algorithm. The recipe's authz bindings still run, and the
// answer is not offered to the response cache, since the turn's full PII
// check did not run.
func (r *OpenAIRouter) applyToolTurnHold(
	hold toolTurnHold,
	originalModel string,
	signalInput signalEvaluationInput,
	userContent string,
	ctx *RequestContext,
) (string, float64, entropy.ReasoningDecision, string, error) {
	if err := r.classifierForRequest(ctx).CheckAuthzFromHeaders(ctx.Headers); err != nil {
		return "", 0, entropy.ReasoningDecision{}, "", err
	}
	ensureContextTokenCount(ctx, signalInput)
	ctx.ResponseStage = responseStageInput(signalInput)
	ctx.CacheWriteBypass = true
	ctx.toolTurnHold = &hold
	observeDecisionIdentity(ctx, trace.SpanFromContext(ctx.TraceContext), hold.decision)
	logging.ComponentEvent("extproc", "tool_turn_decision_held", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   hold.decision.Name,
		"model":      hold.candidate.Model,
		"turn_kind":  ctx.turnKind(),
	})
	return r.finalizeDecisionEvaluation(&decision.DecisionResult{Decision: hold.decision}, originalModel, userContent, ctx)
}

// selectHeldCandidate selects the held model among the decision's eligible
// candidates, which stay its fallbacks, and records the hold as protection's
// action. When the held model turns out not to serve the request, the hold
// ends and the decision selects as on any turn.
func (r *OpenAIRouter) selectHeldCandidate(
	selCtx *selection.SelectionContext,
	hold *toolTurnHold,
	ctx *RequestContext,
) (*config.ModelRef, string, error) {
	resetPinnedSelection(ctx)
	filtered, err := r.capabilityEligibleSelectionContext(selCtx, nil, ctx)
	if err != nil {
		return nil, selectionMethodHoldDecision, err
	}
	listed := candidateWithIdentity(filtered.CandidateModels, hold.candidate)
	if listed == nil {
		ctx.toolTurnHold = nil
		return r.selectModelFromCandidates(filtered, hold.decision.Algorithm, ctx)
	}
	reasoning, reason, ladder := "router_learning protection: tool turn holds its decision", toolTurnHoldReason, headers.LadderMoveHold
	switch {
	case hold.refusal:
		reasoning, reason = "router_learning protection: the provider refused the instruction's answer, so its turns go to another vendor", refusalSwitchReason
	case hold.handoff == handoffGiven:
		reasoning, reason, ladder = "router_learning protection: the work is under way, so the rest of the tool loop goes to the decision's handoff model", plannedHandoffReason, headers.LadderMoveHandoff
	case hold.handoff == handoffReturned:
		reasoning, reason, ladder = "router_learning protection: the handoff model kept failing, so the tool loop goes back to its instruction's model", handoffReturnReason, headers.LadderMoveReturn
	case hold.continuation:
		reasoning, reason, ladder = "router_learning protection: a compacted conversation keeps its step", compactionContinuationReason, headers.LadderMoveKeep
	case hold.harness:
		reasoning, reason = "router_learning protection: a turn the agent's harness wrote holds its instruction's decision", harnessTurnHoldReason
	case hold.unavailable:
		reasoning, reason, ladder = "router_learning protection: the decision model gave the instruction no reading ("+ctx.noReadingCause+"), so it keeps its session's step",
			decisionUnavailableReason, headers.LadderMoveKeep
	case hold.start:
		reasoning, reason, ladder = "router_learning protection: the decision model gave the instruction no reading ("+ctx.noReadingCause+"), so it starts on its recipe's start step",
			decisionUnavailableReason, headers.LadderMoveFresh
	}
	selected, err := r.selectPinnedCandidate(filtered, *listed, reasoning, ctx, routerLearningActionHoldDecision, reason)
	if err == nil {
		ctx.ladderMove = ladder
	}
	return selected, selectionMethodHoldDecision, err
}

// resetPinnedSelection clears what an earlier selection of the request left
// before a selection that does not run the decision's algorithm.
func resetPinnedSelection(ctx *RequestContext) {
	ctx.VSRSelectedCandidate = nil
	ctx.VSRSelectionTrace = nil
	ctx.dispatchSelection = nil
	ctx.pendingSessionDecision = nil
}

// selectPinnedCandidate selects primary, which the caller chose without the
// decision's algorithm, through Router Learning like any selection; the
// other candidates of filtered stay its fallbacks, in their order. The
// caller's choice is protection's action, which Replay, x-vsr-trace and the
// staged session decision report.
func (r *OpenAIRouter) selectPinnedCandidate(
	filtered *selection.SelectionContext,
	primary config.ModelRef,
	reasoning string,
	ctx *RequestContext,
	action routerLearningAction,
	reason string,
) (*config.ModelRef, error) {
	base := (&selection.SelectionResult{
		Score:      1,
		Confidence: 1,
		Method:     selection.MethodStatic,
		Tier:       selection.TierSupported,
		Reasoning:  reasoning,
		AllScores:  map[string]float64{primary.Model: 1},
	}).WithCandidate(primary)
	recordCtx, result, selected, _, err := r.applyRouterLearning(filtered, base, &primary, ctx)
	if err != nil {
		return nil, err
	}
	if ctx.VSRProgressGateError != nil {
		return nil, ctx.VSRProgressGateError
	}
	recordProtectionAction(ctx, r.Config.RouterLearning.Protection, action, reason)
	ctx.VSRSelectionReasoning = boundedSelectionReasoning(result.Reasoning)
	ctx.dispatchSelection = result
	ctx.VSRSelectedCandidate = (&selection.SelectionResult{}).WithCandidate(*selected).SelectedCandidate
	stageAgenticSessionDecision(recordCtx, result, selected, ctx)
	return selected, nil
}

// recordProtectionAction records an action taken outside protection's own
// policy as protection's action.
func recordProtectionAction(ctx *RequestContext, cfg config.RouterLearningProtectionConfig, action routerLearningAction, reason string) {
	policy, ok := ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	if !ok {
		policy = newProtectionPolicy(ctx, cfg, protectionMode(ctx), action, reason, cfg.EffectiveScope())
	}
	policy.Action = action
	policy.Reason = reason
	ctx.VSRLearningPolicies.Set(policy)
	ctx.VSRLearningPolicy = &policy
}
