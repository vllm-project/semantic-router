package extproc

import (
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

const (
	// protectionReasonRetentionMove is the protection reason of a request a
	// retention.move decision routes.
	protectionReasonRetentionMove = "retention_move"
	// selectionMethodRetentionMove is the selection method a move reports:
	// the first model of its rung, without the decision's algorithm.
	selectionMethodRetentionMove = "retention_move"
)

// retentionMove is where a retention.move decision routes a request: from
// the step of its ladder the session holds to the step the move takes. The
// step's rung goes first, the step leading; a step alone on its rung among
// the models that can serve the request fails over to the nearest rungs
// that hold another model, the rung above first.
type retentionMove struct {
	// direction is +1 for a move up the ladder, -1 for a move down and 0
	// for a keep or a move at the ladder's end.
	direction int
	// from is the step the session holds and to the step the move takes.
	from, to config.ModelRef
	rung     []config.ModelRef
	failover []config.ModelRef
	// added marks a step the ladder does not list, which the decision's
	// copy carries for the request.
	added bool
	// ladder is the headers.LadderMove* value of the move.
	ladder string
}

// action is the protection action a move records: move_up or move_down when
// it takes another step, else hold_current (a keep, or a move at the end of
// the ladder).
func (m retentionMove) action() routerLearningAction {
	switch {
	case m.direction > 0:
		return routerLearningActionMoveUp
	case m.direction < 0:
		return routerLearningActionMoveDown
	}
	return routerLearningActionHoldCurrent
}

// candidates are the move's rung among the eligible refs, in the rung's
// order, and, for a step alone on its rung, its failover after it.
func (m retentionMove) candidates(eligible []config.ModelRef) []config.ModelRef {
	rung := refsIn(m.rung, eligible)
	if len(rung) != 1 {
		return rung
	}
	return append(rung, refsIn(m.failover, eligible)...)
}

// refsIn is the refs among eligible, in their order.
func refsIn(refs, eligible []config.ModelRef) []config.ModelRef {
	var kept []config.ModelRef
	for _, ref := range refs {
		if modelRefInEligibility(ref, eligible) {
			kept = append(kept, ref)
		}
	}
	return kept
}

// routesFromHeldStep reports whether a decision routes from the step
// protection holds: a retention.move decision, or one whose retention keeps
// the current model.
func routesFromHeldStep(decision config.Decision) bool {
	return decision.Moves() || keepsCurrentModel(&decision)
}

func keepsCurrentModel(decision *config.Decision) bool {
	return decision.Retention != nil && decision.Retention.KeepCurrentModel != nil && *decision.Retention.KeepCurrentModel
}

// applicableDecisions leaves out the retention.move decisions the request
// cannot take, so the decision engine routes it by the next decision the
// same signals match, and records where each remaining move routes. A move
// does not apply when protection holds no model for the request's key, when
// the held model is not on the ladder, when a move up or down would leave
// the held step in an active tool loop or the held model with provider
// state only it reads, or when no model of the target rung can serve the
// request. A move to a step the ladder does not list, and a decision that
// keeps the current model at another reasoning setting than the held one,
// route the request on a copy that lists the step.
func (r *OpenAIRouter) applicableDecisions(
	ctx *RequestContext,
	candidates []config.Decision,
	facts classification.ConversationFacts,
) []config.Decision {
	if !slices.ContainsFunc(candidates, routesFromHeldStep) {
		return candidates
	}
	held, holding := r.protectionHeldCandidate(ctx)
	applicable := make([]config.Decision, 0, len(candidates))
	for index := range candidates {
		decision := candidates[index]
		switch {
		case decision.Moves():
			move, reason := r.planRetentionMove(ctx, &decision, held, holding, facts)
			if reason != "" {
				logging.ComponentEvent("extproc", "retention_move_not_applicable", map[string]interface{}{
					"request_id": ctx.RequestID,
					"decision":   decision.Name,
					"reason":     reason,
				})
				continue
			}
			if move.added {
				decision.ModelRefs = append(slices.Clone(decision.ModelRefs), move.to)
			}
			if ctx.retentionMoves == nil {
				ctx.retentionMoves = make(map[string]retentionMove)
			}
			ctx.retentionMoves[decision.Name] = move
		case holding && keepsCurrentModel(&decision):
			decision.ModelRefs = refsHoldingStep(decision.ModelRefs, held)
		}
		applicable = append(applicable, decision)
	}
	return applicable
}

// refsHoldingStep is refs with step in place of its model's refs, at the
// first one's place, when refs list its model at another reasoning setting
// only; otherwise refs.
func refsHoldingStep(refs []config.ModelRef, step config.ModelRef) []config.ModelRef {
	first := slices.IndexFunc(refs, func(ref config.ModelRef) bool { return sameLadderModel(ref, step) })
	if first < 0 || candidateWithIdentity(refs, step) != nil {
		return refs
	}
	held := make([]config.ModelRef, 0, len(refs))
	for index, ref := range refs {
		switch {
		case index == first:
			step.Rung = ref.Rung
			held = append(held, step)
		case !sameLadderModel(ref, step):
			held = append(held, ref)
		}
	}
	return held
}

// protectionHeldCandidate is the candidate Router Learning protection holds
// for the request's key, or, for a side request that goes on from its agent's
// conversation, the one it holds for the agent.
func (r *OpenAIRouter) protectionHeldCandidate(ctx *RequestContext) (config.ModelRef, bool) {
	cfg := r.Config.RouterLearning.Protection
	if !r.Config.RouterLearning.Enabled || !cfg.EffectiveEnabled() || ctx.LooperRequest || ctx.Hop != nil {
		return config.ModelRef{}, false
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		return config.ModelRef{}, false
	}
	if key := r.continuedAgentKey(ctx, identity); key != "" {
		if held, ok := candidateHeldUnder(ctx, key); ok {
			return held, true
		}
	}
	return candidateHeldUnder(ctx, identity.memoryKey)
}

// candidateHeldUnder is the candidate protection holds under a memory key.
func candidateHeldUnder(ctx *RequestContext, memoryKey string) (config.ModelRef, bool) {
	snapshot, ok := routerSessionSnapshotForKey(ctx, config.RoutingNamespaceKey(ctx.Routing.RecipeName(), memoryKey))
	if !ok || strings.TrimSpace(snapshot.CurrentModel) == "" {
		return config.ModelRef{}, false
	}
	return heldCandidate(snapshot), true
}

// continuedAgentKey is the memory key of the agent whose conversation an
// auxiliary request goes on from, with the agent's tools. Claude Code asks
// such a request for a line on what a subagent is doing, or for what the user
// may say next, on a copy of the agent's own request, so that it reads the
// prompt the provider has cached for the agent. On another model, or at
// another effort, the provider would write the whole conversation again for
// an answer of a few words, so a decision that keeps serves it on the
// agent's step. The key is "" for any other request: a call without the
// agent's tools shares no prompt with it, and a compaction is routed as its
// recipe says.
func (r *OpenAIRouter) continuedAgentKey(ctx *RequestContext, identity routerLearningIdentity) string {
	if identity.sideClass != config.AgentRequestClassAuxiliary || identity.agentKey == "" ||
		identity.scope != config.RouterLearningScopeConversation || ctx.SemanticRequest == nil || len(ctx.SemanticRequest.Tools) == 0 {
		return ""
	}
	// A compacted conversation is held under the key of the one it continues.
	start := sessionMemoKey{scope: compactionContinuityScope(ctx, identity.sessionID), id: "start\x00" + identity.agentKey}
	if continued, ok := routerCompactionContinuity.get(start, r.sessionMemoTTL(), time.Now()); ok && continued.value != "" {
		return continued.value
	}
	return identity.agentKey
}

// planRetentionMove is where a move decision routes the request, or why it
// cannot.
func (r *OpenAIRouter) planRetentionMove(
	ctx *RequestContext,
	decision *config.Decision,
	held config.ModelRef,
	holding bool,
	facts classification.ConversationFacts,
) (retentionMove, string) {
	if !holding {
		return retentionMove{}, "nothing_held"
	}
	place, onLadder := r.placeOnLadder(decision.ModelRefs, held)
	if !onLadder {
		return retentionMove{}, "held_model_off_ladder"
	}
	move := r.ladderMove(decision.ModelRefs, held, place, decision.Retention.Move, !r.passesReasoningThrough(ctx) && !r.keepsClientEffort(ctx))
	if gate := config.FreshGateOf(decision); gate != nil && gate.Mode == config.FreshGateModeApply && decision.Retention.Move == config.RetentionMoveUp {
		if otherwise, ok := freshGateOtherwise(decision, held); ok {
			move = ladderStep(decision.ModelRefs, held, otherwise, 1)
		}
	}
	if move.direction != 0 && conversationFactsIndicateActiveToolLoop(facts) {
		return retentionMove{}, "active_tool_loop"
	}
	if bound, _ := nonPortableContextBinding(ctx); bound && !sameLadderModel(move.to, held) {
		return retentionMove{}, "provider_state"
	}
	selected := ctx.VSRSelectedDecision
	ctx.VSRSelectedDecision = decision
	servable := r.eligibleLearningModelRefs(move.rung, ctx)
	ctx.VSRSelectedDecision = selected
	if len(servable) == 0 {
		return retentionMove{}, "rung_cannot_serve"
	}
	return move, ""
}

// ladderMove is the step a move takes from held, which place puts on the
// ladder refs make. Up and down go to the next rung, which is the same
// model at the next effort the ladder lists for it, or the next model; past
// the ladder's top or bottom, the held model steps to the next effort it
// accepts. effortSteps is false when the request's effort is not the
// Router's to set (the client's is kept, or the policy is never): a step to
// the same model at another effort would send the same request, so up and
// down go to the nearest rung with another model. next_model goes to the
// nearest rung above with another model, or, at the top, the nearest one
// below. A keep, and a move that can go no further, keep the held step.
func (r *OpenAIRouter) ladderMove(refs []config.ModelRef, held config.ModelRef, place ladderPlace, move string, effortSteps bool) retentionMove {
	switch move {
	case config.RetentionMoveUp, config.RetentionMoveDown:
		direction, from := 1, place.high
		if move == config.RetentionMoveDown {
			direction, from = -1, place.low
		}
		if !effortSteps {
			if others := nearestOtherRung(refs, from, direction, held); len(others) > 0 {
				return ladderStep(refs, held, others[0], direction)
			}
			break
		}
		if rung, ok := nextRung(refs, from, direction); ok {
			return ladderStep(refs, held, leadOf(refs, rung, held), direction)
		}
		if next, ok := r.adjacentEffort(held, direction); ok {
			return addedStep(refs, held, next, from+0.5*float64(direction), direction)
		}
	case config.RetentionMoveNextModel:
		for _, direction := range []int{1, -1} {
			from := place.high
			if direction < 0 {
				from = place.low
			}
			if others := nearestOtherRung(refs, from, direction, held); len(others) > 0 {
				return ladderStep(refs, held, others[0], direction)
			}
		}
	}
	var kept retentionMove
	if place.listed != nil && selection.CandidateIdentity(*place.listed) == selection.CandidateIdentity(held) {
		kept = ladderStep(refs, held, *place.listed, 0)
	} else {
		kept = addedStep(refs, held, held, place.low, 0)
	}
	if move != config.RetentionMoveKeep {
		kept.ladder = headers.LadderMoveEnd
	}
	return kept
}

// ladderStep is a move from held to lead, a step the ladder lists: lead's
// rung, with the rung's other models after it, and the nearest rungs with
// another model as its failover.
func ladderStep(refs []config.ModelRef, held, lead config.ModelRef, direction int) retentionMove {
	at := float64(lead.Rung)
	return retentionMove{
		direction: direction, from: held, to: lead,
		rung:     append([]config.ModelRef{lead}, rungWithout(refs, lead.Rung, lead)...),
		failover: append(nearestOtherRung(refs, at, 1, lead), nearestOtherRung(refs, at, -1, lead)...),
		ladder:   ladderOutcome(held, lead, direction),
	}
}

// addedStep is a move from held to step, which the ladder does not list and
// which sits at at: alone on its place, with the nearest rungs with another
// model as its failover.
func addedStep(refs []config.ModelRef, held, step config.ModelRef, at float64, direction int) retentionMove {
	step.Rung = max(0, int(at))
	return retentionMove{
		direction: direction, from: held, to: step, added: true,
		rung:     []config.ModelRef{step},
		failover: append(nearestOtherRung(refs, at, 1, step), nearestOtherRung(refs, at, -1, step)...),
		ladder:   ladderOutcome(held, step, direction),
	}
}

// ladderOutcome is the headers.LadderMove* value of a move from held to step.
func ladderOutcome(held, step config.ModelRef, direction int) string {
	switch {
	case direction == 0:
		return headers.LadderMoveKeep
	case sameLadderModel(held, step) && direction > 0:
		return headers.LadderMoveEffortUp
	case sameLadderModel(held, step):
		return headers.LadderMoveEffortDown
	case direction > 0:
		return headers.LadderMoveModelUp
	}
	return headers.LadderMoveModelDown
}

// rungCandidates narrows a move decision's eligible candidates to the move's
// step and its failover.
func rungCandidates(move retentionMove, eligible []config.ModelRef, decisionName string) ([]config.ModelRef, error) {
	candidates := move.candidates(eligible)
	if len(candidates) == 0 {
		return nil, fmt.Errorf("%w: no model of the rung of %q in decision %q can serve this request", selection.ErrNoEligibleCandidates, move.to.Model, decisionName)
	}
	return candidates, nil
}

// selectRungCandidate selects the first model of the move's rung that can
// serve the request, with the others of the rung as its failover and no
// other model, and records the move as protection's action.
func (r *OpenAIRouter) selectRungCandidate(
	selCtx *selection.SelectionContext,
	move retentionMove,
	ctx *RequestContext,
) (*config.ModelRef, string, error) {
	resetPinnedSelection(ctx)
	filtered, err := r.capabilityEligibleSelectionContext(selCtx, nil, ctx)
	if err != nil {
		return nil, selectionMethodRetentionMove, err
	}
	if ctx.VSRPolicyEligibleModelRefs != nil {
		ctx.VSRPolicyEligibleModelRefs = cloneModelRefs(filtered.CandidateModels)
	}
	reasoning := fmt.Sprintf("retention.move %s: %s from %s", move.ladder, ladderStepName(move.to), ladderStepName(move.from))
	ctx.ladderMove = move.ladder
	selected, err := r.selectPinnedCandidate(filtered, filtered.CandidateModels[0], reasoning, ctx, move.action(), protectionReasonRetentionMove)
	return selected, selectionMethodRetentionMove, err
}

// movesStep reports whether a retention move takes the request to another
// step of its ladder, which protection's session scope does not hold it
// back from: the move is protection's own action.
func (ctx *RequestContext) movesStep() bool {
	if ctx == nil {
		return false
	}
	switch ctx.ladderMove {
	case headers.LadderMoveEffortUp, headers.LadderMoveEffortDown, headers.LadderMoveModelUp, headers.LadderMoveModelDown:
		return true
	}
	return false
}

// escalates reports whether a retention move took the request up its ladder:
// a higher effort or the next model.
func (ctx *RequestContext) escalates() bool {
	return ctx != nil && (ctx.ladderMove == headers.LadderMoveEffortUp || ctx.ladderMove == headers.LadderMoveModelUp)
}

// ladderStepName names a step in selection reasoning: its model and, with
// reasoning on, its effort.
func ladderStepName(step config.ModelRef) string {
	name := candidateModelIdentity(step)
	switch {
	case step.UseReasoning == nil:
	case !*step.UseReasoning:
		name += " (reasoning off)"
	case step.ReasoningEffort != "":
		name += " (" + step.ReasoningEffort + ")"
	}
	return name
}

// ladderRung is the models refs place on rung, in their order, with the one
// that is first leading.
func ladderRung(refs []config.ModelRef, rung int, first config.ModelRef) []config.ModelRef {
	var models []config.ModelRef
	for _, ref := range refs {
		if ref.Rung != rung {
			continue
		}
		if selection.CandidateIdentity(ref) == selection.CandidateIdentity(first) {
			models = slices.Insert(models, 0, ref)
		} else {
			models = append(models, ref)
		}
	}
	return models
}
