package extproc

import (
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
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
// the rung of its ladder the model protection holds is on to the rung the
// move takes, whose models go in order, the held model first when it is on
// that rung.
type retentionMove struct {
	from, to int
	rung     []config.ModelRef
}

// action is the protection action a move records: move_up or move_down when
// it changes rungs, else hold_current (a keep, or a move at the end of the
// ladder).
func (m retentionMove) action() routerLearningAction {
	switch {
	case m.to > m.from:
		return routerLearningActionMoveUp
	case m.to < m.from:
		return routerLearningActionMoveDown
	}
	return routerLearningActionHoldCurrent
}

// within is the rung's models among refs, in the rung's order.
func (m retentionMove) within(refs []config.ModelRef) []config.ModelRef {
	var kept []config.ModelRef
	for _, ref := range m.rung {
		if modelRefInEligibility(ref, refs) {
			kept = append(kept, ref)
		}
	}
	return kept
}

// applicableDecisions leaves out the retention.move decisions the request
// cannot take, so the decision engine routes it by the next decision the
// same signals match, and records where each remaining move routes. A move
// does not apply when protection holds no model for the request's key, when
// the held model is not on the ladder, when a move up or down would leave
// the held model in an active tool loop or with provider state only it
// reads, or when no model of the target rung can serve the request.
func (r *OpenAIRouter) applicableDecisions(
	ctx *RequestContext,
	candidates []config.Decision,
	facts classification.ConversationFacts,
) []config.Decision {
	if !slices.ContainsFunc(candidates, func(decision config.Decision) bool { return decision.Moves() }) {
		return candidates
	}
	held, holding := r.protectionHeldCandidate(ctx)
	applicable := make([]config.Decision, 0, len(candidates))
	for index := range candidates {
		decision := &candidates[index]
		if !decision.Moves() {
			applicable = append(applicable, *decision)
			continue
		}
		move, reason := r.planRetentionMove(ctx, decision, held, holding, facts)
		if reason != "" {
			logging.ComponentEvent("extproc", "retention_move_not_applicable", map[string]interface{}{
				"request_id": ctx.RequestID,
				"decision":   decision.Name,
				"reason":     reason,
			})
			continue
		}
		if ctx.retentionMoves == nil {
			ctx.retentionMoves = make(map[string]retentionMove)
		}
		ctx.retentionMoves[decision.Name] = move
		applicable = append(applicable, *decision)
	}
	return applicable
}

// protectionHeldCandidate is the candidate Router Learning protection holds
// for the request's key.
func (r *OpenAIRouter) protectionHeldCandidate(ctx *RequestContext) (config.ModelRef, bool) {
	cfg := r.Config.RouterLearning.Protection
	if !r.Config.RouterLearning.Enabled || !cfg.EffectiveEnabled() || ctx.LooperRequest || ctx.Hop != nil {
		return config.ModelRef{}, false
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		return config.ModelRef{}, false
	}
	snapshot, ok := routerSessionSnapshotForKey(ctx, config.RoutingNamespaceKey(ctx.Routing.RecipeName(), identity.memoryKey))
	if !ok || strings.TrimSpace(snapshot.CurrentModel) == "" {
		return config.ModelRef{}, false
	}
	return heldCandidate(snapshot), true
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
	listed := selection.CandidateForModel(decision.ModelRefs, held.Model, &held)
	if listed == nil {
		return retentionMove{}, "held_model_off_ladder"
	}
	move := retentionMove{from: listed.Rung, to: ladderTarget(decision.ModelRefs, listed.Rung, decision.Retention.Move)}
	if move.to != move.from {
		if conversationFactsIndicateActiveToolLoop(facts) {
			return retentionMove{}, "active_tool_loop"
		}
		if bound, _ := nonPortableContextBinding(ctx); bound {
			return retentionMove{}, "provider_state"
		}
	}
	move.rung = ladderRung(decision.ModelRefs, move.to, *listed)
	selected := ctx.VSRSelectedDecision
	ctx.VSRSelectedDecision = decision
	servable := r.eligibleLearningModelRefs(move.rung, ctx)
	ctx.VSRSelectedDecision = selected
	if len(servable) == 0 {
		return retentionMove{}, "rung_cannot_serve"
	}
	return move, ""
}

// ladderTarget is the rung a move takes from rung from: the next rung up or
// down the ladder refs place models on, or from itself for a keep and at the
// ladder's end.
func ladderTarget(refs []config.ModelRef, from int, move string) int {
	rungs := make([]int, 0, len(refs))
	for _, ref := range refs {
		rungs = append(rungs, ref.Rung)
	}
	slices.Sort(rungs)
	rungs = slices.Compact(rungs)
	position, _ := slices.BinarySearch(rungs, from)
	switch {
	case move == config.RetentionMoveUp && position+1 < len(rungs):
		return rungs[position+1]
	case move == config.RetentionMoveDown && position > 0:
		return rungs[position-1]
	}
	return from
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

// rungCandidates narrows a move decision's eligible candidates to its rung,
// in the rung's order. A model alone on its rung keeps the nearest rungs of
// the ladder refs place models on as its failover: the rung above, then the
// rung below.
func rungCandidates(move retentionMove, refs, eligible []config.ModelRef, decisionName string) ([]config.ModelRef, error) {
	rung := move.within(eligible)
	if len(rung) == 0 {
		return nil, fmt.Errorf("%w: no model of rung %d of decision %q can serve this request", selection.ErrNoEligibleCandidates, move.to, decisionName)
	}
	if len(rung) > 1 {
		return rung, nil
	}
	for _, neighbour := range []int{ladderTarget(refs, move.to, config.RetentionMoveUp), ladderTarget(refs, move.to, config.RetentionMoveDown)} {
		if neighbour == move.to {
			continue
		}
		for _, ref := range refs {
			if ref.Rung == neighbour && modelRefInEligibility(ref, eligible) {
				rung = append(rung, ref)
			}
		}
	}
	return rung, nil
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
	ctx.movingRung = move.to != move.from
	selected, err := r.selectPinnedCandidate(filtered, filtered.CandidateModels[0], fmt.Sprintf("retention.move: rung %d from rung %d", move.to, move.from), ctx,
		move.action(), protectionReasonRetentionMove)
	return selected, selectionMethodRetentionMove, err
}

// movesRung reports whether a retention move takes the request to another rung
// of its ladder: protection's own action, which neither the held model's
// shortcut nor the switch guard keeps the session from.
func (ctx *RequestContext) movesRung() bool {
	return ctx != nil && ctx.movingRung
}

// escalates reports whether a retention move took the request up its ladder,
// to a higher rung.
func (ctx *RequestContext) escalates() bool {
	if ctx == nil {
		return false
	}
	move, moved := ctx.retentionMoves[ctx.VSRSelectedDecisionName]
	return moved && move.to > move.from
}
