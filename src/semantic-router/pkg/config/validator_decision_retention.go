package config

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// validateDecisionRetentionContracts keeps the YAML surface aligned with the
// DSL RETENTION validation rules. DSL authors get diagnostics before
// compilation; direct YAML users still need the same hard checks at load.
func validateDecisionRetentionContracts(cfg *RouterConfig) error {
	if cfg == nil {
		return nil
	}
	decisions := cfg.AllRoutingDecisions()
	for index := range decisions {
		decision := &decisions[index]
		if err := validateDecisionLadder(decision); err != nil {
			return err
		}
		if decision.Retention == nil {
			continue
		}
		if err := validateDecisionRetention(fmt.Sprintf("decision '%s'", decision.Name), decision.Retention); err != nil {
			return err
		}
		if decision.Moves() && (!cfg.RouterLearning.Enabled || !cfg.RouterLearning.Protection.EffectiveEnabled()) {
			logging.Warnf("decision '%s' retention: move moves from the model Router Learning protection holds; with protection off the decision never applies", decision.Name)
		}
	}
	return nil
}

func validateDecisionRetention(context string, retention *DecisionRetention) error {
	if retention.TTLTurns != nil && *retention.TTLTurns < 0 {
		return fmt.Errorf("%s retention: ttl_turns must be >= 0, got %d", context, *retention.TTLTurns)
	}
	if retention.Drop != nil && *retention.Drop && retention.TTLTurns != nil && *retention.TTLTurns > 0 {
		return fmt.Errorf("%s retention: drop=true conflicts with ttl_turns=%d", context, *retention.TTLTurns)
	}
	warnDecisionRetentionNoOp(context, retention)
	return nil
}

func warnDecisionRetentionNoOp(context string, retention *DecisionRetention) {
	if retention.Drop == nil && retention.TTLTurns == nil &&
		retention.KeepCurrentModel == nil && retention.PreferPrefixRetention == nil && retention.Move == "" {
		logging.Warnf("%s retention: empty block has no effect. Set drop, ttl_turns, keep_current_model, prefer_prefix_retention, or move", context)
		return
	}
	if retention.TTLTurns != nil && *retention.TTLTurns == 0 && retention.Drop == nil {
		logging.Warnf("%s retention: ttl_turns=0 without drop is likely a no-op. Add drop: true to evict, or remove ttl_turns", context)
	}
}

// validateDecisionLadder checks retention.move and the modelRefs[].rung
// ladder it moves along: rungs only on a decision that moves, a known move
// of a decision that routes to one of its models, each model once on the
// ladder at each reasoning setting, so that a step can raise the effort on
// the same model, and two rungs or more to move up or down along. A
// next_model ladder of one model, which never moves, is only warned about.
func validateDecisionLadder(decision *Decision) error {
	context := fmt.Sprintf("decision '%s'", decision.Name)
	for index, ref := range decision.ModelRefs {
		if ref.Rung < 0 {
			return fmt.Errorf("%s modelRefs[%d].rung must be >= 0, got %d", context, index, ref.Rung)
		}
		if ref.Rung > 0 && !decision.Moves() {
			return fmt.Errorf("%s modelRefs[%d].rung places %q on the ladder retention.move moves along; set retention.move, or drop rung", context, index, ref.Model)
		}
	}
	for _, iteration := range decision.CandidateIterations {
		for _, ref := range iteration.Models {
			if ref.Rung != 0 {
				return fmt.Errorf("%s candidateIterations: rung places a model on the decision's modelRefs ladder; drop it from %q", context, ref.Model)
			}
		}
	}
	if !decision.Moves() {
		return nil
	}
	move := decision.Retention.Move
	switch move {
	case RetentionMoveUp, RetentionMoveDown, RetentionMoveKeep, RetentionMoveNextModel:
	default:
		return fmt.Errorf("%s retention: move must be %s, %s, %s or %s, got %q", context, RetentionMoveUp, RetentionMoveDown, RetentionMoveKeep, RetentionMoveNextModel, move)
	}
	switch {
	case decision.Retention.KeepCurrentModel != nil && *decision.Retention.KeepCurrentModel:
		return fmt.Errorf("%s retention: keep_current_model and move both route from the model protection holds; use move: %s", context, RetentionMoveKeep)
	case len(decision.ModelRefs) == 0:
		return fmt.Errorf("%s retention: move moves along the decision's modelRefs; list them with their rungs", context)
	case decision.Algorithm != nil:
		return fmt.Errorf("%s retention: move routes to the first model of a rung, with the others of the rung as its failover; drop algorithm", context)
	case decision.Action != nil || decision.GetFastResponseConfig() != nil:
		return fmt.Errorf("%s retention: move routes to a model of the ladder, and the decision answers without one", context)
	}
	rungs := make(map[int]bool)
	models := make(map[string]bool)
	placed := make(map[ladderPlace]int)
	for index, ref := range decision.ModelRefs {
		place := ladderPlaceOf(ref)
		if first, ok := placed[place]; ok {
			return fmt.Errorf("%s modelRefs[%d]: %q is on the ladder already, as modelRefs[%d]; a model at one reasoning setting has one rung", context, index, ref.Model, first)
		}
		placed[place] = index
		rungs[ref.Rung] = true
		models[ref.Model+"\x00"+ref.LoRAName] = true
	}
	if move != RetentionMoveKeep && len(rungs) < 2 {
		return fmt.Errorf("%s retention: move: %s needs a ladder of two rungs or more; set modelRefs[].rung", context, move)
	}
	if move == RetentionMoveNextModel && len(models) < 2 {
		logging.Warnf("%s retention: move: %s on a ladder of one model never moves; list another model", context, move)
	}
	return nil
}

// ladderPlace is what makes a model one place on a ladder: the model, its
// adapter and its reasoning settings.
type ladderPlace struct {
	model, lora, mode, effort string
	reasoning                 string
}

func ladderPlaceOf(ref ModelRef) ladderPlace {
	place := ladderPlace{model: ref.Model, lora: ref.LoRAName, mode: ref.ReasoningMode, effort: ref.ReasoningEffort}
	if ref.UseReasoning != nil {
		place.reasoning = fmt.Sprint(*ref.UseReasoning)
	}
	return place
}
