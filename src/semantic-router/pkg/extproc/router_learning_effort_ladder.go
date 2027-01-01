package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A step of a retention.move ladder is a model at a reasoning setting: a
// ladder may list one model on several rungs at different efforts, as in
// Haiku, Sonnet medium, Sonnet high, Opus medium. A session can hold a step
// the ladder does not list, such as an effort a fresh decision chose or one
// a move past the ladder's top reached; it sits among its model's listed
// steps by effort. A model without effort control is one step wherever the
// ladder lists it.

// ladderPlace is where a step sits on a ladder: on the rung that lists it,
// or half a rung beside its model's listed step of the nearest effort. A
// model without effort control listed on several rungs spans them, from low
// to high.
type ladderPlace struct {
	low, high float64
	// listed is the ladder's ref for the step, nil for a step it does not
	// list.
	listed *config.ModelRef
}

// sameLadderModel reports whether two refs name one model: the same model
// and adapter, at any reasoning setting.
func sameLadderModel(a, b config.ModelRef) bool {
	return a.Model == b.Model && a.LoRAName == b.LoRAName
}

// stepEffortRank orders the steps of one model: reasoning off lowest, then
// reasoning on at its effort in effortOrder. ok is false for a model without
// effort control, and for an effort effortOrder does not name.
func (r *OpenAIRouter) stepEffortRank(step config.ModelRef) (int, bool) {
	family := r.getModelReasoningFamily(step.Model)
	if family == nil {
		return 0, false
	}
	if step.UseReasoning == nil || !*step.UseReasoning {
		return -1, true
	}
	if len(family.Levels) == 0 {
		return 0, true
	}
	effort := step.ReasoningEffort
	if effort == "" || !reasoningFamilyAllowsEffort(family, effort) {
		effort = r.getReasoningEffort(nil, step.Model)
	}
	rank := slices.Index(effortOrder, effort)
	return rank, rank >= 0
}

// placeOnLadder places step on the ladder refs make, or reports that the
// ladder does not list its model.
func (r *OpenAIRouter) placeOnLadder(refs []config.ModelRef, step config.ModelRef) (ladderPlace, bool) {
	var same []*config.ModelRef
	for index := range refs {
		if sameLadderModel(refs[index], step) {
			same = append(same, &refs[index])
		}
	}
	if len(same) == 0 {
		return ladderPlace{}, false
	}
	listed := candidateWithIdentity(refs, step)
	if r.getModelReasoningFamily(step.Model) == nil {
		return spanOf(same, listed), true
	}
	if listed != nil {
		return placeAt(listed), true
	}
	if rank, ranked := r.stepEffortRank(step); ranked {
		var below, above *config.ModelRef
		belowRank, aboveRank := 0, 0
		for _, ref := range same {
			refRank, ok := r.stepEffortRank(*ref)
			switch {
			case !ok:
			case refRank == rank:
				return placeAt(ref), true
			case refRank < rank && (below == nil || refRank > belowRank):
				below, belowRank = ref, refRank
			case refRank > rank && (above == nil || refRank < aboveRank):
				above, aboveRank = ref, refRank
			}
		}
		switch {
		case below != nil:
			return ladderPlace{low: float64(below.Rung) + 0.5, high: float64(below.Rung) + 0.5}, true
		case above != nil:
			return ladderPlace{low: float64(above.Rung) - 0.5, high: float64(above.Rung) - 0.5}, true
		}
	}
	return spanOf(same, nil), true
}

// spanOf is the place of a model the ladder lists as same and whose steps
// are one: from its lowest rung to its highest, at listed, else at its
// lowest ref.
func spanOf(same []*config.ModelRef, listed *config.ModelRef) ladderPlace {
	lowest := same[0]
	place := placeAt(lowest)
	for _, ref := range same[1:] {
		if ref.Rung < lowest.Rung {
			lowest = ref
		}
		place.low, place.high = min(place.low, float64(ref.Rung)), max(place.high, float64(ref.Rung))
	}
	place.listed = lowest
	if listed != nil {
		place.listed = listed
	}
	return place
}

func placeAt(ref *config.ModelRef) ladderPlace {
	rung := float64(ref.Rung)
	return ladderPlace{low: rung, high: rung, listed: ref}
}

// nextRung is the nearest rung refs place a model on beyond from, above it
// for direction +1 and below it for -1.
func nextRung(refs []config.ModelRef, from float64, direction int) (int, bool) {
	found, best := false, 0
	for _, ref := range refs {
		rung := float64(ref.Rung)
		if (direction > 0 && rung > from || direction < 0 && rung < from) &&
			(!found || direction > 0 && ref.Rung < best || direction < 0 && ref.Rung > best) {
			found, best = true, ref.Rung
		}
	}
	return best, found
}

// rungWithout is the refs on rung that are not step's model, in their order.
func rungWithout(refs []config.ModelRef, rung int, step config.ModelRef) []config.ModelRef {
	var models []config.ModelRef
	for _, ref := range refs {
		if ref.Rung == rung && !sameLadderModel(ref, step) {
			models = append(models, ref)
		}
	}
	return models
}

// nearestOtherRung is the refs of the nearest rung beyond from, above it for
// direction +1 and below it for -1, that holds a model other than step's,
// without step's model.
func nearestOtherRung(refs []config.ModelRef, from float64, direction int, step config.ModelRef) []config.ModelRef {
	for rung, ok := nextRung(refs, from, direction); ok; rung, ok = nextRung(refs, float64(rung), direction) {
		if others := rungWithout(refs, rung, step); len(others) > 0 {
			return others
		}
	}
	return nil
}

// leadOf is the ref a move to rung routes to first: step's model there,
// so a step keeps its model where the rung lists it, else the rung's first.
func leadOf(refs []config.ModelRef, rung int, step config.ModelRef) config.ModelRef {
	first := -1
	for index, ref := range refs {
		if ref.Rung != rung {
			continue
		}
		if sameLadderModel(ref, step) {
			return ref
		}
		if first < 0 {
			first = index
		}
	}
	return refs[first]
}

// acceptedEfforts are the efforts a model accepts, lowest first: its
// reasoning family's levels that effortOrder names, as far as every provider
// binding of the model that narrows them takes them.
func (r *OpenAIRouter) acceptedEfforts(model string) []string {
	family := r.getModelReasoningFamily(model)
	if family == nil {
		return nil
	}
	var accepted []string
	for _, level := range effortOrder {
		if slices.Contains(family.Levels, level) && r.providersAcceptEffort(model, level) {
			accepted = append(accepted, level)
		}
	}
	return accepted
}

// providersAcceptEffort reports whether model, and every provider binding of it,
// lists effort where it lists the efforts it takes.
func (r *OpenAIRouter) providersAcceptEffort(model, effort string) bool {
	if r.Config == nil {
		return true
	}
	params, ok := r.Config.ModelConfig[model]
	if !ok {
		return true
	}
	if len(params.ReasoningEfforts) > 0 && !slices.Contains(params.ReasoningEfforts, effort) {
		return false
	}
	for _, endpoint := range params.PreferredEndpoints {
		if profile, ok := r.Config.ProviderProfiles[endpoint]; ok && len(profile.ReasoningEfforts) > 0 &&
			!slices.Contains(profile.ReasoningEfforts, effort) {
			return false
		}
	}
	return true
}

// adjacentEffort is step's model at the next effort it accepts above step's,
// for direction +1, or below it, for -1: the step a move past the ladder's
// top or bottom takes. A move down never turns reasoning off.
func (r *OpenAIRouter) adjacentEffort(step config.ModelRef, direction int) (config.ModelRef, bool) {
	rank, ranked := r.stepEffortRank(step)
	if !ranked {
		return config.ModelRef{}, false
	}
	efforts := r.acceptedEfforts(step.Model)
	if direction < 0 {
		slices.Reverse(efforts)
	}
	for _, effort := range efforts {
		if level := slices.Index(effortOrder, effort); direction > 0 && level > rank || direction < 0 && level < rank {
			next := step
			on := true
			next.UseReasoning, next.ReasoningEffort, next.Rung = &on, effort, 0
			if next.ReasoningMode == config.ReasoningModeDisabled {
				next.ReasoningMode = ""
			}
			return next, true
		}
	}
	return config.ModelRef{}, false
}
