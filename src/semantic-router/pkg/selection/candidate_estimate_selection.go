package selection

import (
	"context"
	"math"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

// applies reports whether the estimates choose the selection.
func (estimates *MultiFactorEstimates) applies() bool {
	return estimates != nil && estimates.Estimate != nil && estimates.Mode == config.MultiFactorEstimatesModeApply
}

// observeEstimates asks for the estimates once the base selection is made,
// and records the candidate the objective would have chosen with them, from
// the same live signals the base selection read; nil when the decision turns
// no estimates on.
func (s *MultiFactorSelector) observeEstimates(
	ctx context.Context,
	selCtx *SelectionContext,
	eligible, dropped []config.ModelRef,
	signals []signalSet,
	base *SelectionResult,
) *selectiontrace.CandidateEstimates {
	recorded := s.estimateCandidates(ctx, selCtx, eligible)
	if recorded == nil {
		return nil
	}
	recorded.BaseChoice = selectedCandidate(base)
	if recorded.FallbackReason = s.incompleteEstimates(recorded); recorded.FallbackReason != "" {
		return recorded
	}
	if choice, err := s.selectWithinSLO(selCtx, eligible, dropped, signals, recorded); err == nil {
		recorded.EstimateChoice = selectedCandidate(choice)
	}
	return recorded
}

// selectApplyingEstimates asks for the estimates first, since the objective
// reads them, then reads the live signals. When every candidate within the
// SLO ceilings has what the objective reads, the estimates choose; otherwise
// the selection falls back to the one made without estimates. Both choices
// are recorded.
func (s *MultiFactorSelector) selectApplyingEstimates(
	ctx context.Context,
	selCtx *SelectionContext,
	eligible, dropped []config.ModelRef,
) (*SelectionResult, error) {
	recorded := s.estimateCandidates(ctx, selCtx, eligible)
	signals := s.gatherSignals(eligible, selCtx)
	base, baseErr := s.selectWithinSLO(selCtx, eligible, dropped, slices.Clone(signals), nil)
	recorded.BaseChoice = selectedCandidate(base)
	if recorded.FallbackReason = s.incompleteEstimates(recorded); recorded.FallbackReason != "" {
		if base != nil {
			base.Reasoning += "; estimates not applied: " + string(recorded.FallbackReason)
		}
		return resultWithEstimates(base, recorded), baseErr
	}
	result, err := s.selectWithinSLO(selCtx, eligible, dropped, signals, recorded)
	if err != nil {
		return nil, err
	}
	recorded.Applied = true
	recorded.EstimateChoice = selectedCandidate(result)
	return resultWithEstimates(result, recorded), nil
}

// incompleteEstimates is why the objective cannot choose with the estimates,
// empty when it can: every candidate needs an available estimate, and an
// estimated cost when the utility objective or the estimated cost ceiling
// reads one. Estimated and catalog values are never mixed in one pool.
func (s *MultiFactorSelector) incompleteEstimates(estimates *selectiontrace.CandidateEstimates) selectiontrace.EstimateFallbackReason {
	for _, estimate := range estimates.Candidates {
		if estimate.Status != selectiontrace.EstimateAvailable || estimate.SuccessProbability == nil {
			return selectiontrace.FallbackEstimateUnavailable
		}
	}
	if s.config.Objective.Strategy != config.MultiFactorObjectiveUtility && s.config.SLO.MaxEstimatedCost <= 0 {
		return ""
	}
	for _, estimate := range estimates.Candidates {
		if estimate.EstimatedCost == nil {
			return selectiontrace.FallbackEstimatedCostUnavailable
		}
	}
	return ""
}

func estimatesByCandidate(estimates *selectiontrace.CandidateEstimates) map[CandidateID]selectiontrace.CandidateEstimate {
	byCandidate := make(map[CandidateID]selectiontrace.CandidateEstimate, len(estimates.Candidates))
	for _, estimate := range estimates.Candidates {
		byCandidate[CandidateIdentity(estimate.Candidate)] = estimate
	}
	return byCandidate
}

// applyEstimatedCostCeiling removes the candidates whose estimated request
// cost exceeds max_estimated_cost.
func (s *MultiFactorSelector) applyEstimatedCostCeiling(
	candidates []config.ModelRef,
	signals []signalSet,
	estimated map[CandidateID]selectiontrace.CandidateEstimate,
) ([]config.ModelRef, []signalSet, int) {
	ceiling := s.config.SLO.MaxEstimatedCost
	if ceiling <= 0 {
		return candidates, signals, 0
	}
	keptCandidates := make([]config.ModelRef, 0, len(candidates))
	keptSignals := make([]signalSet, 0, len(signals))
	excluded := 0
	for index, candidate := range candidates {
		if cost := estimated[CandidateIdentity(candidate)].EstimatedCost; cost != nil && *cost > ceiling {
			logging.Debugf("[MultiFactor] dropping %s: estimated cost %.6g > %.6g", candidate.Model, *cost, ceiling)
			excluded++
			continue
		}
		keptCandidates = append(keptCandidates, candidate)
		keptSignals = append(keptSignals, signals[index])
	}
	return keptCandidates, keptSignals, excluded
}

// applyEstimatedSignals makes each candidate's estimate the objective's
// quality and cost: its success probability and its estimated request cost,
// without catalog evidence. Latency and load stay the live signals.
func applyEstimatedSignals(signals []signalSet, estimated map[CandidateID]selectiontrace.CandidateEstimate) {
	for index := range signals {
		signal := &signals[index]
		estimate := estimated[CandidateIdentity(signal.candidate)]
		signal.quality, signal.hasQ, signal.evidence = 0, false, nil
		if estimate.SuccessProbability != nil {
			signal.quality, signal.hasQ = *estimate.SuccessProbability, true
		}
		signal.cost, signal.hasCost = 0, false
		if estimate.EstimatedCost != nil {
			signal.cost, signal.hasCost = *estimate.EstimatedCost, true
		}
	}
}

// applyEstimatedNoCandidatePolicy applies on_no_candidates when the
// estimates choose: cheapest is the candidate within the SLO ceilings with
// the lowest estimated cost, which can exceed the estimated cost ceiling.
func (s *MultiFactorSelector) applyEstimatedNoCandidatePolicy(
	selCtx *SelectionContext,
	eligible []config.ModelRef,
	estimated map[CandidateID]selectiontrace.CandidateEstimate,
	cause string,
	excluded int,
) (*SelectionResult, error) {
	switch strings.ToLower(s.config.OnNoCandidates) {
	case "fail", "first":
		return s.applyNoCandidatePolicy(selCtx, cause, excluded)
	default:
		return s.noCandidateResult(cheapestEstimated(eligible, estimated), "all_candidates_excluded_by_"+cause+":cheapest"), nil
	}
}

// cheapestEstimated is the candidate with the lowest estimated cost; one
// without an estimated cost ranks last, and ties keep candidate order.
func cheapestEstimated(candidates []config.ModelRef, estimated map[CandidateID]selectiontrace.CandidateEstimate) config.ModelRef {
	best := candidates[0]
	bestCost := math.Inf(1)
	for _, candidate := range candidates {
		if cost := estimated[CandidateIdentity(candidate)].EstimatedCost; cost != nil && *cost < bestCost {
			best, bestCost = candidate, *cost
		}
	}
	return best
}

// selectedCandidate is the candidate a selection chose, nil without one.
func selectedCandidate(result *SelectionResult) *config.ModelRef {
	if result == nil || result.SelectedCandidate == nil {
		return nil
	}
	choice := traceCandidate(*result.SelectedCandidate)
	return &choice
}
