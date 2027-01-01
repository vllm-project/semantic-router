package selection

import (
	"math"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/lookuptable"
)

func (s *SessionAwareSelector) adjustScores(
	selCtx *SelectionContext,
	base *SelectionResult,
	session *AgenticSessionContext,
	current string,
	idleExpired bool,
) (CandidateScores, map[string]SessionCandidateTrace) {
	continuation := s.continuationEvidence(selCtx, session)
	baseScores := base.ScoresFor(selCtx.CandidateModels)
	currentRef := CurrentSessionCandidate(selCtx, base, current)
	if currentRef == nil {
		return nil, nil
	}
	currentBaseScore, _ := baseScores.Get(*currentRef)
	currentAdjustedScore, currentTrace := s.scoreCurrentCandidate(
		currentBaseScore,
		session,
		current,
		idleExpired,
		continuation.Mass,
		SessionCandidateTrace{
			Current:    true,
			BaseScore:  currentBaseScore,
			FinalScore: currentBaseScore,
		},
	)

	adjusted := make(CandidateScores, 0, len(selCtx.CandidateModels))
	traces := make(map[string]SessionCandidateTrace, len(selCtx.CandidateModels))
	for i, candidate := range selCtx.CandidateModels {
		score, available := baseScores.Get(candidate)
		if !available {
			continue
		}
		isCurrent := CandidateIdentity(candidate) == CandidateIdentity(*currentRef)
		trace := SessionCandidateTrace{Current: isCurrent, BaseScore: score, FinalScore: score}
		if isCurrent {
			score, trace = currentAdjustedScore, currentTrace
		} else {
			score, trace = s.scoreSwitchCandidate(selCtx, session, current, candidate.Model, score, currentBaseScore, currentAdjustedScore, idleExpired, continuation.Mass, trace)
			score, trace = s.priceCacheSwitch(session, current, candidate.Model, continuation, score, currentTrace, trace)
		}
		adjusted = append(adjusted, CandidateScore{Candidate: candidate, Score: score})
		traces[candidateScoreKey(selCtx.CandidateModels, i)] = trace
	}
	return adjusted, traces
}

func (s *SessionAwareSelector) scoreCurrentCandidate(
	score float64,
	session *AgenticSessionContext,
	current string,
	idleExpired bool,
	continuationMass float64,
	trace SessionCandidateTrace,
) (float64, SessionCandidateTrace) {
	prefixBenefit := 0.0
	if !idleExpired {
		score += s.config.StayBias
		prefixBenefit = s.prefixCacheBenefit(session, current, continuationMass)
		score += prefixBenefit
	}
	if session.ActiveToolLoop {
		score += s.config.ToolLoopStayBias
	}
	trace.PrefixCacheBenefit = prefixBenefit
	trace.FinalScore = score
	return score, trace
}

func (s *SessionAwareSelector) scoreSwitchCandidate(
	selCtx *SelectionContext,
	session *AgenticSessionContext,
	current string,
	model string,
	score float64,
	currentBaseScore float64,
	currentAdjustedScore float64,
	idleExpired bool,
	continuationMass float64,
	trace SessionCandidateTrace,
) (float64, SessionCandidateTrace) {
	qualityGap := s.lookupQualityGap(selCtx, current, model)
	handoffPenalty := s.lookupHandoffPenalty(selCtx, current, model)
	prefixPenalty := s.prefixCachePenalty(session, current, model, idleExpired, continuationMass)
	frontierMultiplier := s.cacheCostMultiplier(current, model)
	toolPenalty := 0.0
	if session.ActiveToolLoop {
		toolPenalty = s.config.ToolLoopStayBias
	}
	switchHistoryPenalty := s.switchHistoryPenalty(session)
	switchMargin := s.config.SwitchMargin
	if idleExpired {
		handoffPenalty = 0
		prefixPenalty = 0
		switchHistoryPenalty = 0
		switchMargin = 0
	}
	selectorDelta := score - currentBaseScore
	score += s.config.QualityGapMultiplier*qualityGap -
		s.config.HandoffPenaltyWeight*handoffPenalty -
		prefixPenalty -
		toolPenalty -
		switchHistoryPenalty -
		switchMargin
	if selectorDelta <= 0 && qualityGap <= 0 && !idleExpired {
		score -= s.config.StayBias
	}

	trace.SelectorDelta = selectorDelta
	trace.QualityGap = qualityGap
	trace.HandoffPenalty = handoffPenalty
	trace.PrefixCachePenalty = prefixPenalty
	trace.ToolLoopPenalty = toolPenalty
	trace.SwitchHistoryPenalty = switchHistoryPenalty
	trace.FrontierCostMultiplier = frontierMultiplier
	trace.NetSwitchAdvantage = score - currentAdjustedScore
	trace.FinalScore = score
	return score, trace
}

func (s *SessionAwareSelector) prefixCacheBenefit(
	session *AgenticSessionContext,
	current string,
	continuationMass float64,
) float64 {
	return s.config.PrefixCacheWeight * continuationMass * sessionCacheWarmth(session, false) * s.cacheCostMultiplier(current, current)
}

func (s *SessionAwareSelector) prefixCachePenalty(
	session *AgenticSessionContext,
	current string,
	candidate string,
	idleExpired bool,
	continuationMass float64,
) float64 {
	if session == nil || current == "" || candidate == "" || current == candidate {
		return 0
	}
	return s.config.PrefixCacheWeight *
		continuationMass *
		sessionCacheWarmth(session, idleExpired) *
		s.cacheCostMultiplier(current, candidate)
}

func (s *SessionAwareSelector) switchHistoryPenalty(session *AgenticSessionContext) float64 {
	if session == nil || session.MemorySwitchCount <= 0 || s.config.SwitchHistoryWeight <= 0 {
		return 0
	}
	return s.config.SwitchHistoryWeight * clampF(float64(session.MemorySwitchCount)/8.0, 0, 1)
}

func (s *SessionAwareSelector) cacheCostMultiplier(current, candidate string) float64 {
	maxPressure := math.Max(s.modelCostPressure(current), s.modelCostPressure(candidate))
	return 1.0 + (s.config.MaxCacheCostMultiplier-1.0)*maxPressure
}

func (s *SessionAwareSelector) modelCostPressure(model string) float64 {
	if model == "" || len(s.modelParams) == 0 {
		return 0.5
	}
	maxCost := 0.0
	modelCost := 0.0
	for name, params := range s.modelParams {
		cost := cacheCheckoutCost(params)
		if cost > maxCost {
			maxCost = cost
		}
		if name == model {
			modelCost = cost
		}
	}
	if maxCost > 0 && modelCost > 0 {
		return clamp01(modelCost / maxCost)
	}
	// Unknown price is not inferred from model quality. Cost pressure remains
	// neutral until an explicit price is available.
	return 0.5
}

func cacheCheckoutCost(params config.ModelParams) float64 {
	prompt := params.Pricing.PromptPer1M
	if prompt <= 0 {
		return 0
	}
	checkout := prompt
	if params.Pricing.CacheWritePer1M != nil {
		checkout = math.Max(*params.Pricing.CacheWritePer1M, 0)
	}
	cached := prompt
	if params.Pricing.CachedInputPer1M != nil {
		cached = math.Max(*params.Pricing.CachedInputPer1M, 0)
	}
	delta := checkout - cached
	if delta > 0 {
		return delta
	}
	if params.Pricing.CacheWritePer1M != nil {
		return 0
	}
	return prompt
}

func (s *SessionAwareSelector) lookupQualityGap(selCtx *SelectionContext, current, candidate string) float64 {
	if s.lookupTable == nil || selCtx == nil {
		return 0
	}
	for _, family := range []string{selCtx.CategoryName, selCtx.DecisionName} {
		if family == "" {
			continue
		}
		if gap, ok := s.lookupTable.QualityGap(selCtx.ScopedRoutingName(family), current, candidate); ok {
			return gap
		}
	}
	return 0
}

type continuationEvidence struct {
	Mass                          float64
	RemainingTurnPrior            float64
	RemainingTurnPriorOK          bool
	RemainingTurnsEstimate        float64
	RemainingTurnPriorSource      string
	RemainingTurnPriorSampleCount int
	RemainingTurnPriorRejected    string
}

func (s *SessionAwareSelector) continuationEvidence(selCtx *SelectionContext, session *AgenticSessionContext) continuationEvidence {
	base := sessionContinuationMass(session)
	prior := s.lookupRemainingTurnPrior(selCtx)
	evidence := continuationEvidence{
		Mass:                          base,
		RemainingTurnPrior:            prior.Value,
		RemainingTurnPriorSource:      prior.Source,
		RemainingTurnPriorSampleCount: prior.SampleCount,
		RemainingTurnPriorRejected:    prior.RejectedReason,
	}
	turnIndex := 0
	if session != nil {
		turnIndex = session.TurnIndex
	}
	remaining := float64(forecast.DefaultRemainingTurns)
	if selCtx != nil && selCtx.Forecast != nil {
		if value, ok := selCtx.Forecast.Value(forecast.QuantityRemainingTurns); ok {
			remaining = value
		}
	} else {
		var total *float64
		if prior.OK {
			value := prior.Value
			total = &value
		}
		remaining, _ = forecast.RemainingTurns(total, prior.OK, prior.AtTurn, prior.AtTurnOK, turnIndex, forecast.DefaultRemainingTurns)
	}
	evidence.RemainingTurnsEstimate = remaining
	if !prior.OK || s.config.RemainingTurnPriorWeight <= 0 {
		return evidence
	}
	horizon := math.Max(float64(s.config.RemainingTurnPriorHorizon), 1)
	priorMass := clampF(remaining/horizon, 0, 1)
	priorLiftWeight := clamp01(s.config.RemainingTurnPriorWeight)
	evidence.Mass = clamp01(base + math.Max(0, priorMass-base)*priorLiftWeight)
	evidence.RemainingTurnPriorOK = true
	return evidence
}

type remainingTurnPriorEvidence struct {
	Value          float64
	AtTurn         *float64
	AtTurnOK       bool
	Source         string
	SampleCount    int
	OK             bool
	RejectedReason string
}

func (s *SessionAwareSelector) lookupRemainingTurnPrior(selCtx *SelectionContext) remainingTurnPriorEvidence {
	if s.lookupTable == nil || selCtx == nil {
		return remainingTurnPriorEvidence{}
	}
	turnIndex := 0
	if selCtx.AgenticSession != nil {
		turnIndex = selCtx.AgenticSession.TurnIndex
	}
	var rejected remainingTurnPriorEvidence
	for _, family := range []string{selCtx.CategoryName, selCtx.DecisionName} {
		if family == "" {
			continue
		}
		scoped := selCtx.ScopedRoutingName(family)
		entry, ok := s.lookupTable.Get(lookuptable.RemainingTurnPriorKey(scoped))
		if !ok {
			continue
		}
		value := entry.Value
		if value < 0 {
			value = 0
		}
		evidence := remainingTurnPriorEvidence{
			Value:       value,
			Source:      entry.Source,
			SampleCount: entry.SampleCount,
			OK:          true,
		}
		if entry.Source == lookuptable.SourceReplayDerived &&
			entry.SampleCount < s.config.MinRemainingTurnPriorSamples {
			evidence.OK = false
			evidence.RejectedReason = "low_sample_count"
			if rejected.RejectedReason == "" {
				rejected = evidence
			}
			continue
		}
		if atTurn, found := s.lookupTable.Get(lookuptable.RemainingTurnPriorAtTurnKey(scoped, turnIndex)); found &&
			(atTurn.Source != lookuptable.SourceReplayDerived || atTurn.SampleCount >= s.config.MinRemainingTurnPriorSamples) {
			remain := atTurn.Value
			if remain < 0 {
				remain = 0
			}
			evidence.AtTurn = &remain
			evidence.AtTurnOK = true
		}
		return evidence
	}
	return rejected
}

func (s *SessionAwareSelector) lookupHandoffPenalty(selCtx *SelectionContext, current, candidate string) float64 {
	if s.lookupTable != nil && selCtx != nil {
		entry, ok := s.lookupTable.Get(
			lookuptable.ScopedHandoffPenaltyKey(selCtx.RoutingScope(), current, candidate),
		)
		if ok {
			return entry.Value
		}
	}
	return s.config.DefaultHandoffPenalty
}

func sessionContinuationMass(session *AgenticSessionContext) float64 {
	if session == nil {
		return 0
	}
	contextTokens := math.Max(float64(session.ContextTokens), 1)
	reuseRatio := clampF(float64(session.HistoryTokens)/contextTokens, 0, 1)
	historyMass := clampF(float64(session.HistoryTokens)/8192.0, 0, 1)
	turnDepth := clampF(float64(effectiveSessionTurns(session))/8.0, 0, 1)
	if session.PreviousResponseID != "" && reuseRatio < 0.15 {
		reuseRatio = 0.15
	}
	return clampF(0.45*reuseRatio+0.35*historyMass+0.20*turnDepth, 0, 1)
}

func sessionCacheWarmth(session *AgenticSessionContext, idleExpired bool) float64 {
	warmth := 0.5
	if session != nil && session.CacheWarmthOK {
		warmth = clamp01(session.CacheWarmth)
	}
	if idleExpired {
		warmth *= 0.2
	}
	return warmth
}
