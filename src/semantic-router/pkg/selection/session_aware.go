package selection

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/lookuptable"
)

// SessionAwareConfig configures agentic session-aware model selection.
type SessionAwareConfig struct {
	IdleTimeoutSeconds           int
	MinTurnsBeforeSwitch         int
	SwitchMargin                 float64
	StayBias                     float64
	ToolLoopHardLock             bool
	ContextPortabilityHardLock   bool
	DecisionDriftReset           bool
	ToolLoopStayBias             float64
	PrefixCacheWeight            float64
	HandoffPenaltyWeight         float64
	DefaultHandoffPenalty        float64
	QualityGapMultiplier         float64
	MaxCacheCostMultiplier       float64
	SwitchHistoryWeight          float64
	RemainingTurnPriorWeight     float64
	RemainingTurnPriorHorizon    int
	MinRemainingTurnPriorSamples int

	// CacheEconomics prices a switch from the session's cache receipts in
	// place of the heuristic prefix-cache terms. Off unless protection sets it.
	CacheEconomics config.CacheEconomicsConfig
}

// DefaultSessionAwareConfig returns the production-oriented default policy.
func DefaultSessionAwareConfig() *SessionAwareConfig {
	return &SessionAwareConfig{
		IdleTimeoutSeconds:           300,
		MinTurnsBeforeSwitch:         1,
		SwitchMargin:                 0.05,
		StayBias:                     0.10,
		ToolLoopHardLock:             true,
		ContextPortabilityHardLock:   true,
		DecisionDriftReset:           true,
		ToolLoopStayBias:             0.35,
		PrefixCacheWeight:            0.20,
		HandoffPenaltyWeight:         1.0,
		DefaultHandoffPenalty:        0.05,
		QualityGapMultiplier:         1.0,
		MaxCacheCostMultiplier:       2.5,
		SwitchHistoryWeight:          0.04,
		RemainingTurnPriorWeight:     1.0,
		RemainingTurnPriorHorizon:    8,
		MinRemainingTurnPriorSamples: 3,
	}
}

// SessionAwareSelector wraps a base selector with explicit session policy.
type SessionAwareSelector struct {
	config       *SessionAwareConfig
	baseSelector Selector
	modelParams  map[string]config.ModelParams
	lookupTable  lookuptable.LookupTable
}

func NewSessionAwareSelector(cfg *SessionAwareConfig) *SessionAwareSelector {
	if cfg == nil {
		cfg = DefaultSessionAwareConfig()
	} else {
		cfg = normalizeSessionAwareConfig(*cfg)
	}
	return &SessionAwareSelector{
		config:      cfg,
		modelParams: make(map[string]config.ModelParams),
	}
}

func normalizeSessionAwareConfig(cfg SessionAwareConfig) *SessionAwareConfig {
	defaults := DefaultSessionAwareConfig()
	cfg.IdleTimeoutSeconds = defaultNonNegativeInt(cfg.IdleTimeoutSeconds, defaults.IdleTimeoutSeconds)
	cfg.MinTurnsBeforeSwitch = defaultNonNegativeInt(cfg.MinTurnsBeforeSwitch, defaults.MinTurnsBeforeSwitch)
	cfg.SwitchMargin = defaultNonNegativeFloat(cfg.SwitchMargin, defaults.SwitchMargin)
	cfg.StayBias = defaultNonNegativeFloat(cfg.StayBias, defaults.StayBias)
	cfg.ToolLoopStayBias = defaultNonNegativeFloat(cfg.ToolLoopStayBias, defaults.ToolLoopStayBias)
	cfg.PrefixCacheWeight = defaultNonNegativeFloat(cfg.PrefixCacheWeight, defaults.PrefixCacheWeight)
	cfg.HandoffPenaltyWeight = defaultNonNegativeFloat(cfg.HandoffPenaltyWeight, defaults.HandoffPenaltyWeight)
	cfg.DefaultHandoffPenalty = defaultNonNegativeFloat(cfg.DefaultHandoffPenalty, defaults.DefaultHandoffPenalty)
	cfg.QualityGapMultiplier = defaultPositiveFloat(cfg.QualityGapMultiplier, defaults.QualityGapMultiplier)
	cfg.MaxCacheCostMultiplier = defaultAtLeastFloat(cfg.MaxCacheCostMultiplier, defaults.MaxCacheCostMultiplier, 1)
	cfg.SwitchHistoryWeight = defaultNonNegativeFloat(cfg.SwitchHistoryWeight, defaults.SwitchHistoryWeight)
	cfg.RemainingTurnPriorWeight = defaultNonNegativeFloat(cfg.RemainingTurnPriorWeight, defaults.RemainingTurnPriorWeight)
	cfg.RemainingTurnPriorHorizon = defaultPositiveInt(cfg.RemainingTurnPriorHorizon, defaults.RemainingTurnPriorHorizon)
	cfg.MinRemainingTurnPriorSamples = defaultNonNegativeInt(cfg.MinRemainingTurnPriorSamples, defaults.MinRemainingTurnPriorSamples)
	return &cfg
}

func defaultNonNegativeInt(value, defaultValue int) int {
	if value < 0 {
		return defaultValue
	}
	return value
}

func defaultPositiveInt(value, defaultValue int) int {
	if value <= 0 {
		return defaultValue
	}
	return value
}

func defaultNonNegativeFloat(value, defaultValue float64) float64 {
	if value < 0 {
		return defaultValue
	}
	return value
}

func defaultPositiveFloat(value, defaultValue float64) float64 {
	if value <= 0 {
		return defaultValue
	}
	return value
}

func defaultAtLeastFloat(value, defaultValue, minimum float64) float64 {
	if value < minimum {
		return defaultValue
	}
	return value
}

func (s *SessionAwareSelector) SetBaseSelector(selector Selector) {
	s.baseSelector = selector
}

func (s *SessionAwareSelector) SetLookupTable(lt lookuptable.LookupTable) {
	s.lookupTable = lt
}

func (s *SessionAwareSelector) InitializeFromConfig(modelConfig map[string]config.ModelParams) {
	s.modelParams = make(map[string]config.ModelParams, len(modelConfig))
	for k, v := range modelConfig {
		s.modelParams[k] = v
	}
}

func (s *SessionAwareSelector) Select(ctx context.Context, selCtx *SelectionContext) (*SelectionResult, error) {
	if err := ValidateSelectionContext(selCtx); err != nil {
		return nil, err
	}

	base, err := s.selectBase(ctx, selCtx)
	if err != nil {
		return nil, err
	}
	session := selCtx.AgenticSession
	if session == nil {
		trace := s.newPolicyTrace(selCtx, base, nil, "", false, false)
		trace.MissingSignals = append(trace.MissingSignals, "session_context")
		return s.wrapBaseSelection(base, "missing_session_context", trace), nil
	}

	current := strings.TrimSpace(session.PreviousModel)
	driftDetected := s.decisionDriftDetected(selCtx, session)
	trace := s.newPolicyTrace(selCtx, base, session, current, false, driftDetected)
	owner := CurrentSessionCandidate(selCtx, base, current)
	// Opaque provider state is physically bound to the model that created it.
	// A tool loop is not: its client sends the whole conversation with every
	// request. So the loop keeps its candidate while the decision admits it and
	// its model while the decision admits that at another reasoning setting,
	// and goes on with the base selection when the model is gone, instead of
	// rejecting every candidate and deadlocking. The trace says why it was let
	// go (loop_release).
	if current != "" && owner == nil && session.HasNonPortableContext && s.config.ContextPortabilityHardLock {
		return nil, fmt.Errorf("%w: excluded exact session owner %q", ErrNoEligibleCandidates, current)
	}
	if current != "" && owner == nil && session.ActiveToolLoop && s.config.ToolLoopHardLock {
		ref := sameModelCandidate(selCtx, base, current)
		// A session that recorded only its model has no other candidate to lose.
		if ref == nil || session.PreviousCandidate != nil {
			trace.LoopRelease = loopRelease(session, driftDetected)
		}
		if ref != nil {
			return s.forceCurrent(selCtx, base, ref, "hard_lock=tool_loop", trace), nil
		}
	}
	if signal, reason := currentModelIssue(selCtx.CandidateModels, current); signal != "" {
		trace.MissingSignals = append(trace.MissingSignals, signal)
		return s.wrapBaseSelection(base, reason, trace), nil
	}

	if owner == nil {
		trace.MissingSignals = append(trace.MissingSignals, "previous_candidate_not_in_candidates")
		return s.wrapBaseSelection(base, "previous_candidate_not_in_candidates", trace), nil
	}

	timeout := secondsDuration(s.config.IdleTimeoutSeconds)
	idleExpired := session.idleExpired(timeout)
	trace.IdleExpired = idleExpired
	trace.ExplicitRelease = session.ReleaseHonored
	continuityReset := idleExpired || driftDetected || session.ReleaseHonored
	if reason := s.sessionHardLockReason(session, continuityReset); reason != "" {
		return s.forceCurrent(selCtx, base, owner, reason, trace), nil
	}

	adjusted, candidateTraces := s.adjustScores(selCtx, base, session, current, continuityReset)
	best := adjusted.Best(HigherIsBetter, false)
	if best < 0 {
		trace.MissingSignals = append(trace.MissingSignals, "adjusted_scores")
		return s.wrapBaseSelection(base, "missing_adjusted_scores", trace), nil
	}
	scoreBest, proposal := adjusted[best].Candidate.Model, adjusted[best].Candidate.Model
	if proposal == current {
		proposal = base.SelectedModel
	}
	paying := withoutUnpaidSwitches(adjusted, candidateTraces)
	best = paying.Best(HigherIsBetter, false)

	bestRef, bestScore := &paying[best].Candidate, paying[best].Score
	confidence := candidateScoreConfidence(best, paying)
	reason := fmt.Sprintf(
		"session_aware: base=%s current=%s selected=%s idle_expired=%t active_tool_loop=%t",
		base.Method, current, bestRef.Model, idleExpired, session.ActiveToolLoop,
	)
	trace.SelectedModel = bestRef.Model
	trace.FinalScores = adjusted.Diagnostics()
	trace.CandidateTraces = candidateTraces
	trace.DecisionReason = "switch_allowed"
	if bestRef.Model == current {
		trace.DecisionReason = "stay_has_best_adjusted_score"
	}
	recordCacheEconomics(trace, candidateTraces, proposal, scoreBest, bestRef.Model)
	if base != nil {
		trace.RuntimeManifest = base.RuntimeManifest
		trace.RuntimeDispatchPlan = base.RuntimeDispatchPlan
	}
	logging.Infof("[SessionAwareSelector] %s score=%.4f confidence=%.2f", reason, bestScore, confidence)
	return &SelectionResult{
		SelectedModel:             bestRef.Model,
		SelectedCandidate:         bestRef,
		LoRAName:                  bestRef.LoRAName,
		Score:                     bestScore,
		Confidence:                confidence,
		Method:                    MethodSessionAware,
		Tier:                      TierSupported,
		Reasoning:                 reason,
		AllScores:                 adjusted.Diagnostics(),
		CandidateScores:           adjusted,
		RuntimeExecutionEstimates: base.RuntimeExecutionEstimates,
		RuntimeManifest:           base.RuntimeManifest,
		RuntimeDispatchPlan:       base.RuntimeDispatchPlan,
		SessionPolicy:             trace,
	}, nil
}

func currentModelIssue(candidates []config.ModelRef, current string) (signal string, reason string) {
	if current == "" {
		return "previous_model", "missing_previous_model"
	}
	if !candidateSetContains(candidates, current) {
		return "previous_model_not_in_candidates", "previous_model_not_in_candidates"
	}
	return "", ""
}

func (s *SessionAwareSelector) sessionHardLockReason(session *AgenticSessionContext, continuityReset bool) string {
	if session.ActiveToolLoop && s.config.ToolLoopHardLock {
		return "hard_lock=tool_loop"
	}
	if session.HasNonPortableContext && s.config.ContextPortabilityHardLock {
		return contextPortabilityHardLockReason(session)
	}
	if effectiveSessionTurns(session) < s.config.MinTurnsBeforeSwitch && !continuityReset {
		return "hard_lock=min_turns"
	}
	return ""
}

func contextPortabilityHardLockReason(session *AgenticSessionContext) string {
	reason := "hard_lock=context_portability"
	if session.NonPortableContextReason != "" {
		reason += ":" + session.NonPortableContextReason
	}
	return reason
}

func effectiveSessionTurns(session *AgenticSessionContext) int {
	if session == nil {
		return 0
	}
	if session.MemoryTurnCount > session.TurnIndex {
		return session.MemoryTurnCount
	}
	return session.TurnIndex
}

func (s *SessionAwareSelector) decisionDriftDetected(selCtx *SelectionContext, session *AgenticSessionContext) bool {
	if !s.config.DecisionDriftReset || selCtx == nil || session == nil {
		return false
	}
	if selCtx.DecisionName == "" || session.LastDecisionName == "" {
		return false
	}
	return selCtx.SessionDecisionKey() != session.LastDecisionName
}

func (s *SessionAwareSelector) selectBase(ctx context.Context, selCtx *SelectionContext) (*SelectionResult, error) {
	if s.baseSelector != nil && s.baseSelector.Method() != MethodSessionAware {
		result, err := s.baseSelector.Select(ctx, selCtx)
		if errors.Is(err, ErrNoEligibleCandidates) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return nil, err
		}
		if err == nil && result != nil {
			copy := *result
			// Session bonuses are higher-is-better utilities. Convert a latency
			// cost into that orientation before applying them, never after ranking.
			if copy.ScoreDirection == LowerIsBetter {
				scores := result.ScoresFor(selCtx.CandidateModels)
				for i := range scores {
					scores[i].Score = -scores[i].Score
				}
				copy = *copy.WithScores(scores)
				copy.Score = -copy.Score
				copy.ScoreDirection = HigherIsBetter
			} else {
				ensureScoresForCandidates(&copy, selCtx.CandidateModels)
			}
			return &copy, nil
		}
		logging.Warnf("[SessionAwareSelector] base selector %s failed: %v", s.baseSelector.Method(), err)
	}
	result := staticBaseResult(selCtx)
	return result, nil
}

func (s *SessionAwareSelector) wrapBaseSelection(base *SelectionResult, reason string, trace *SessionPolicyTrace) *SelectionResult {
	wrapped := *base
	wrapped.Method = MethodSessionAware
	wrapped.Tier = TierSupported
	wrapped.Reasoning = fmt.Sprintf("session_aware: %s; base=%s selected=%s", reason, base.Method, base.SelectedModel)
	if trace != nil {
		trace.SelectedModel = base.SelectedModel
		trace.DecisionReason = reason
		trace.FinalScores = cloneScores(base.AllScores)
		wrapped.SessionPolicy = trace
	}
	return &wrapped
}

// forceCurrent selects ref, a candidate that runs the session's current model.
func (s *SessionAwareSelector) forceCurrent(selCtx *SelectionContext, base *SelectionResult, ref *config.ModelRef, reason string, trace *SessionPolicyTrace) *SelectionResult {
	scores := base.ScoresFor(selCtx.CandidateModels)
	current := strings.TrimSpace(selCtx.AgenticSession.PreviousModel)
	currentScore, _ := scores.Get(*ref)
	allScores := scores.Diagnostics()
	loRA := ref.LoRAName
	if trace != nil {
		trace.HardLocked = true
		trace.HardLockReason = reason
		trace.DecisionReason = reason
		trace.SelectedModel = current
		trace.FinalScores = cloneScores(allScores)
		if base != nil {
			trace.RuntimeManifest = base.RuntimeManifest
			trace.RuntimeDispatchPlan = base.RuntimeDispatchPlan
		}
		trace.CandidateTraces = map[string]SessionCandidateTrace{
			current: {
				Current:    true,
				BaseScore:  currentScore,
				FinalScore: currentScore,
			},
		}
	}
	return &SelectionResult{
		SelectedModel:             current,
		SelectedCandidate:         ref,
		CandidateScores:           scores,
		LoRAName:                  loRA,
		Score:                     currentScore,
		Confidence:                1.0,
		Method:                    MethodSessionAware,
		Tier:                      TierSupported,
		Reasoning:                 fmt.Sprintf("session_aware: %s current=%s base=%s", reason, current, base.Method),
		AllScores:                 allScores,
		RuntimeExecutionEstimates: base.RuntimeExecutionEstimates,
		RuntimeManifest:           base.RuntimeManifest,
		RuntimeDispatchPlan:       base.RuntimeDispatchPlan,
		SessionPolicy:             trace,
	}
}

// Why a tool loop is let go of the candidate its session holds.
const (
	// LoopReleaseDecisionDrift: another decision than the loop's routes the
	// request.
	LoopReleaseDecisionDrift = "decision_drift"
	// LoopReleaseNotListed: the loop's decision no longer lists the candidate,
	// as after a change of its recipe.
	LoopReleaseNotListed = "candidate_not_listed"
	// LoopReleaseNotAdmitted: the decision lists the candidate, but it cannot
	// serve this request.
	LoopReleaseNotAdmitted = "candidate_not_admitted"
)

func loopRelease(session *AgenticSessionContext, drifted bool) string {
	switch {
	case drifted:
		return LoopReleaseDecisionDrift
	case !session.PreviousListed:
		return LoopReleaseNotListed
	}
	return LoopReleaseNotAdmitted
}

// sameModelCandidate is the candidate that runs the session's current model
// when its own candidate is not among them: the same model and adapter at
// another reasoning setting, the best by the base selection's scores. It is
// nil when no candidate runs the model.
func sameModelCandidate(selCtx *SelectionContext, base *SelectionResult, current string) *config.ModelRef {
	held := config.ModelRef{Model: current}
	if previous := selCtx.AgenticSession.PreviousCandidate; previous != nil && previous.Model == current {
		held.LoRAName = previous.LoRAName
	}
	var same []config.ModelRef
	for _, ref := range selCtx.CandidateModels {
		if ref.Model == held.Model && ref.LoRAName == held.LoRAName {
			same = append(same, ref)
		}
	}
	if len(same) == 0 {
		return nil
	}
	scores := base.ScoresFor(same)
	if best := scores.Best(HigherIsBetter, false); best >= 0 {
		return &scores[best].Candidate
	}
	return &same[0]
}

func (s *SessionAwareSelector) newPolicyTrace(
	selCtx *SelectionContext,
	base *SelectionResult,
	session *AgenticSessionContext,
	current string,
	idleExpired bool,
	decisionDrift bool,
) *SessionPolicyTrace {
	trace := &SessionPolicyTrace{
		Algorithm:     "agentic_continuity_routing",
		CurrentModel:  current,
		SwitchMargin:  s.config.SwitchMargin,
		StayBias:      s.config.StayBias,
		IdleExpired:   idleExpired,
		DecisionDrift: decisionDrift,
	}
	if selCtx != nil {
		trace.CandidateModels = getModelNames(selCtx.CandidateModels)
	}
	if base != nil {
		trace.BaseMethod = string(base.Method)
		trace.BaseSelectedModel = base.SelectedModel
		trace.BaseScores = cloneScores(base.AllScores)
	}
	if session == nil {
		return trace
	}
	trace.SessionID = session.ID
	trace.UserID = session.UserID
	trace.Phase = session.Phase
	trace.TurnIndex = session.TurnIndex
	trace.MemoryTurnCount = session.MemoryTurnCount
	trace.SwitchCount = session.MemorySwitchCount
	trace.LastDecisionName = session.LastDecisionName
	trace.MemoryPromptTokens = session.MemoryPromptTokens
	trace.MemoryCachedTokens = session.MemoryCachedTokens
	trace.MemoryEstimatedCachedTokens = session.MemoryEstimatedCachedTokens
	trace.MemoryEstimatedCacheSavings = session.MemoryEstimatedCacheSavings
	trace.LastCacheAccountingSource = session.MemoryCacheAccountingSource
	trace.ActiveToolLoop = session.ActiveToolLoop
	trace.HasNonPortableContext = session.HasNonPortableContext
	trace.NonPortableContextReason = session.NonPortableContextReason
	trace.IdleKnown = session.IdleKnown
	trace.IdleForSeconds = session.IdleFor.Seconds()
	continuation := s.continuationEvidence(selCtx, session)
	trace.ContinuationMass = continuation.Mass
	trace.RemainingTurnPrior = continuation.RemainingTurnPrior
	trace.RemainingTurnPriorOK = continuation.RemainingTurnPriorOK
	trace.RemainingTurnsEstimate = continuation.RemainingTurnsEstimate
	trace.RemainingTurnPriorSource = continuation.RemainingTurnPriorSource
	trace.RemainingTurnPriorSampleCount = continuation.RemainingTurnPriorSampleCount
	trace.RemainingTurnPriorRejected = continuation.RemainingTurnPriorRejected
	trace.CacheWarmth = sessionCacheWarmth(session, idleExpired)
	trace.CacheWarmthOK = session.CacheWarmthOK
	if session.MemoryPresent && trace.MemoryTurnCount == 0 {
		trace.MemoryTurnCount = session.TurnIndex + 1
	}
	if selCtx != nil && trace.SessionID == "" {
		trace.SessionID = selCtx.SessionID
	}
	return trace
}
