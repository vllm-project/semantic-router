package turnselection

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
)

// PolicyFromConfig translates the canonical context plugin's turn-selection
// config and shared context budget into a pure turnselection.Policy.
func PolicyFromConfig(
	cfg *config.ContextTurnSelectionConfig,
	budget *config.ContextBudgetConfig,
) Policy {
	policy := DefaultPolicy()
	if cfg != nil {
		policy.Strategy = Strategy(cfg.EffectiveStrategy())
		policy.Budget.MaxHistoryTokens = cfg.MaxHistoryTokens
		policy.Budget.MaxPriorTurns = cfg.MaxPriorTurns
		policy.Budget.MinRecentTurns = cfg.EffectiveMinRecentTurns()
		policy.Budget.ConflictPolicy = BudgetConflictPolicy(cfg.EffectiveConflictPolicy())
		policy.Scoring.Continuity = ContinuityMode(cfg.EffectiveContinuity())
		policy.FailureMode = contextcompression.FailureMode(cfg.EffectiveFailureMode())
		applyScoringConfig(&policy.Scoring, cfg.Scoring)
	}
	if budget != nil {
		if budget.MaxTokens != nil && !budget.MaxTokens.Auto && budget.MaxTokens.Value > 0 {
			policy.Budget.MaxInputTokens = budget.MaxTokens.Value
		}
		if budget.ReserveOutputTokens != nil && !budget.ReserveOutputTokens.Auto && budget.ReserveOutputTokens.Value > 0 {
			policy.Budget.OutputReserveTokens = budget.ReserveOutputTokens.Value
		}
	}
	return policy
}

func applyScoringConfig(
	target *ScoringPolicy,
	scoring *config.ContextTurnSelectionScoringConfig,
) {
	if scoring == nil {
		return
	}
	if scoring.RelevanceWeight != nil {
		target.RelevanceWeight = *scoring.RelevanceWeight
	}
	if scoring.RecencyWeight != nil {
		target.RecencyWeight = *scoring.RecencyWeight
	}
	if scoring.ContinuityWeight != nil {
		target.ContinuityWeight = *scoring.ContinuityWeight
	}
	target.ScorerFallback = ScorerFallbackMode(scoring.EffectiveScorerFallback())
	if scoring.MaxHistoryTurns != 0 {
		target.MaxHistoryTurns = scoring.MaxHistoryTurns
	}
	if scoring.MaxCandidateTurns != 0 {
		target.MaxCandidateTurns = scoring.MaxCandidateTurns
	}
	if scoring.MaxTurnTextBytes != 0 {
		target.MaxTurnTextBytes = scoring.MaxTurnTextBytes
	}
	if scoring.MaxQueryBytes != 0 {
		target.MaxQueryBytes = scoring.MaxQueryBytes
	}
	if scoring.MaxScoredTurns != 0 {
		target.MaxScoredTurns = scoring.MaxScoredTurns
	}
	if scoring.MaxScoringBytes != 0 {
		target.MaxScoringBytes = scoring.MaxScoringBytes
	}
	if scoring.MaxContinuityAnchors != 0 {
		target.MaxContinuityAnchors = scoring.MaxContinuityAnchors
	}
	if scoring.ScoringTimeoutMs != 0 {
		target.ScoringTimeout = time.Duration(scoring.ScoringTimeoutMs) * time.Millisecond
	}
	if scoring.TimeoutMs != 0 {
		target.Timeout = time.Duration(scoring.TimeoutMs) * time.Millisecond
	}
}
