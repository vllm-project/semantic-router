package turnselection

import (
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
)

func TestPolicyFromConfigDefaultsAndOverrides(t *testing.T) {
	defaults := PolicyFromConfig(&config.ContextTurnSelectionConfig{Enabled: true}, nil)
	if err := defaults.Validate(); err != nil {
		t.Fatalf("default config produced invalid policy: %v", err)
	}
	if defaults.Strategy != StrategyRelevance ||
		defaults.Budget.MinRecentTurns != 1 ||
		defaults.Budget.ConflictPolicy != ConflictStrict ||
		defaults.Scoring.Continuity != ContinuityEnabled ||
		defaults.FailureMode != contextcompression.FailureOpen {
		t.Fatalf("unexpected default policy: %+v", defaults)
	}

	minRecentZero := 0
	relWeight := 0.8
	recWeight := 0.2
	cfg := &config.ContextTurnSelectionConfig{
		Enabled:          true,
		Strategy:         config.TurnSelectionStrategyRelevance,
		MaxHistoryTokens: 1500,
		MaxPriorTurns:    4,
		MinRecentTurns:   &minRecentZero,
		ConflictPolicy:   config.TurnSelectionConflictRelaxMinRecency,
		Continuity:       config.TurnSelectionContinuityDisabled,
		FailureMode:      config.ContextCompressionFailureClosed,
		Scoring: &config.ContextTurnSelectionScoringConfig{
			RelevanceWeight:      &relWeight,
			RecencyWeight:        &recWeight,
			ScorerFallback:       config.TurnSelectionScorerFallbackFail,
			MaxHistoryTurns:      128,
			MaxCandidateTurns:    32,
			MaxTurnTextBytes:     2048,
			MaxQueryBytes:        1024,
			MaxScoredTurns:       16,
			MaxScoringBytes:      16384,
			MaxContinuityAnchors: 2,
			ScoringTimeoutMs:     25,
			TimeoutMs:            80,
		},
	}
	budget := &config.ContextBudgetConfig{
		MaxTokens:           &config.CompressionTokenLimit{Value: 4096},
		ReserveOutputTokens: &config.CompressionTokenLimit{Value: 512},
	}
	got := PolicyFromConfig(cfg, budget)
	if err := got.Validate(); err != nil {
		t.Fatalf("configured policy invalid: %v", err)
	}
	if got.Budget.MaxInputTokens != 4096 ||
		got.Budget.OutputReserveTokens != 512 ||
		got.Budget.MaxHistoryTokens != 1500 ||
		got.Budget.MaxPriorTurns != 4 ||
		got.Budget.MinRecentTurns != 0 ||
		got.Budget.ConflictPolicy != ConflictRelaxMinRecency ||
		got.Scoring.Continuity != ContinuityDisabled ||
		got.FailureMode != contextcompression.FailureClosed {
		t.Fatalf("unexpected mapped policy: %+v", got)
	}
	if got.Scoring.RelevanceWeight != 0.8 ||
		got.Scoring.RecencyWeight != 0.2 ||
		got.Scoring.ContinuityWeight != DefaultContinuityWeight ||
		got.Scoring.ScorerFallback != ScorerFallbackFail ||
		got.Scoring.MaxHistoryTurns != 128 ||
		got.Scoring.MaxCandidateTurns != 32 ||
		got.Scoring.MaxTurnTextBytes != 2048 ||
		got.Scoring.MaxQueryBytes != 1024 ||
		got.Scoring.MaxScoredTurns != 16 ||
		got.Scoring.MaxScoringBytes != 16384 ||
		got.Scoring.MaxContinuityAnchors != 2 ||
		got.Scoring.ScoringTimeout != 25*time.Millisecond ||
		got.Scoring.Timeout != 80*time.Millisecond {
		t.Fatalf("unexpected mapped scoring policy: %+v", got.Scoring)
	}
}

func TestPolicyFromConfigPartialAndZeroWeightOverrides(t *testing.T) {
	relWeight := 0.7
	partial := PolicyFromConfig(&config.ContextTurnSelectionConfig{
		Enabled: true,
		Scoring: &config.ContextTurnSelectionScoringConfig{
			RelevanceWeight: &relWeight,
		},
	}, nil)
	if err := partial.Validate(); err != nil {
		t.Fatalf("partial weight override produced invalid policy: %v", err)
	}
	if partial.Scoring.RelevanceWeight != 0.7 ||
		partial.Scoring.RecencyWeight != DefaultRecencyWeight ||
		partial.Scoring.ContinuityWeight != DefaultContinuityWeight {
		t.Fatalf("partial override should preserve unset default weights: %+v", partial.Scoring)
	}

	zero := 0.0
	explicitZero := PolicyFromConfig(&config.ContextTurnSelectionConfig{
		Enabled: true,
		Scoring: &config.ContextTurnSelectionScoringConfig{
			ContinuityWeight: &zero,
		},
	}, nil)
	if err := explicitZero.Validate(); err != nil {
		t.Fatalf("explicit zero weight override produced invalid policy: %v", err)
	}
	if explicitZero.Scoring.RelevanceWeight != DefaultRelevanceWeight ||
		explicitZero.Scoring.RecencyWeight != DefaultRecencyWeight ||
		explicitZero.Scoring.ContinuityWeight != 0 {
		t.Fatalf("explicit zero should zero only that weight: %+v", explicitZero.Scoring)
	}
}

func TestPolicyFromConfigAutoBudgetLeavesExplicitCapsUnset(t *testing.T) {
	got := PolicyFromConfig(
		&config.ContextTurnSelectionConfig{Enabled: true},
		&config.ContextBudgetConfig{
			MaxTokens:           &config.CompressionTokenLimit{Auto: true},
			ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
		},
	)
	if got.Budget.MaxInputTokens != 0 || got.Budget.OutputReserveTokens != 0 {
		t.Fatalf("auto budget should leave explicit policy token caps zero: %+v", got.Budget)
	}
}

func TestSanitizeCounterSourcePreservesTokenizerVariants(t *testing.T) {
	for _, want := range []string{"tokenizer_exact", "tokenizer_proxy", "neutral_estimate", "tokenizer", "heuristic"} {
		if got := sanitizeCounterSource(want); got != want {
			t.Fatalf("sanitizeCounterSource(%q) = %q, want %q", want, got, want)
		}
	}
}
