package config

import "strings"

const (
	TurnSelectionStrategyRelevance = "relevance"
	TurnSelectionStrategyRecency   = "recency"
	TurnSelectionStrategyFull      = "full"

	TurnSelectionConflictStrict          = "strict"
	TurnSelectionConflictRelaxMinRecency = "relax_min_recency"
	TurnSelectionConflictDropEligible    = "drop_eligible"

	TurnSelectionContinuityEnabled  = "enabled"
	TurnSelectionContinuityDisabled = "disabled"

	TurnSelectionScorerFallbackLexical = "lexical"
	TurnSelectionScorerFallbackFail    = "fail"

	DefaultTurnSelectionMinRecentTurns = 1
)

// ContextHistoryConfig configures ordered history transformations that run
// after context enrichment and before block compression in the shared
// transformation plan: optional topic-change reset (#3343, reserved) followed
// by complete-turn selection (#3344).
type ContextHistoryConfig struct {
	// SelectTurns selects complete prior conversation turns under a context
	// budget while keeping tool exchanges atomic and protecting instructions,
	// injected context, multimodal content, and the live turn.
	SelectTurns *ContextTurnSelectionConfig `json:"select_turns,omitempty" yaml:"select_turns,omitempty"`
}

// ContextTurnSelectionConfig configures complete-turn history selection
// (#3344). It is strictly opt-in via Enabled.
type ContextTurnSelectionConfig struct {
	// Enabled turns complete-turn selection on for the context plugin.
	Enabled bool `json:"enabled" yaml:"enabled"`
	// Strategy chooses how eligible prior turns compete for the history
	// budget: relevance (default), recency, or full.
	Strategy string `json:"strategy,omitempty" yaml:"strategy,omitempty" jsonschema:"enum=relevance,enum=recency,enum=full"`
	// MaxHistoryTokens caps retained eligible prior-turn tokens in addition to
	// the model and shared context budget. Zero leaves it unbounded.
	MaxHistoryTokens int `json:"max_history_tokens,omitempty" yaml:"max_history_tokens,omitempty" jsonschema:"minimum=0"`
	// MaxPriorTurns caps the number of retained eligible prior turns. Zero
	// leaves turn count unbounded.
	MaxPriorTurns int `json:"max_prior_turns,omitempty" yaml:"max_prior_turns,omitempty" jsonschema:"minimum=0"`
	// MinRecentTurns guarantees retention of the contiguous newest eligible
	// prior turns. Unset defaults to 1; explicit 0 disables the floor.
	MinRecentTurns *int `json:"min_recent_turns,omitempty" yaml:"min_recent_turns,omitempty" jsonschema:"minimum=0"`
	// ConflictPolicy decides what happens when protected content or
	// min_recent_turns exceeds the effective budget: strict (default),
	// relax_min_recency, or drop_eligible.
	ConflictPolicy string `json:"conflict_policy,omitempty" yaml:"conflict_policy,omitempty" jsonschema:"enum=strict,enum=relax_min_recency,enum=drop_eligible"`
	// Continuity controls deterministic referential and revision continuity
	// boosting: enabled (default) or disabled.
	Continuity string `json:"continuity,omitempty" yaml:"continuity,omitempty" jsonschema:"enum=enabled,enum=disabled"`
	// FailureMode fail_open (default) leaves history unchanged if selection
	// fails; fail_closed rejects the request.
	FailureMode string `json:"failure_mode,omitempty" yaml:"failure_mode,omitempty" jsonschema:"enum=fail_open,enum=fail_closed"`
	// Scoring overrides bounded ranking weights and work limits.
	Scoring *ContextTurnSelectionScoringConfig `json:"scoring,omitempty" yaml:"scoring,omitempty"`
}

// ContextTurnSelectionScoringConfig overrides bounded ranking weights and
// deterministic work limits for turn selection. Unset fields retain defaults.
type ContextTurnSelectionScoringConfig struct {
	RelevanceWeight      *float64 `json:"relevance_weight,omitempty" yaml:"relevance_weight,omitempty" jsonschema:"minimum=0"`
	RecencyWeight        *float64 `json:"recency_weight,omitempty" yaml:"recency_weight,omitempty" jsonschema:"minimum=0"`
	ContinuityWeight     *float64 `json:"continuity_weight,omitempty" yaml:"continuity_weight,omitempty" jsonschema:"minimum=0"`
	ScorerFallback       string   `json:"scorer_fallback,omitempty" yaml:"scorer_fallback,omitempty" jsonschema:"enum=lexical,enum=fail"`
	MaxHistoryTurns      int      `json:"max_history_turns,omitempty" yaml:"max_history_turns,omitempty" jsonschema:"minimum=0"`
	MaxCandidateTurns    int      `json:"max_candidate_turns,omitempty" yaml:"max_candidate_turns,omitempty" jsonschema:"minimum=0"`
	MaxTurnTextBytes     int      `json:"max_turn_text_bytes,omitempty" yaml:"max_turn_text_bytes,omitempty" jsonschema:"minimum=0"`
	MaxQueryBytes        int      `json:"max_query_bytes,omitempty" yaml:"max_query_bytes,omitempty" jsonschema:"minimum=0"`
	MaxScoredTurns       int      `json:"max_scored_turns,omitempty" yaml:"max_scored_turns,omitempty" jsonschema:"minimum=0"`
	MaxScoringBytes      int      `json:"max_scoring_bytes,omitempty" yaml:"max_scoring_bytes,omitempty" jsonschema:"minimum=0"`
	MaxContinuityAnchors int      `json:"max_continuity_anchors,omitempty" yaml:"max_continuity_anchors,omitempty" jsonschema:"minimum=0"`
	ScoringTimeoutMs     int      `json:"scoring_timeout_ms,omitempty" yaml:"scoring_timeout_ms,omitempty" jsonschema:"minimum=0"`
	TimeoutMs            int      `json:"timeout_ms,omitempty" yaml:"timeout_ms,omitempty" jsonschema:"minimum=0"`
}

// EffectiveStrategy returns the defaulted turn-selection strategy.
func (c *ContextTurnSelectionConfig) EffectiveStrategy() string {
	if c == nil || strings.TrimSpace(c.Strategy) == "" {
		return TurnSelectionStrategyRelevance
	}
	return strings.TrimSpace(c.Strategy)
}

// EffectiveMinRecentTurns returns the configured minimum recent eligible prior
// turns, defaulting to 1 when omitted.
func (c *ContextTurnSelectionConfig) EffectiveMinRecentTurns() int {
	if c == nil || c.MinRecentTurns == nil {
		return DefaultTurnSelectionMinRecentTurns
	}
	return *c.MinRecentTurns
}

// EffectiveConflictPolicy returns the defaulted budget-conflict policy.
func (c *ContextTurnSelectionConfig) EffectiveConflictPolicy() string {
	if c == nil || strings.TrimSpace(c.ConflictPolicy) == "" {
		return TurnSelectionConflictStrict
	}
	return strings.TrimSpace(c.ConflictPolicy)
}

// EffectiveContinuity returns the defaulted continuity mode.
func (c *ContextTurnSelectionConfig) EffectiveContinuity() string {
	if c == nil || strings.TrimSpace(c.Continuity) == "" {
		return TurnSelectionContinuityEnabled
	}
	return strings.TrimSpace(c.Continuity)
}

// EffectiveFailureMode returns the defaulted turn-selection failure mode.
func (c *ContextTurnSelectionConfig) EffectiveFailureMode() string {
	if c == nil || strings.TrimSpace(c.FailureMode) == "" {
		return ContextCompressionFailureOpen
	}
	return strings.TrimSpace(c.FailureMode)
}

// EffectiveScorerFallback returns the defaulted external-scorer fallback mode.
func (c *ContextTurnSelectionScoringConfig) EffectiveScorerFallback() string {
	if c == nil || strings.TrimSpace(c.ScorerFallback) == "" {
		return TurnSelectionScorerFallbackLexical
	}
	return strings.TrimSpace(c.ScorerFallback)
}
