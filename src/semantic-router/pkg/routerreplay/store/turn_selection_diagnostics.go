package store

// TurnSelectionDecision is one turn's bounded, content-minimized selection
// outcome recorded on Replay diagnostics. It carries only numeric turn/message
// identities, token counts, and closed enum tags.
type TurnSelectionDecision struct {
	TurnID         int    `json:"turn_id"`
	FirstMessageID int    `json:"first_message_id"`
	MessageCount   int    `json:"message_count"`
	Tokens         int    `json:"tokens"`
	Outcome        string `json:"outcome"`
	Reason         string `json:"reason"`
}

// TurnSelectionDiagnostics is the bounded, content-minimized receipt of a
// request's complete-turn selection step (#3344). It never carries message
// text, tool arguments, content hashes, recovery keys, or raw error strings.
type TurnSelectionDiagnostics struct {
	Strategy               string                  `json:"strategy"`
	Outcome                string                  `json:"outcome"`
	Reason                 string                  `json:"reason"`
	BudgetStatus           string                  `json:"budget_status"`
	ScoringSource          string                  `json:"scoring_source"`
	FallbackReason         string                  `json:"fallback_reason,omitempty"`
	TokenCounterSource     string                  `json:"token_counter_source"`
	RecoveryStatus         string                  `json:"recovery_status"`
	ExaminedMessages       int                     `json:"examined_messages"`
	ExaminedTurns          int                     `json:"examined_turns"`
	ProtectedMessages      int                     `json:"protected_messages"`
	ProtectedTurns         int                     `json:"protected_turns"`
	EligibleTurns          int                     `json:"eligible_turns"`
	ScoredTurns            int                     `json:"scored_turns"`
	CandidatesTruncated    bool                    `json:"candidates_truncated,omitempty"`
	ContinuityBoostedTurns int                     `json:"continuity_boosted_turns"`
	MinRecentRequested     int                     `json:"min_recent_requested"`
	MinRecentRetained      int                     `json:"min_recent_retained"`
	RetainedMessages       int                     `json:"retained_messages"`
	RetainedTurns          int                     `json:"retained_turns"`
	RemovedMessages        int                     `json:"removed_messages"`
	RemovedTurns           int                     `json:"removed_turns"`
	EffectiveInputBudget   int                     `json:"effective_input_budget"`
	ReservedOutputTokens   int                     `json:"reserved_output_tokens"`
	FixedOverheadTokens    int                     `json:"fixed_overhead_tokens"`
	AvailableHistoryBudget int                     `json:"available_history_budget"`
	RetainedHistoryTokens  int                     `json:"retained_history_tokens"`
	RemovedHistoryTokens   int                     `json:"removed_history_tokens"`
	Decisions              []TurnSelectionDecision `json:"decisions,omitempty"`
	DecisionsTruncated     bool                    `json:"decisions_truncated,omitempty"`
}

// Clone returns a deep copy of the turn-selection receipt.
func (d *TurnSelectionDiagnostics) Clone() *TurnSelectionDiagnostics {
	if d == nil {
		return nil
	}
	clone := *d
	if d.Decisions != nil {
		clone.Decisions = append([]TurnSelectionDecision(nil), d.Decisions...)
	}
	return &clone
}
