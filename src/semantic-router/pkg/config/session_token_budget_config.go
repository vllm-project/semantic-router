package config

import "fmt"

// SessionTokenBudgetRefuse refuses a turn its session's token budget has no
// room for, before any model is called. It is the default on_exhausted action.
const SessionTokenBudgetRefuse = "refuse"

// SessionTokenBudget caps the tokens one session may use in a recipe. It
// counts tokens rather than spend, so it also holds for models with no price.
type SessionTokenBudget struct {
	// Limit is the most prompt plus completion tokens the session's turns may
	// use together, cached prompt tokens included.
	Limit int64 `yaml:"limit" json:"limit" jsonschema:"required,minimum=1"`
	// OnExhausted is what a turn that does not fit gets: refuse, the default.
	OnExhausted string `yaml:"on_exhausted,omitempty" json:"on_exhausted,omitempty" jsonschema:"enum=refuse"`
}

// Clone returns a copy.
func (b *SessionTokenBudget) Clone() *SessionTokenBudget {
	if b == nil {
		return nil
	}
	clone := *b
	return &clone
}

func validateSessionTokenBudget(path string, budget *SessionTokenBudget) error {
	if budget == nil {
		return nil
	}
	if budget.Limit <= 0 {
		return fmt.Errorf("%s.session_token_budget.limit must be greater than 0", path)
	}
	if budget.OnExhausted != "" && budget.OnExhausted != SessionTokenBudgetRefuse {
		return fmt.Errorf("%s.session_token_budget.on_exhausted must be %q, got %q", path, SessionTokenBudgetRefuse, budget.OnExhausted)
	}
	return nil
}
