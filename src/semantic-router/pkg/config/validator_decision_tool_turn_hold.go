package config

import "fmt"

// maxDecisionToolTurnHoldSteps bounds a decision's tool_turn_hold, so a hold
// keeps a model for a bounded part of one instruction rather than the rest of
// a workspace's work.
const maxDecisionToolTurnHoldSteps = 32

// validateDecisionToolTurnHolds checks each decision's tool_turn_hold: the
// bound is positive and in range, and the decision lists a model to hold.
func validateDecisionToolTurnHolds(cfg *RouterConfig) error {
	if cfg == nil {
		return nil
	}
	decisions := cfg.AllRoutingDecisions()
	for index := range decisions {
		decision := &decisions[index]
		if decision.ToolTurnHold == nil {
			continue
		}
		context := fmt.Sprintf("decision '%s'", decision.Name)
		if err := decision.ToolTurnHold.Validate(); err != nil {
			return fmt.Errorf("%s %w", context, err)
		}
		if len(decision.ModelRefs) == 0 {
			return fmt.Errorf("%s tool_turn_hold: the decision lists no modelRefs to hold", context)
		}
		if decision.Action != nil || decision.GetFastResponseConfig() != nil {
			return fmt.Errorf("%s tool_turn_hold: the decision answers without a model; drop tool_turn_hold", context)
		}

	}
	return nil
}

// Validate enforces the same window bounds in YAML and the routing DSL.
func (h *DecisionToolTurnHold) Validate() error {
	if h.Steps < 1 || h.Steps > maxDecisionToolTurnHoldSteps {
		return fmt.Errorf("tool_turn_hold: steps must be within [1, %d], got %d", maxDecisionToolTurnHoldSteps, h.Steps)
	}
	if h.RetrySteps < 0 || h.RetrySteps > maxDecisionToolTurnHoldSteps-h.Steps {
		return fmt.Errorf("tool_turn_hold: retry_steps must be nonnegative and steps + retry_steps cannot exceed %d", maxDecisionToolTurnHoldSteps)
	}
	switch h.Exit {
	case "", ToolTurnHoldExitFailureClear, ToolTurnHoldExitRepair, ToolTurnHoldExitProgress:
		return nil
	default:
		return fmt.Errorf("tool_turn_hold: exit must be %s, %s or %s, got %q", ToolTurnHoldExitFailureClear, ToolTurnHoldExitRepair, ToolTurnHoldExitProgress, h.Exit)
	}
}
