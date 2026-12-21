package dsl

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Keep the window explicit through both route and decision-tree conversions.
// A malformed block must never silently become an unbounded or missing hold.
func (r *RouteDecl) setToolTurnHold(raw *rawToolTurnHold) {
	if r.ToolTurnHold != nil {
		r.toolTurnHoldError = "duplicate TOOL_TURN_HOLD"
		return
	}
	h := &config.DecisionToolTurnHold{}
	r.ToolTurnHold = h
	seen := map[string]bool{}
	for _, field := range raw.Fields {
		if seen[field.Key] {
			r.toolTurnHoldError = fmt.Sprintf("duplicate TOOL_TURN_HOLD field %q", field.Key)
			return
		}
		seen[field.Key] = true
		switch {
		case field.Key == "steps" && field.Value != nil && field.Value.Int != nil:
			h.Steps = *field.Value.Int
		case field.Key == "retry_steps" && field.Value != nil && field.Value.Int != nil:
			h.RetrySteps = *field.Value.Int
		case field.Key == "exit" && field.Value != nil && (field.Value.Str != nil || field.Value.BareStr != nil):
			h.Exit = stringEntry(field)
		default:
			r.toolTurnHoldError = fmt.Sprintf("invalid TOOL_TURN_HOLD field %q", field.Key)
			return
		}
	}
	if err := h.Validate(); err != nil {
		r.toolTurnHoldError = err.Error()
	}
}
