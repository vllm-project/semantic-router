package config

import (
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// DecisionHandoff gives the rest of an instruction's tool loop to another of
// the decision's models once the work is under way: two tool turns edited its
// files, something ran since, and nothing is failing. The model the decision
// chose does the part that needs it, and the loop's remainder, where most of an
// agent's spend is, runs on a cheaper one with the whole conversation in front
// of it. The next instruction starts from the model this one was decided on.
type DecisionHandoff struct {
	// To names the model that goes on, one of the decision's modelRefs.
	To string `yaml:"to" json:"to" jsonschema:"required"`
	// AfterToolTurns is how many tool turns the decided model answers first,
	// at least; DefaultHandoffAfterToolTurns without it.
	AfterToolTurns *int `yaml:"after_tool_turns,omitempty" json:"after_tool_turns,omitempty" jsonschema:"minimum=1"`
	// ReturnAfterFailures gives the loop back, for the rest of the
	// instruction, once this many tool results or test runs in a row failed;
	// DefaultHandoffReturnAfterFailures without it, and 0 never does.
	ReturnAfterFailures *int `yaml:"return_after_failures,omitempty" json:"return_after_failures,omitempty" jsonschema:"minimum=0"`
}

const (
	// DefaultHandoffAfterToolTurns leaves the decided model the turns in which
	// an agent reads, settles on an approach and tries it.
	DefaultHandoffAfterToolTurns = 10
	// DefaultHandoffReturnAfterFailures is a loop that is stuck, not one that
	// is trying.
	DefaultHandoffReturnAfterFailures = 3
)

// MinToolTurns is how many tool turns the decided model answers first.
func (h *DecisionHandoff) MinToolTurns() int {
	if h.AfterToolTurns == nil {
		return DefaultHandoffAfterToolTurns
	}
	return *h.AfterToolTurns
}

// MaxFailures is the run of failures that gives the loop back, 0 for never.
func (h *DecisionHandoff) MaxFailures() int {
	if h.ReturnAfterFailures == nil {
		return DefaultHandoffReturnAfterFailures
	}
	return *h.ReturnAfterFailures
}

// HandoffRef is the model ref a decision's handoff names, nil without one.
func (d *Decision) HandoffRef() *ModelRef {
	if d == nil || d.Handoff == nil {
		return nil
	}
	return ModelRefNamed(d.ModelRefs, d.Handoff.To)
}

// ModelRefNamed is the first of refs that names model, nil without one.
func ModelRefNamed(refs []ModelRef, model string) *ModelRef {
	index := slices.IndexFunc(refs, func(ref ModelRef) bool { return ref.Model == model })
	if index < 0 {
		return nil
	}
	return &refs[index]
}

// holdsToolTurns reports whether protection holds a tool loop on the model its
// instruction was decided on.
func (c *RouterConfig) holdsToolTurns() bool {
	protection := c.RouterLearning.Protection
	return c.RouterLearning.Enabled && protection.EffectiveEnabled() && protection.HoldDecisionOnToolTurns
}

func validateDecisionHandoffContracts(cfg *RouterConfig) error {
	hands := false
	for index := range cfg.Decisions {
		decision := &cfg.Decisions[index]
		if decision.Handoff == nil {
			continue
		}
		hands = true
		if err := validateDecisionHandoff(decision); err != nil {
			return err
		}
	}
	if hands && !cfg.holdsToolTurns() {
		logging.Warnf("a decision has a handoff, which moves a tool loop that protection holds: it does nothing without learning.protection.hold_decision_on_tool_turns")
	}
	return nil
}

func validateDecisionHandoff(decision *Decision) error {
	handoff, context := decision.Handoff, fmt.Sprintf("decision '%s' handoff", decision.Name)
	switch {
	case handoff.To == "":
		return fmt.Errorf("%s: to names no model", context)
	case decision.HandoffRef() == nil:
		return fmt.Errorf("%s: to is %q, which is not one of the decision's modelRefs", context, handoff.To)
	case handoff.AfterToolTurns != nil && *handoff.AfterToolTurns < 1:
		return fmt.Errorf("%s: after_tool_turns must be at least 1, got %d", context, *handoff.AfterToolTurns)
	case handoff.ReturnAfterFailures != nil && *handoff.ReturnAfterFailures < 0:
		return fmt.Errorf("%s: return_after_failures must be 0 or more, got %d", context, *handoff.ReturnAfterFailures)
	}
	return nil
}
