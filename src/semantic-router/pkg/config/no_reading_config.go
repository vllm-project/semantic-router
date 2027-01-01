package config

import (
	"fmt"
	"slices"
	"strings"
)

// The actions of a recipe's no_reading policy.
const (
	// NoReadingActionRoute routes the catch-all decision the instruction
	// matched, as it would with no policy.
	NoReadingActionRoute = "route"
	// NoReadingActionHold keeps the session's current model and effort, and
	// routes the policy's start when the session holds none.
	NoReadingActionHold = "hold"
)

// NoReadingPolicy is what a recipe does with an instruction the decision
// model gives no reading: the systemone rules it asked failed, timed out or
// answered nothing at or above their thresholds, so the instruction matches
// only the recipe's catch-all decision, which would route it as if it had
// read as that decision's work.
type NoReadingPolicy struct {
	// Action is route, the default, or hold.
	Action string `yaml:"action,omitempty" json:"action,omitempty" jsonschema:"enum=route,enum=hold"`
	// Rules are the request-stage systemone rules whose answers make a
	// reading. Unset, every one the instruction asked does.
	Rules []string `yaml:"rules,omitempty" json:"rules,omitempty"`
	// Start is where a held instruction goes when its session holds no
	// model. Unset, the catch-all decision routes it as it matched.
	Start *NoReadingStart `yaml:"start,omitempty" json:"start,omitempty"`
}

// NoReadingStart is a decision of the recipe and, optionally, the step of
// its modelRefs an instruction starts on.
type NoReadingStart struct {
	Decision string `yaml:"decision" json:"decision" jsonschema:"required"`
	// Model and ReasoningEffort name one of the decision's modelRefs. Unset,
	// the decision selects among its models as it does when it matches.
	Model           string `yaml:"model,omitempty" json:"model,omitempty"`
	ReasoningEffort string `yaml:"reasoning_effort,omitempty" json:"reasoning_effort,omitempty"`
}

// Holds reports whether the policy holds an instruction with no reading.
func (p *NoReadingPolicy) Holds() bool {
	return p != nil && p.Action == NoReadingActionHold
}

// Clone returns a deep copy.
func (p *NoReadingPolicy) Clone() *NoReadingPolicy {
	if p == nil {
		return nil
	}
	clone := *p
	clone.Rules = slices.Clone(p.Rules)
	if p.Start != nil {
		start := *p.Start
		clone.Start = &start
	}
	return &clone
}

// StartRef is the modelRef of decision that the start names, nil when it
// names none or decision does not list it.
func (s *NoReadingStart) StartRef(decision *Decision) *ModelRef {
	if s == nil || decision == nil || strings.TrimSpace(s.Model) == "" {
		return nil
	}
	for index := range decision.ModelRefs {
		ref := &decision.ModelRefs[index]
		if ref.Model == s.Model && (s.ReasoningEffort == "" || ref.ReasoningEffort == s.ReasoningEffort) {
			return ref
		}
	}
	return nil
}

// validateNoReading checks a recipe's no_reading policy: a known action,
// rules among the recipe's request-stage systemone rules, and a start that
// names one of its decisions and, with a model, one of that decision's
// modelRefs.
func validateNoReading(path string, recipe CanonicalRecipe) error {
	policy := recipe.NoReading
	if policy == nil {
		return nil
	}
	path += ".no_reading"
	switch policy.Action {
	case "", NoReadingActionRoute, NoReadingActionHold:
	default:
		return fmt.Errorf("%s.action must be %q or %q, got %q", path, NoReadingActionRoute, NoReadingActionHold, policy.Action)
	}
	for index, name := range policy.Rules {
		if !slices.ContainsFunc(recipe.Signals.SystemOne, func(rule SystemOneRule) bool {
			return rule.Name == name && rule.EffectiveStage() == SystemOneStageRequest
		}) {
			return fmt.Errorf("%s.rules[%d]: %q is not a request-stage systemone rule of the recipe", path, index, name)
		}
	}
	start := policy.Start
	if start == nil {
		return nil
	}
	index := slices.IndexFunc(recipe.Decisions, func(decision Decision) bool { return decision.Name == start.Decision })
	if index < 0 {
		return fmt.Errorf("%s.start.decision: %q is not a decision of the recipe", path, start.Decision)
	}
	if start.Model == "" {
		if start.ReasoningEffort != "" {
			return fmt.Errorf("%s.start.reasoning_effort needs start.model", path)
		}
		return nil
	}
	if start.StartRef(&recipe.Decisions[index]) == nil {
		return fmt.Errorf("%s.start: decision %q lists no modelRef %q at that reasoning effort", path, start.Decision, start.Model)
	}
	return nil
}
