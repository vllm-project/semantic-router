package config

import (
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// DecisionPluginResponseGuard blocks, annotates or escalates a decision's
// answers on the signals they are checked with.
const DecisionPluginResponseGuard = "response_guard"

// What a response_guard rule does with an answer its condition matches, and,
// except for escalate, what on_unknown does with one it cannot decide.
const (
	ResponseGuardBlock    = "block"
	ResponseGuardAnnotate = "annotate"
	ResponseGuardNone     = "none"
	ResponseGuardEscalate = "escalate"
)

var (
	responseGuardUnknownActions = []string{ResponseGuardBlock, ResponseGuardAnnotate, ResponseGuardNone}
	responseGuardActions        = append(slices.Clone(responseGuardUnknownActions), ResponseGuardEscalate)
)

// ResponseGuardPluginConfig acts on the answers of a decision. A rule's when
// is a rule tree like a decision's rules: it reads request-stage signals as
// routing evaluated them, and response-stage ones (jailbreak, safety and
// systemone rules with stage: response, and every hallucination and refusal
// rule), each evaluated the first time a rule reads it. Rules run in order,
// and the first that blocks ends the guard.
type ResponseGuardPluginConfig struct {
	// Enabled false turns off the guard a decision inherits.
	Enabled *bool               `json:"enabled,omitempty" yaml:"enabled,omitempty"`
	Rules   []ResponseGuardRule `json:"rules" yaml:"rules"`
	// OnUnknown is what a rule does when its condition cannot be decided: a
	// signal it reads failed, timed out or, for a hallucination rule, had no
	// grounding context to check the answer against. Default annotate.
	OnUnknown string `json:"on_unknown,omitempty" yaml:"on_unknown,omitempty" jsonschema:"enum=block,enum=annotate,enum=none"`
	// HoldStream holds a streamed answer until the guard has read all of it,
	// so annotate-only rules' codes reach x-vsr-warnings. It costs
	// time-to-first-token. Without it, annotate-only guards keep true
	// streaming, as before.
	HoldStream bool `json:"hold_stream,omitempty" yaml:"hold_stream,omitempty"`
}

// ResponseGuardRule is one condition on an answer and what happens to an
// answer that meets it: block answers with the Router's 400 error, annotate
// adds a code to x-vsr-warnings, none only records the outcome and escalate
// has a stronger model of the decision go on from the answer that ends a turn.
type ResponseGuardRule struct {
	When   RuleNode `json:"when" yaml:"when"`
	Action string   `json:"action" yaml:"action" jsonschema:"enum=block,enum=annotate,enum=none,enum=escalate"`
	// To names the model an escalated answer goes on with, one of the
	// decision's modelRefs.
	To string `json:"to,omitempty" yaml:"to,omitempty"`
	// Details also writes a note naming what was found at the head of an
	// annotated answer.
	Details bool `json:"details,omitempty" yaml:"details,omitempty"`
}

// GetResponseGuardConfig returns the response_guard plugin configuration with
// its rule trees normalized, or nil when the decision has none.
func (d *Decision) GetResponseGuardConfig() *ResponseGuardPluginConfig {
	return ResponseGuardPluginOf(d.Plugins)
}

// ResponseGuardPluginOf is the response_guard plugin among a request's
// plugins with its rule trees normalized, nil without one or when disabled.
func ResponseGuardPluginOf(plugins []DecisionPlugin) *ResponseGuardPluginConfig {
	guard := decodePlugin(plugins, DecisionPluginResponseGuard, &ResponseGuardPluginConfig{})
	if !guard.IsEnabled() {
		return nil
	}
	for i := range guard.Rules {
		// Validated at load; normalizing gives an omitted operator its AND.
		_ = normalizeRuleOperator(&guard.Rules[i].When, "when", false)
	}
	return guard
}

// Reads reports whether a rule of the guard reads a signal of signalType.
func (c *ResponseGuardPluginConfig) Reads(signalType string) bool {
	for i := range c.Rules {
		if len(collectSignalNames(&c.Rules[i].When, signalType)) > 0 {
			return true
		}
	}
	return false
}

// IsEnabled reports whether the guard runs: unless enabled is false.
func (c *ResponseGuardPluginConfig) IsEnabled() bool {
	return c != nil && (c.Enabled == nil || *c.Enabled)
}

// EffectiveOnUnknown is what a rule whose condition is unknown does.
func (c *ResponseGuardPluginConfig) EffectiveOnUnknown() string {
	if c == nil || c.OnUnknown == "" {
		return ResponseGuardAnnotate
	}
	return c.OnUnknown
}

// Enforces reports whether the guard can refuse or rewrite an answer: a rule
// that blocks or writes a note, or on_unknown: block. Annotate-only and
// record-only guards do not enforce, even with HoldStream — opting into the
// hold is about delivering their codes, not about refusing the answer.
func (c *ResponseGuardPluginConfig) Enforces() bool {
	if c == nil {
		return false
	}
	if c.EffectiveOnUnknown() == ResponseGuardBlock {
		return true
	}
	for _, rule := range c.Rules {
		if rule.Action == ResponseGuardBlock || (rule.Action == ResponseGuardAnnotate && rule.Details) {
			return true
		}
	}
	return false
}

// Escalates reports whether a rule of the guard has another model go on from
// an answer.
func (c *ResponseGuardPluginConfig) Escalates() bool {
	return c != nil && slices.ContainsFunc(c.Rules, func(rule ResponseGuardRule) bool { return rule.Action == ResponseGuardEscalate })
}

// HoldsStream reports whether the Router must hold a streamed answer until
// the guard has read all of it: a guard that enforces, or any guard that opts
// in with HoldStream so its annotate-only codes reach x-vsr-warnings. A held
// answer is still bound by the hold limit; an answer that exceeds it is
// refused unread, whatever the guard's rules do.
func (c *ResponseGuardPluginConfig) HoldsStream() bool {
	return c != nil && (c.Enforces() || c.HoldStream)
}

// validateResponseGuardPlugin checks a guard's shape: its rules, their
// actions and the condition trees they read. Which signals a tree may name
// depends on its recipe (validateResponseGuardReferences).
func validateResponseGuardPlugin(at PluginAt, p *ResponseGuardPluginConfig) error {
	if len(p.Rules) == 0 && p.IsEnabled() {
		return at.Errorf("rules: at least one rule is required")
	}
	if p.OnUnknown != "" && !slices.Contains(responseGuardUnknownActions, p.OnUnknown) {
		return at.Errorf("on_unknown must be %s", strings.Join(responseGuardUnknownActions, ", "))
	}
	for i := range p.Rules {
		rule := &p.Rules[i]
		path := fmt.Sprintf("rules[%d]", i)
		if !slices.Contains(responseGuardActions, rule.Action) {
			return at.Errorf("%s.action must be %s", path, strings.Join(responseGuardActions, ", "))
		}
		if rule.Details && rule.Action != ResponseGuardAnnotate {
			return at.Errorf("%s.details applies only to action: annotate", path)
		}
		if escalates := rule.Action == ResponseGuardEscalate; escalates && rule.To == "" {
			return at.Errorf("%s.to is required with action: escalate: the model that goes on from the answer", path)
		} else if !escalates && rule.To != "" {
			return at.Errorf("%s.to applies only to action: escalate", path)
		}
		if err := normalizeRuleOperator(&rule.When, path+".when", false); err != nil {
			return at.Errorf("%w", err)
		}
		if err := validateResponseGuardTree(&rule.When, path+".when"); err != nil {
			return at.Errorf("%w", err)
		}
	}
	return nil
}

// validateResponseGuardEscalation checks the model each escalate rule of the
// guard at path names against refs, the modelRefs of the guard's decision,
// which default plugins do not have.
func validateResponseGuardEscalation(path string, guard *ResponseGuardPluginConfig, refs []ModelRef) error {
	if !guard.IsEnabled() {
		return nil
	}
	for i, rule := range guard.Rules {
		switch {
		case rule.Action != ResponseGuardEscalate:
		case len(refs) == 0:
			return fmt.Errorf("%s.rules[%d]: action: escalate goes on with one of a decision's modelRefs, and there are none here; set the rule in the response_guard of a decision that lists its models", path, i)
		case ModelRefNamed(refs, rule.To) == nil:
			return fmt.Errorf("%s.rules[%d]: to is %q, which is not one of the decision's modelRefs", path, i, rule.To)
		}
	}
	return nil
}

// validateResponseGuardTree refuses what a guard condition cannot carry: an
// unknown condition takes the guard's on_unknown, so no node sets its own
// on_error or on_unknown.
func validateResponseGuardTree(node *RuleNode, path string) error {
	if node.OnUnknown != "" || node.OnError != "" {
		return fmt.Errorf("%s: a response_guard condition takes the guard's on_unknown; remove on_error and on_unknown", path)
	}
	if !node.IsLeaf() {
		for i := range node.Conditions {
			if err := validateResponseGuardTree(&node.Conditions[i], fmt.Sprintf("%s.conditions[%d]", path, i)); err != nil {
				return err
			}
		}
		return nil
	}
	signalType := strings.ToLower(strings.TrimSpace(node.Type))
	if signalType != SignalTypeProjection && !IsSupportedSignalType(signalType) {
		return fmt.Errorf("%s: unsupported signal type %q", path, node.Type)
	}
	return nil
}

// validateResponseGuardReferences resolves every condition of a routing
// scope's guards, its decisions' and its default plugins', against the
// signals the scope declares; a guard may name a response-stage rule, which no
// decision rule can.
func validateResponseGuardReferences(cfg *RouterConfig) error {
	declared := projectionDeclaredSignals(cfg)
	declared[SignalTypeHallucination] = collectHallucinationRuleNames(cfg.HallucinationRules)
	declared[SignalTypeProjection] = collectProjectionOutputNames(cfg.Projections.Mappings)
	escalates := false
	for i := range cfg.Decisions {
		decision := &cfg.Decisions[i]
		guard := decision.GetResponseGuardConfig()
		if err := validateResponseGuardRules(cfg, decision.Name, guard, declared); err != nil {
			return err
		}
		escalates = escalates || guard.Escalates()
	}
	if escalates && !cfg.holdsToolTurns() {
		logging.Warnf("a response_guard rule escalates an answer: without learning.protection.hold_decision_on_tool_turns the rest of the instruction is not held on the model that went on from it")
	}
	return validateResponseGuardRules(cfg, cfg.ScopePath("plugins"), ResponseGuardPluginOf(cfg.DefaultPlugins), declared)
}

func validateResponseGuardRules(cfg *RouterConfig, owner string, guard *ResponseGuardPluginConfig, declared map[string]map[string]struct{}) error {
	if guard == nil {
		return nil
	}
	for j := range guard.Rules {
		if err := validateResponseGuardLeaves(cfg, owner, j, &guard.Rules[j].When, declared); err != nil {
			return err
		}
	}
	return nil
}

func validateResponseGuardLeaves(cfg *RouterConfig, decisionName string, rule int, node *RuleNode, declared map[string]map[string]struct{}) error {
	if !node.IsLeaf() {
		for i := range node.Conditions {
			if err := validateResponseGuardLeaves(cfg, decisionName, rule, &node.Conditions[i], declared); err != nil {
				return err
			}
		}
		return nil
	}
	signalType := strings.ToLower(strings.TrimSpace(node.Type))
	if !projectionInputDeclared(declared, signalType, node.Name) {
		return fmt.Errorf("decision %q response_guard rules[%d]: signal %s(%q) is not declared in this recipe", decisionName, rule, signalType, node.Name)
	}
	return validateDecisionLeafNode(cfg, decisionName, node)
}

func collectHallucinationRuleNames(rules []HallucinationRule) map[string]struct{} {
	names := make(map[string]struct{}, len(rules))
	for _, rule := range rules {
		names[rule.Name] = struct{}{}
	}
	return names
}

func collectProjectionOutputNames(mappings []ProjectionMapping) map[string]struct{} {
	names := map[string]struct{}{}
	for _, mapping := range mappings {
		for _, output := range mapping.Outputs {
			names[output.Name] = struct{}{}
		}
	}
	return names
}

// ResponseGuardRequestConditions are the request-stage conditions of the
// guard among a request's plugins: routing evaluates them with the decisions'
// own, so the guard reads them once the model has answered.
func (c *RouterConfig) ResponseGuardRequestConditions(plugins []DecisionPlugin) []RuleNode {
	guard := ResponseGuardPluginOf(plugins)
	if guard == nil {
		return nil
	}
	var leaves []RuleNode
	var collect func(node *RuleNode)
	collect = func(node *RuleNode) {
		if !node.IsLeaf() {
			for i := range node.Conditions {
				collect(&node.Conditions[i])
			}
			return
		}
		if c.SignalStageOf(node.Type, node.Name) == SignalStageRequest {
			leaves = append(leaves, *node)
		}
	}
	for i := range guard.Rules {
		collect(&guard.Rules[i].When)
	}
	return leaves
}
