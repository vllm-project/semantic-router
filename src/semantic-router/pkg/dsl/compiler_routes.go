package dsl

import (
	"gopkg.in/yaml.v2"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func (c *Compiler) compileRoutes() {
	for _, r := range c.prog.Routes {
		c.config.Decisions = append(c.config.Decisions, c.compileRoute(r))
	}
}

func (c *Compiler) compileRoute(r *RouteDecl) config.Decision {
	decision := config.Decision{
		Name:        r.Name,
		Description: r.Description,
		Priority:    r.Priority,
		Tier:        r.Tier,
		Rules:       c.compileRouteRules(r),
	}
	decision.Rules.OnUnknown = config.UnknownPolicy(r.OnUnknown)
	if r.Action != nil {
		decision.Action = &config.DecisionAction{
			Type:        r.Action.Type,
			Destination: r.Action.Destination,
		}
	}

	for _, m := range r.Models {
		c.appendModelRef(&decision, m)
	}

	for _, iter := range r.CandidateIterations {
		compiled := c.compileCandidateIteration(iter)
		decision.CandidateIterations = append(decision.CandidateIterations, compiled)
		if compiled.Source == "models" && iterEmitsVariable(compiled) {
			for _, model := range iter.Models {
				c.appendModelRefIfMissing(&decision, model)
			}
		}
	}

	if r.Algorithm != nil {
		decision.Algorithm = c.compileAlgorithm(r.Algorithm)
	}

	for _, pr := range r.Plugins {
		if dp := c.compilePluginRef(pr); dp != nil {
			decision.Plugins = append(decision.Plugins, *dp)
		}
	}

	c.compileRouteRetention(r, &decision)
	c.compileRouteOutput(r, &decision)
	return decision
}

func (c *Compiler) compileRouteRules(r *RouteDecl) config.RuleCombination {
	if r.When == nil {
		return config.RuleCombination{Operator: "AND", Conditions: []config.RuleNode{}}
	}
	rules := c.compileBoolExpr(r.When)
	if rules.Operator == "" && rules.Type != "" {
		return config.RuleCombination{
			Operator:   "AND",
			Conditions: []config.RuleNode{rules},
		}
	}
	return rules
}

func (c *Compiler) appendModelRef(decision *config.Decision, m *ModelRef) {
	if decision == nil || m == nil {
		return
	}
	ref := config.ModelRef{
		Model:    m.Model,
		LoRAName: m.LoRA,
		Weight:   m.Weight,
		Rung:     m.Rung,
	}
	if m.Reasoning != nil {
		ref.UseReasoning = m.Reasoning
	}
	if m.Effort != "" {
		ref.ReasoningEffort = m.Effort
	}
	if m.Mode != "" {
		ref.ReasoningMode = m.Mode
	}
	if m.ReasoningDescription != "" {
		ref.ReasoningDescription = m.ReasoningDescription
	}
	if prompt := m.SystemPrompt; prompt != nil {
		if prompt.Text == "" && prompt.Mode == "" && prompt.Enabled == nil {
			c.addError(m.Pos, "MODEL %q: system_prompt takes a string, system_prompt_mode a string and system_prompt_enabled a boolean", m.Model)
		}
		ref.SystemPrompt = &config.SystemPromptPluginConfig{
			Enabled: prompt.Enabled, SystemPrompt: prompt.Text, Mode: prompt.Mode,
		}
	}
	decision.ModelRefs = append(decision.ModelRefs, ref)

	// Populate model_config for route-local model metadata fields.
	if m.ParamSize != "" {
		if c.config.ModelConfig == nil {
			c.config.ModelConfig = make(map[string]config.ModelParams)
		}
		mc := c.config.ModelConfig[m.Model]
		mc.ParamSize = m.ParamSize
		c.config.ModelConfig[m.Model] = mc
	}
}

func (c *Compiler) appendModelRefIfMissing(decision *config.Decision, m *ModelRef) {
	if decision == nil || m == nil {
		return
	}
	for _, existing := range decision.ModelRefs {
		if existing.Model == m.Model && existing.LoRAName == m.LoRA {
			return
		}
	}
	c.appendModelRef(decision, m)
}

func (c *Compiler) compileCandidateIteration(iter *CandidateIterationDecl) config.CandidateIterationConfig {
	if iter == nil {
		return config.CandidateIterationConfig{}
	}
	compiled := config.CandidateIterationConfig{
		Variable: iter.Variable,
		Source:   iter.Source,
	}
	for _, model := range iter.Models {
		if model.SystemPrompt != nil {
			c.addError(model.Pos, "FOR model %q: system_prompt options set the prompt of a ROUTE's MODEL; drop them here", model.Model)
		}
		ref := config.ModelRef{
			Model:    model.Model,
			LoRAName: model.LoRA,
			Weight:   model.Weight,
		}
		if model.Reasoning != nil {
			ref.UseReasoning = model.Reasoning
		}
		if model.Effort != "" {
			ref.ReasoningEffort = model.Effort
		}
		if model.Mode != "" {
			ref.ReasoningMode = model.Mode
		}
		if model.ReasoningDescription != "" {
			ref.ReasoningDescription = model.ReasoningDescription
		}
		compiled.Models = append(compiled.Models, ref)
	}
	for _, output := range iter.Outputs {
		compiled.Outputs = append(compiled.Outputs, config.CandidateIterationOutputConfig{
			Type:  output.Type,
			Value: output.Value,
		})
	}
	return compiled
}

func (c *Compiler) compileBoolExpr(expr BoolExpr) config.RuleCombination {
	switch e := expr.(type) {
	case *BoolAnd:
		// Flatten nested ANDs: (a AND b) AND c → AND(a, b, c)
		conditions := c.flattenBoolExpr(expr, func(ex BoolExpr) bool {
			_, ok := ex.(*BoolAnd)
			return ok
		}, func(ex BoolExpr) (BoolExpr, BoolExpr) {
			a := ex.(*BoolAnd)
			return a.Left, a.Right
		})
		return config.RuleCombination{
			Operator:   "AND",
			Conditions: conditions,
		}
	case *BoolOr:
		// Flatten nested ORs: (a OR b) OR c → OR(a, b, c)
		conditions := c.flattenBoolExpr(expr, func(ex BoolExpr) bool {
			_, ok := ex.(*BoolOr)
			return ok
		}, func(ex BoolExpr) (BoolExpr, BoolExpr) {
			o := ex.(*BoolOr)
			return o.Left, o.Right
		})
		return config.RuleCombination{
			Operator:   "OR",
			Conditions: conditions,
		}
	case *BoolNot:
		return config.RuleCombination{
			Operator: "NOT",
			Conditions: []config.RuleNode{
				c.compileBoolExpr(e.Expr),
			},
		}
	case *SignalRefExpr:
		return c.compileSignalRefExpr(e)
	default:
		c.addError(Position{}, "unknown bool expression type %T", expr)
		return config.RuleCombination{}
	}
}

func (c *Compiler) compileSignalRefExpr(
	expr *SignalRefExpr,
) config.RuleCombination {
	node := config.RuleCombination{
		Type: expr.SignalType,
		Name: expr.SignalName,
	}
	if label, ok := getStringField(expr.Fields, "label"); ok {
		node.Label = label
	}
	if onError, ok := getStringField(expr.Fields, "on_error"); ok {
		node.OnError = onError
	}
	if rawPredicate, ok := expr.Fields["predicate"].(ObjectValue); ok {
		payload, err := yaml.Marshal(fieldsToMap(rawPredicate.Fields))
		if err != nil {
			c.addError(expr.Pos, "failed to encode predicate: %v", err)
			return node
		}
		var predicate config.NumericPredicate
		if err := yaml.Unmarshal(payload, &predicate); err != nil {
			c.addError(expr.Pos, "failed to decode predicate: %v", err)
			return node
		}
		node.Predicate = &predicate
	}
	return node
}

func (c *Compiler) flattenBoolExpr(
	expr BoolExpr,
	isSameType func(BoolExpr) bool,
	getChildren func(BoolExpr) (BoolExpr, BoolExpr),
) []config.RuleNode {
	if isSameType(expr) {
		left, right := getChildren(expr)
		var result []config.RuleNode
		result = append(result, c.flattenBoolExpr(left, isSameType, getChildren)...)
		result = append(result, c.flattenBoolExpr(right, isSameType, getChildren)...)
		return result
	}
	return []config.RuleNode{c.compileBoolExpr(expr)}
}
