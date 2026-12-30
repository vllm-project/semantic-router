package dsl

import (
	"fmt"
	"reflect"
	"slices"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func (d *decompiler) decompileCandidateIteration(iter config.CandidateIterationConfig) {
	source := iter.Source
	if source == "models" {
		source = decompileCandidateIterationModelSource(iter.Models)
	}
	d.write("  FOR %s IN %s {\n", sanitizeName(iter.Variable), source)
	for _, output := range iter.Outputs {
		if output.Type == "model" {
			d.write("    MODEL %s\n", sanitizeName(output.Value))
		}
	}
	d.write("  }\n")
}

func decompileCandidateIterationModelSource(models []config.ModelRef) string {
	if len(models) == 0 {
		return "[]"
	}
	var sb strings.Builder
	sb.WriteString("[")
	for i, model := range models {
		if i > 0 {
			sb.WriteString(", ")
		}
		sb.WriteString(strconv.Quote(model.Model))
		opts := candidateIterationModelRefOptions(&model)
		if opts != "" {
			sb.WriteString(" (")
			sb.WriteString(opts)
			sb.WriteString(")")
		}
	}
	sb.WriteString("]")
	return sb.String()
}

func candidateIterationModelRefOptions(model *config.ModelRef) string {
	var opts []string
	if model.UseReasoning != nil {
		opts = append(opts, fmt.Sprintf("reasoning = %t", *model.UseReasoning))
	}
	if model.ReasoningEffort != "" {
		opts = append(opts, fmt.Sprintf("effort = %q", model.ReasoningEffort))
	}
	if model.ReasoningMode != "" {
		opts = append(opts, fmt.Sprintf("mode = %q", model.ReasoningMode))
	}
	if model.ReasoningDescription != "" {
		opts = append(opts, fmt.Sprintf("reasoning_description = %q", model.ReasoningDescription))
	}
	if model.LoRAName != "" {
		opts = append(opts, fmt.Sprintf("lora = %q", model.LoRAName))
	}
	if model.Weight != 0 {
		opts = append(opts, fmt.Sprintf("weight = %s", strconv.FormatFloat(model.Weight, 'f', -1, 64)))
	}
	return strings.Join(opts, ", ")
}

func candidateIterationsCoverModelRefs(dec config.Decision) bool {
	// The MODEL omission optimization is only proven for one explicit-model
	// iteration that emits MODEL <iterator>. Multiple iterations require a
	// merge/order/dedup contract before they can safely cover ModelRefs.
	if len(dec.CandidateIterations) != 1 {
		return false
	}
	iter := dec.CandidateIterations[0]
	if iter.Source != "models" || !iterEmitsVariable(iter) {
		return false
	}
	if len(dec.ModelRefs) != len(iter.Models) {
		return false
	}
	// Without the MODEL line the iteration alone makes the modelRefs, so compare
	// them with what the compiler makes of it: each model once, without a rung.
	rebuilt := new(Compiler).compileRoute(&RouteDecl{
		CandidateIterations: []*CandidateIterationDecl{candidateIterationConfigToDecl(iter)},
	})
	return slices.EqualFunc(dec.ModelRefs, rebuilt.ModelRefs, equivalentModelRefs)
}

// equivalentModelRefs compares two modelRefs as the loader reads them: an
// omitted use_reasoning is false.
func equivalentModelRefs(a, b config.ModelRef) bool {
	disabled := false
	if a.UseReasoning == nil {
		a.UseReasoning = &disabled
	}
	if b.UseReasoning == nil {
		b.UseReasoning = &disabled
	}
	return reflect.DeepEqual(a, b)
}

func decompileRuleNode(node *config.RuleCombination) string {
	if node == nil {
		return ""
	}

	// Leaf node — signal reference
	if node.Type != "" {
		return decompileRuleLeaf(node)
	}

	switch normalizedRuleOperator(node.Operator) {
	case "AND":
		// Flatten nested ANDs into a flat list: a AND b AND c
		parts := flattenRuleNode(node, "AND")
		return strings.Join(parts, " AND ")
	case "OR":
		// Flatten nested ORs into a flat list: (a OR b OR c)
		parts := flattenRuleNode(node, "OR")
		if len(parts) == 1 {
			return parts[0]
		}
		return "(" + strings.Join(parts, " OR ") + ")"
	case "NOT":
		if len(node.Conditions) == 1 {
			child := &node.Conditions[0]
			inner := decompileRuleNode(child)
			// AND is emitted without parentheses, but NOT must bind to the
			// entire conjunction. OR already supplies its own parentheses.
			if child.Type == "" && normalizedRuleOperator(child.Operator) == "AND" {
				inner = "(" + inner + ")"
			}
			return "NOT " + inner
		}
	}

	return decompileRuleFallback(node)
}

func decompileRuleLeaf(node *config.RuleCombination) string {
	arguments := []string{fmt.Sprintf("%q", node.Name)}
	if node.Label != "" {
		arguments = append(arguments, fmt.Sprintf("label: %q", node.Label))
	}
	if node.Predicate != nil {
		arguments = append(
			arguments,
			"predicate: "+formatPluginConfigValue(
				numericPredicateToMap(node.Predicate),
			),
		)
	}
	if node.OnError != "" {
		arguments = append(arguments, fmt.Sprintf("on_error: %q", node.OnError))
	}
	return fmt.Sprintf("%s(%s)", node.Type, strings.Join(arguments, ", "))
}

func decompileRuleFallback(node *config.RuleCombination) string {
	parts := make([]string, 0, len(node.Conditions))
	for _, c := range node.Conditions {
		parts = append(parts, decompileRuleNode(&c))
	}
	if node.Operator != "" {
		return strings.Join(parts, " "+node.Operator+" ")
	}
	return strings.Join(parts, " AND ")
}

func flattenRuleNode(node *config.RuleCombination, op string) []string {
	if normalizedRuleOperator(node.Operator) == op {
		var parts []string
		for i := range node.Conditions {
			parts = append(parts, flattenRuleNode(&node.Conditions[i], op)...)
		}
		return parts
	}
	return []string{decompileRuleNode(node)}
}

func (d *decompiler) decompileAlgorithmFields(algo *config.AlgorithmConfig) string {
	if algo == nil {
		return ""
	}
	fields := d.algorithmToFields(algo)
	if len(fields) == 0 {
		return ""
	}

	var sb strings.Builder
	for _, key := range sortedKeys(fields) {
		fmt.Fprintf(&sb, "    %s: %s\n", key, formatDSLFieldValue(fields[key]))
	}
	return sb.String()
}

func formatDSLFieldValue(value Value) string {
	return formatPluginConfigValue(dslFieldValueFromValue(value).asInterface())
}

func (d *decompiler) decompileDecisions() {
	for _, dec := range d.cfg.Decisions {
		d.decompileDecision(dec)
	}
}

func (d *decompiler) decompileDecision(dec config.Decision) {
	d.writeDecisionHeader(dec)
	d.write("  PRIORITY %d\n", dec.Priority)
	if dec.Tier != 0 {
		d.write("  TIER %d\n", dec.Tier)
	}
	if ruleExpr := decompileRuleNode(&dec.Rules); ruleExpr != "" {
		d.write("  WHEN %s\n", ruleExpr)
	}
	if dec.Action != nil {
		d.write("  ACTION %s %q\n", dec.Action.Type, dec.Action.Destination)
	}
	d.writeDecisionModels(dec)
	for _, iter := range dec.CandidateIterations {
		d.decompileCandidateIteration(iter)
	}
	d.writeDecisionAlgorithm(dec)
	d.writeDecisionPlugins(dec)
	d.decompileRetention(dec.Retention)
	d.decompileOutput(dec.Output)
	d.write("}\n\n")
}

func (d *decompiler) writeDecisionHeader(dec config.Decision) {
	var options []string
	if dec.Description != "" {
		options = append(options, fmt.Sprintf("description = %q", dec.Description))
	}
	if dec.Rules.OnUnknown != "" {
		options = append(options, fmt.Sprintf("on_unknown = %q", dec.Rules.OnUnknown))
	}
	if len(options) > 0 {
		d.write("ROUTE %s (%s) {\n", quoteName(dec.Name), strings.Join(options, ", "))
		return
	}
	d.write("ROUTE %s {\n", quoteName(dec.Name))
}

func (d *decompiler) writeDecisionModels(dec config.Decision) {
	if len(dec.ModelRefs) == 0 || candidateIterationsCoverModelRefs(dec) {
		return
	}
	d.write("  MODEL ")
	for i, mr := range dec.ModelRefs {
		if i > 0 {
			d.write(",\n        ")
		}
		d.write("%q", mr.Model)
		if opts := modelRefOptions(&mr, d.cfg.ModelConfig); opts != "" {
			d.write(" (%s)", opts)
		}
	}
	d.write("\n")
}

func (d *decompiler) writeDecisionAlgorithm(dec config.Decision) {
	if dec.Algorithm == nil || dec.Algorithm.Type == "" {
		return
	}
	d.write("  ALGORITHM %s", dec.Algorithm.Type)
	if algoFields := d.decompileAlgorithmFields(dec.Algorithm); algoFields != "" {
		d.write(" {\n%s  }\n", algoFields)
		return
	}
	d.write("\n")
}

func (d *decompiler) writeDecisionPlugins(dec config.Decision) {
	for _, p := range dec.DeclaredPlugins() {
		pluginType := config.NormalizeDecisionPluginType(p.Type)
		pluginFields := decompilePluginConfig(&p)
		if pluginFields != "" {
			d.write("  PLUGIN %s {\n%s  }\n", sanitizeName(pluginType), pluginFields)
			continue
		}
		d.write("  PLUGIN %s\n", sanitizeName(pluginType))
	}
}
