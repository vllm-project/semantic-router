package dsl

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func numericPredicateObject(predicate *config.NumericPredicate) ObjectValue {
	fields := make(map[string]Value)
	if predicate.GT != nil {
		fields["gt"] = FloatValue{V: *predicate.GT}
	}
	if predicate.GTE != nil {
		fields["gte"] = FloatValue{V: *predicate.GTE}
	}
	if predicate.LT != nil {
		fields["lt"] = FloatValue{V: *predicate.LT}
	}
	if predicate.LTE != nil {
		fields["lte"] = FloatValue{V: *predicate.LTE}
	}
	return ObjectValue{Fields: fields}
}

func conversationFeatureValue(feature config.ConversationFeature) ObjectValue {
	fields := map[string]Value{
		"type":   StringValue{V: feature.Type},
		"source": conversationSourceValue(feature.Source),
	}
	return ObjectValue{Fields: fields}
}

func conversationSourceValue(source config.ConversationSource) ObjectValue {
	fields := map[string]Value{
		"type": StringValue{V: source.Type},
	}
	if source.Role != "" {
		fields["role"] = StringValue{V: source.Role}
	}
	if len(source.Tools) > 0 {
		fields["tools"] = stringsToArray(source.Tools)
	}
	if len(source.Calls) > 0 {
		calls := make([]Value, 0, len(source.Calls))
		for _, call := range source.Calls {
			calls = append(calls, ObjectValue{Fields: toolCallMatchFields(call)})
		}
		fields["calls"] = ArrayValue{Items: calls}
	}
	if source.Match != "" {
		fields["match"] = StringValue{V: source.Match}
	}
	return ObjectValue{Fields: fields}
}

func toolCallMatchFields(call config.ToolCallMatch) map[string]Value {
	fields := map[string]Value{}
	if len(call.Tools) > 0 {
		fields["tools"] = stringsToArray(call.Tools)
	}
	if call.Argument != "" {
		fields["argument"] = StringValue{V: call.Argument}
	}
	if call.Pattern != "" {
		fields["pattern"] = StringValue{V: call.Pattern}
	}
	return fields
}

func conversationFeatureToMap(feature config.ConversationFeature) map[string]interface{} {
	return map[string]interface{}{
		"type":   feature.Type,
		"source": conversationSourceToMap(feature.Source),
	}
}

func conversationSourceToMap(source config.ConversationSource) map[string]interface{} {
	values := map[string]interface{}{
		"type": source.Type,
	}
	if source.Role != "" {
		values["role"] = source.Role
	}
	if len(source.Tools) > 0 {
		values["tools"] = source.Tools
	}
	if len(source.Calls) > 0 {
		calls := make([]interface{}, 0, len(source.Calls))
		for _, call := range source.Calls {
			entry := map[string]interface{}{}
			if len(call.Tools) > 0 {
				entry["tools"] = call.Tools
			}
			if call.Argument != "" {
				entry["argument"] = call.Argument
			}
			if call.Pattern != "" {
				entry["pattern"] = call.Pattern
			}
			calls = append(calls, entry)
		}
		values["calls"] = calls
	}
	if source.Match != "" {
		values["match"] = source.Match
	}
	return values
}

func numericPredicateToMap(predicate *config.NumericPredicate) map[string]interface{} {
	values := make(map[string]interface{})
	if predicate == nil {
		return values
	}
	if predicate.GT != nil {
		values["gt"] = *predicate.GT
	}
	if predicate.GTE != nil {
		values["gte"] = *predicate.GTE
	}
	if predicate.LT != nil {
		values["lt"] = *predicate.LT
	}
	if predicate.LTE != nil {
		values["lte"] = *predicate.LTE
	}
	return values
}

// formatDSLFloat writes a float in plain decimal notation. The DSL lexer reads
// only digits with an optional fraction, so %g's exponent form (1e-05) would
// decompile into DSL that Parse rejects.
func formatDSLFloat(value float64) string {
	return strconv.FormatFloat(value, 'f', -1, 64)
}

// formatDSLFloat32 is formatDSLFloat for a float32 field, at its own precision,
// so 0.00001 stays 0.00001 rather than its float64 widening.
func formatDSLFloat32(value float32) string {
	return strconv.FormatFloat(float64(value), 'f', -1, 32)
}

func formatProjectionScoreInputs(inputs []config.ProjectionScoreInput) string {
	parts := make([]string, 0, len(inputs))
	for _, input := range inputs {
		fields := []string{
			fmt.Sprintf("type: %q", input.Type),
			"weight: " + formatDSLFloat(input.Weight),
		}
		if input.Name != "" {
			fields = append(fields, fmt.Sprintf("name: %q", input.Name))
		}
		if input.ValueSource != "" {
			fields = append(fields, fmt.Sprintf("value_source: %q", input.ValueSource))
		}
		if input.Match != nil {
			fields = append(fields, "match: "+formatDSLFloat(*input.Match))
		}
		if input.Miss != 0 {
			fields = append(fields, "miss: "+formatDSLFloat(input.Miss))
		}
		parts = append(parts, "{ "+strings.Join(fields, ", ")+" }")
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

func formatProjectionMappingCalibration(calibration *config.ProjectionMappingCalibration) string {
	if calibration == nil {
		return "{}"
	}
	fields := make([]string, 0, 2)
	if calibration.Method != "" {
		fields = append(fields, fmt.Sprintf("method: %q", calibration.Method))
	}
	if calibration.Slope != 0 {
		fields = append(fields, "slope: "+formatDSLFloat(calibration.Slope))
	}
	return "{ " + strings.Join(fields, ", ") + " }"
}

func formatProjectionMappingOutputs(outputs []config.ProjectionMappingOutput) string {
	parts := make([]string, 0, len(outputs))
	for _, output := range outputs {
		fields := []string{fmt.Sprintf("name: %q", output.Name)}
		if output.GT != nil {
			fields = append(fields, "gt: "+formatDSLFloat(*output.GT))
		}
		if output.GTE != nil {
			fields = append(fields, "gte: "+formatDSLFloat(*output.GTE))
		}
		if output.LT != nil {
			fields = append(fields, "lt: "+formatDSLFloat(*output.LT))
		}
		if output.LTE != nil {
			fields = append(fields, "lte: "+formatDSLFloat(*output.LTE))
		}
		parts = append(parts, "{ "+strings.Join(fields, ", ")+" }")
	}
	return "[" + strings.Join(parts, ", ") + "]"
}
