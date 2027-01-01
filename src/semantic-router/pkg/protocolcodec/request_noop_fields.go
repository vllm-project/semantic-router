package protocolcodec

import (
	"bytes"
	"encoding/json"
	"slices"
	"sort"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// noOpRequestValues are the values of request fields the Router cannot carry
// that ask for what a backend does without the field: its standard tier, a
// text answer, a synchronous response, no log probabilities. A Chat or
// Responses request that sends one reaches the backend without it, and nobody
// loses anything; any other value of the field is still refused.
var noOpRequestValues = map[string]func(json.RawMessage) bool{
	"service_tier": func(value json.RawMessage) bool { return jsonStringIn(value, "auto", "default") },
	"modalities": func(value json.RawMessage) bool {
		var modalities []string
		return json.Unmarshal(value, &modalities) == nil && len(modalities) == 1 && modalities[0] == "text"
	},
	"background":   func(value json.RawMessage) bool { return bytes.Equal(bytes.TrimSpace(value), []byte("false")) },
	"top_logprobs": jsonNumberIsZero,
	// No no-op: the provider doesn't get the identifier, which is reported
	// (appendDroppedRequestFields). The answer doesn't depend on it.
	safetyIdentifierField: func(value json.RawMessage) bool { return jsonStringIn(value) },
}

const safetyIdentifierField = "safety_identifier"

// dropNoOpRequestFields clears each field whose value is a no-op and returns
// their names, sorted.
func dropNoOpRequestFields(fields map[string]*json.RawMessage) []string {
	var dropped []string
	for name, value := range fields {
		if noOp, ok := noOpRequestValues[name]; ok && len(*value) > 0 && noOp(*value) {
			*value = nil
			dropped = append(dropped, name)
		}
	}
	sort.Strings(dropped)
	return dropped
}

// appendDroppedRequestFields reports the one of the fields
// dropNoOpRequestFields clears that the provider would have used.
func appendDroppedRequestFields(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source llmprotocol.WireFormat, dropped []string) {
	if slices.Contains(dropped, safetyIdentifierField) {
		appendProviderFieldOmission(diagnostics, policy, source, safetyIdentifierField,
			"an end-user identifier for the provider's abuse monitoring is not model input")
	}
}

// jsonStringIn reports whether value is a JSON string, one of allowed when
// any are given.
func jsonStringIn(value json.RawMessage, allowed ...string) bool {
	var text string
	return json.Unmarshal(value, &text) == nil && (len(allowed) == 0 || slices.Contains(allowed, text))
}

// jsonNumberIsZero reports whether value is the JSON number zero.
func jsonNumberIsZero(value json.RawMessage) bool {
	var number *float64
	return json.Unmarshal(value, &number) == nil && number != nil && *number == 0
}
