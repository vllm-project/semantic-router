package protocolcodec

import (
	"bytes"
	"encoding/json"
	"slices"
	"sort"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// noOpRequestValues are the values of request fields the Router cannot carry
// that ask for what a backend does without the field. A Chat or Responses
// request that sends one reaches the backend without it and reports it as
// dropped; any other value of the field is still refused.
var noOpRequestValues = map[string]struct {
	noOp   func(json.RawMessage) bool
	reason string
}{
	"service_tier": {
		func(value json.RawMessage) bool { return jsonStringIn(value, "auto", "default") },
		"the auto and default service tiers ask for the backend's standard processing",
	},
	"modalities": {
		func(value json.RawMessage) bool {
			var modalities []string
			return json.Unmarshal(value, &modalities) == nil && len(modalities) == 1 && modalities[0] == "text"
		},
		"text is the only output a backend returns without modalities",
	},
	"safety_identifier": {
		func(value json.RawMessage) bool { return jsonStringIn(value) },
		"an end-user identifier for the provider's abuse monitoring is not model input",
	},
	"background": {
		func(value json.RawMessage) bool { return bytes.Equal(bytes.TrimSpace(value), []byte("false")) },
		"background false asks for the synchronous response a backend returns without the field",
	},
	"top_logprobs": {
		jsonNumberIsZero,
		"zero top_logprobs asks for no log probabilities, which a backend returns without the field",
	},
}

// dropNoOpRequestFields clears each field whose value is a no-op and returns
// their names, sorted.
func dropNoOpRequestFields(fields map[string]*json.RawMessage) []string {
	var dropped []string
	for name, value := range fields {
		if rule, ok := noOpRequestValues[name]; ok && len(*value) > 0 && rule.noOp(*value) {
			*value = nil
			dropped = append(dropped, name)
		}
	}
	sort.Strings(dropped)
	return dropped
}

func appendNoOpFieldOmissions(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source llmprotocol.WireFormat, dropped []string) {
	for _, name := range dropped {
		appendProviderFieldOmission(diagnostics, policy, source, name, noOpRequestValues[name].reason)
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
	trimmed := bytes.TrimSpace(value)
	if len(trimmed) == 0 || (trimmed[0] != '-' && (trimmed[0] < '0' || trimmed[0] > '9')) {
		return false
	}
	var number json.Number
	if json.Unmarshal(trimmed, &number) != nil {
		return false
	}
	parsed, err := number.Float64()
	return err == nil && parsed == 0
}
