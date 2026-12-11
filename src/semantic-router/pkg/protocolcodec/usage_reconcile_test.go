package protocolcodec

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// usageFixture is a reply of format whose usage is replaced by usage.
func usageFixture(t *testing.T, format llmprotocol.WireFormat, streaming bool, usage map[string]any) []byte {
	t.Helper()
	replace := func(raw []byte) []byte {
		var value map[string]any
		if err := json.Unmarshal(raw, &value); err != nil {
			t.Fatal(err)
		}
		resource := value
		if nested, ok := value["response"].(map[string]any); ok {
			resource = nested
		}
		if _, exists := resource["usage"]; exists {
			resource["usage"] = usage
		}
		encoded, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		return encoded
	}
	if !streaming {
		return replace(responseFixture(format))
	}
	lines := strings.Split(string(streamFixture(format)), "\n")
	for i, line := range lines {
		if strings.HasPrefix(line, "data: {") {
			lines[i] = "data: " + string(replace([]byte(strings.TrimPrefix(line, "data: "))))
		}
	}
	return []byte(strings.Join(lines, "\n"))
}

// A provider that counts its reasoning outside its output (some
// OpenAI-compatible endpoints report a total of prompt + completion +
// reasoning while the completion count excludes reasoning) gets its reply
// through, with the total derived from input and output and a diagnostic for
// x-vsr-warnings, buffered and streamed.
func TestAReplyWhoseUsageTotalsDisagreeIsNotFailed(t *testing.T) {
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		input, output, details := "prompt_tokens", "completion_tokens", "completion_tokens_details"
		if format == llmprotocol.OpenAIResponsesV1 {
			input, output, details = "input_tokens", "output_tokens", "output_tokens_details"
		}
		usage := map[string]any{input: 10, output: 2, details: map[string]any{"reasoning_tokens": 30}, "total_tokens": 42}
		for _, streaming := range []bool{false, true} {
			engine := NewBuiltinEngine()
			body := usageFixture(t, format, streaming, usage)
			var response llmprotocol.Response
			var diagnostics llmprotocol.Diagnostics
			var err error
			if streaming {
				response, diagnostics, err = engine.DecodeResponseStream(format, body, llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model"})
			} else {
				response, _, diagnostics, err = engine.DecodeResponse(format, body)
			}
			if err != nil {
				t.Fatalf("%s stream=%t: the reply fails over its usage totals: %v", format, streaming, err)
			}
			total := response.Usage.Total
			if total.Value == nil || *total.Value != 12 || total.Provenance != llmprotocol.UsageDerived {
				t.Fatalf("%s stream=%t: the total is input + output, derived: %+v", format, streaming, total)
			}
			found := false
			for _, d := range diagnostics {
				found = found || (d.Field == "usage.total" && d.Action == llmprotocol.DiagnosticApproximated)
			}
			if !found {
				t.Fatalf("%s stream=%t: a diagnostic says the totals were derived: %+v", format, streaming, diagnostics)
			}
		}
	}
}
