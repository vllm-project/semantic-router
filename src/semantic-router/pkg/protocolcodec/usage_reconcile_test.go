package protocolcodec

import (
	"encoding/json"
	"fmt"
	"slices"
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

// Some providers count what a model thought beside its output: xAI's total is that of
// the prompt, the completion and the reasoning. It is output for whoever reads the
// reply, since every other API's output has it. Counts that add up in no way get the
// reply through too, with a total of input and output and a diagnostic for
// x-vsr-warnings. Both on both APIs, whole and streamed.
func TestReasoningBesideTheOutputCountsAsOutput(t *testing.T) {
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		input, output, details := "prompt_tokens", "completion_tokens", "completion_tokens_details"
		if format == llmprotocol.OpenAIResponsesV1 {
			input, output, details = "input_tokens", "output_tokens", "output_tokens_details"
		}
		for total, want := range map[int]struct {
			counts   string // output, its reasoning, the rest of it, total
			reported bool
		}{42: {"32 30 2 42", false}, 50: {"2 - - 12", true}} {
			for _, streaming := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s, a total of %d, streamed %t", format, total, streaming), func(t *testing.T) {
					body := usageFixture(t, format, streaming, map[string]any{input: 10, output: 2, details: map[string]any{"reasoning_tokens": 30}, "total_tokens": total})
					engine := NewBuiltinEngine()
					var response llmprotocol.Response
					var diagnostics llmprotocol.Diagnostics
					var err error
					if streaming {
						response, diagnostics, err = engine.DecodeResponseStream(format, body, llmprotocol.StreamContext{Context: t.Context(), PublicModel: "public-model"})
					} else {
						response, _, diagnostics, err = engine.DecodeResponse(format, body)
					}
					if err != nil {
						t.Fatalf("the reply fails over its usage: %v", err)
					}
					var counts []string
					for _, count := range []llmprotocol.TokenCount{response.Usage.OutputTotal, response.Usage.OutputReasoning, response.Usage.OutputOther, response.Usage.Total} {
						if count.Value == nil {
							counts = append(counts, "-")
							continue
						}
						counts = append(counts, fmt.Sprint(*count.Value))
					}
					if got := strings.Join(counts, " "); got != want.counts {
						t.Errorf("output, reasoning, other, total = %s, want %s", got, want.counts)
					}
					reported := slices.ContainsFunc(diagnostics, func(d llmprotocol.Diagnostic) bool {
						return d.Field == "usage.total" && d.Action == llmprotocol.DiagnosticApproximated
					})
					if reported != want.reported {
						t.Errorf("a diagnostic says that the total was derived: %t, want %t: %+v", reported, want.reported, diagnostics)
					}
				})
			}
		}
	}
}

// What a Messages client is told of a reply of Grok's.
func TestAMessagesClientIsToldWhatGrokThought(t *testing.T) {
	usage := map[string]any{"prompt_tokens": 34, "completion_tokens": 8, "total_tokens": 266, "completion_tokens_details": map[string]any{"reasoning_tokens": 224}}
	translated, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, usageFixture(t, llmprotocol.OpenAIChatV1, false, usage), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"output_tokens":232`, `"thinking_tokens":224`} {
		if !strings.Contains(string(translated.Body), want) {
			t.Errorf("no %s in %s", want, translated.Body)
		}
	}
}
