package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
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

func runStreamEngineFixture(
	t *testing.T,
	source, target llmprotocol.WireFormat,
	payload []byte,
	includeUsage bool,
) (string, llmprotocol.Usage, llmprotocol.Diagnostics) {
	t.Helper()
	stream, err := NewBuiltinEngine().NewStream(source, target, llmprotocol.StreamContext{
		Context:     t.Context(),
		PublicModel: "public-model",
		Options:     llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
	})
	if err != nil {
		t.Fatalf("NewStream(%s -> %s): %v", source, target, err)
	}
	frames, events, diagnostics, err := stream.Push(payload)
	if err != nil {
		t.Fatalf("Push(%s -> %s): %v", source, target, err)
	}
	finalFrames, finalEvents, finalDiagnostics, err := stream.Finalize(nil)
	if err != nil {
		t.Fatalf("Finalize(%s -> %s): %v", source, target, err)
	}
	var wire bytes.Buffer
	for _, frame := range frames {
		wire.Write(frame)
	}
	for _, frame := range finalFrames {
		wire.Write(frame)
	}
	events = append(events, finalEvents...)
	diagnostics = append(diagnostics, finalDiagnostics...)
	var terminalUsage llmprotocol.Usage
	for _, event := range events {
		if event.Type == llmprotocol.EventResponseCompleted && event.Usage != nil {
			terminalUsage = *event.Usage
		}
	}
	return wire.String(), terminalUsage, diagnostics
}

func countApproximatedDiagnostic(diagnostics llmprotocol.Diagnostics, field string) int {
	count := 0
	for _, d := range diagnostics {
		if d.Field == field && d.Action == llmprotocol.DiagnosticApproximated {
			count++
		}
	}
	return count
}

func TestStreamEngineReconcilesUsageTotals(t *testing.T) {
	formats := []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1}
	for _, source := range formats {
		input, output, details := "prompt_tokens", "completion_tokens", "completion_tokens_details"
		if source == llmprotocol.OpenAIResponsesV1 {
			input, output, details = "input_tokens", "output_tokens", "output_tokens_details"
		}
		for _, target := range formats {
			t.Run(fmt.Sprintf("%s_to_%s_inconsistent", source, target), func(t *testing.T) {
				body := usageFixture(t, source, true, map[string]any{
					input: 10, output: 2, details: map[string]any{"reasoning_tokens": 30}, "total_tokens": 50,
				})
				wire, usage, diagnostics := runStreamEngineFixture(t, source, target, body, true)
				if usage.Total.Value == nil || *usage.Total.Value != 12 || usage.Total.Provenance != llmprotocol.UsageDerived {
					t.Fatalf("terminal Total = %+v, want 12 (derived)", usage.Total)
				}
				if !strings.Contains(wire, `"total_tokens":12`) || strings.Contains(wire, `"total_tokens":50`) {
					t.Fatalf("wire did not carry reconciled total_tokens=12: %s", wire)
				}
				if got := countApproximatedDiagnostic(diagnostics, "usage.total"); got != 1 {
					t.Fatalf("usage.total approximated count = %d, want 1: %+v", got, diagnostics)
				}
			})
			t.Run(fmt.Sprintf("%s_to_%s_grok_consistent", source, target), func(t *testing.T) {
				body := usageFixture(t, source, true, map[string]any{
					input: 10, output: 2, details: map[string]any{"reasoning_tokens": 30}, "total_tokens": 42,
				})
				wire, usage, diagnostics := runStreamEngineFixture(t, source, target, body, true)
				if usage.OutputTotal.Value == nil || *usage.OutputTotal.Value != 32 || usage.OutputTotal.Provenance != llmprotocol.UsageAuthoritative {
					t.Fatalf("terminal OutputTotal = %+v, want 32 (authoritative)", usage.OutputTotal)
				}
				if usage.Total.Value == nil || *usage.Total.Value != 42 || usage.Total.Provenance != llmprotocol.UsageAuthoritative {
					t.Fatalf("terminal Total = %+v, want 42 (authoritative)", usage.Total)
				}
				if !strings.Contains(wire, `"total_tokens":42`) {
					t.Fatalf("wire missing total_tokens=42: %s", wire)
				}
				if got := countApproximatedDiagnostic(diagnostics, "usage.total"); got != 0 {
					t.Fatalf("unexpected usage.total diagnostic: %+v", diagnostics)
				}
			})
		}
	}
}

func TestStreamEngineReconcilesChatWithoutIncludeUsage(t *testing.T) {
	body := usageFixture(t, llmprotocol.OpenAIChatV1, true, map[string]any{
		"prompt_tokens": 10, "completion_tokens": 2,
		"completion_tokens_details": map[string]any{"reasoning_tokens": 30},
		"total_tokens":              50,
	})
	_, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, false)
	if usage.Total.Value == nil || *usage.Total.Value != 12 || usage.Total.Provenance != llmprotocol.UsageDerived {
		t.Fatalf("terminal Total = %+v, want 12 (derived)", usage.Total)
	}
	if got := countApproximatedDiagnostic(diagnostics, "usage.total"); got != 1 {
		t.Fatalf("usage.total approximated count = %d, want 1: %+v", got, diagnostics)
	}
}

func TestStreamEngineReconcilesAnthropicThinkingExceedingOutput(t *testing.T) {
	targetExpectations := []struct {
		target llmprotocol.WireFormat
		wants  []string
	}{
		{llmprotocol.OpenAIChatV1, []string{`"completion_tokens":9`, `"total_tokens":19`, `"reasoning_tokens":9`}},
		{llmprotocol.OpenAIResponsesV1, []string{`"output_tokens":9`, `"total_tokens":19`, `"reasoning_tokens":9`}},
		{llmprotocol.AnthropicMessagesV1, []string{`"output_tokens":9`, `"thinking_tokens":9`}},
	}
	for _, startOutput := range []int{0, 1} {
		payload := []byte(fmt.Sprintf(
			"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":%d}}}\n\n"+
				"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n"+
				"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"ok\"}}\n\n"+
				"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n"+
				"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":5,\"output_tokens_details\":{\"thinking_tokens\":9}}}\n\n"+
				"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
			startOutput,
		))
		for _, tc := range targetExpectations {
			t.Run(fmt.Sprintf("start_%d_to_%s", startOutput, tc.target), func(t *testing.T) {
				wire, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.AnthropicMessagesV1, tc.target, payload, true)
				if usage.OutputTotal.Value == nil || *usage.OutputTotal.Value != 9 || usage.OutputTotal.Provenance != llmprotocol.UsageDerived {
					t.Fatalf("terminal OutputTotal = %+v, want 9 (derived)", usage.OutputTotal)
				}
				if usage.Total.Value == nil || *usage.Total.Value != 19 || usage.Total.Provenance != llmprotocol.UsageDerived {
					t.Fatalf("terminal Total = %+v, want 19 (derived)", usage.Total)
				}
				for _, want := range tc.wants {
					if !strings.Contains(wire, want) {
						t.Fatalf("wire missing %s: %s", want, wire)
					}
				}
				if got := countApproximatedDiagnostic(diagnostics, "usage.output_total"); got != 1 {
					t.Fatalf("usage.output_total approximated count = %d, want 1: %+v", got, diagnostics)
				}
				if got := countApproximatedDiagnostic(diagnostics, "usage.total"); got != 1 {
					t.Fatalf("usage.total approximated count = %d, want 1: %+v", got, diagnostics)
				}
			})
		}
	}
}

func TestStreamEngineReconcilesInconsistentFinalUsageAfterConsistentIntermediate(t *testing.T) {
	payload := []byte(
		"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1,\"total_tokens\":11}}\n\n" +
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":50,\"completion_tokens_details\":{\"reasoning_tokens\":30}}}\n\n" +
			"data: [DONE]\n\n",
	)
	wire, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, payload, true)
	if usage.Total.Value == nil || *usage.Total.Value != 12 || usage.Total.Provenance != llmprotocol.UsageDerived {
		t.Fatalf("terminal Total = %+v, want 12 (derived)", usage.Total)
	}
	if !strings.Contains(wire, `"total_tokens":12`) || strings.Contains(wire, `"total_tokens":50`) {
		t.Fatalf("wire did not carry reconciled total_tokens=12: %s", wire)
	}
	if got := countApproximatedDiagnostic(diagnostics, "usage.total"); got != 1 {
		t.Fatalf("usage.total approximated count = %d, want 1: %+v", got, diagnostics)
	}
}

func TestStreamStateReconcileDerivedTotalGuardrails(t *testing.T) {
	assertCode := func(t *testing.T, err error, wantCode string) {
		t.Helper()
		var protocolErr *llmprotocol.ProtocolError
		if !errors.As(err, &protocolErr) || protocolErr.Code != wantCode {
			t.Fatalf("error = %v, want protocol error code %q", err, wantCode)
		}
	}

	t.Run("rejects decreasing derived total with unchanged parts", func(t *testing.T) {
		state := newTestStreamState()
		startTestStream(t, state)
		in, out, firstTotal, derivedTotal := int64(10), int64(2), int64(50), int64(12)
		first := llmprotocol.Usage{
			State:         llmprotocol.UsageAvailable,
			InputUncached: llmprotocol.TokenCount{Value: &in, Provenance: llmprotocol.UsageAuthoritative},
			InputTotal:    llmprotocol.TokenCount{Value: &in, Provenance: llmprotocol.UsageAuthoritative},
			OutputOther:   llmprotocol.TokenCount{Value: &out, Provenance: llmprotocol.UsageAuthoritative},
			OutputTotal:   llmprotocol.TokenCount{Value: &out, Provenance: llmprotocol.UsageAuthoritative},
			Total:         llmprotocol.TokenCount{Value: &firstTotal, Provenance: llmprotocol.UsageAuthoritative},
		}
		if _, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &first}); err != nil {
			t.Fatal(err)
		}
		decreased := first
		decreased.Total = llmprotocol.TokenCount{Value: &derivedTotal, Provenance: llmprotocol.UsageDerived}
		_, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &decreased})
		assertCode(t, err, "usage_decreased")
	})

	t.Run("rejects non-decreasing mismatched derived total", func(t *testing.T) {
		state := newTestStreamState()
		startTestStream(t, state)
		first := availableStreamUsage(10, 10) // total = 20 authoritative
		if _, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &first}); err != nil {
			t.Fatal(err)
		}
		mismatchedTotal := int64(25)
		mismatched := first
		mismatched.Total = llmprotocol.TokenCount{Value: &mismatchedTotal, Provenance: llmprotocol.UsageDerived}
		_, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &mismatched})
		assertCode(t, err, "usage_evidence_decreased")
	})
}

func TestStreamTotalsOnlyGrowthAfterBreakdownDoesNotPullDownTotals(t *testing.T) {
	t.Run("consistent totals-only growth clears stale breakdown on StreamEngine and DecodeResponseStream", func(t *testing.T) {
		payload := []byte(
			"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":1}}}\n\n" +
				"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":30}}\n\n" +
				"data: [DONE]\n\n",
		)
		wire, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, payload, true)
		if usage.OutputTotal.Value == nil || *usage.OutputTotal.Value != 10 || usage.OutputTotal.Provenance != llmprotocol.UsageAuthoritative {
			t.Fatalf("StreamEngine OutputTotal = %+v, want 10 (authoritative)", usage.OutputTotal)
		}
		if usage.Total.Value == nil || *usage.Total.Value != 30 || usage.Total.Provenance != llmprotocol.UsageAuthoritative {
			t.Fatalf("StreamEngine Total = %+v, want 30 (authoritative)", usage.Total)
		}
		if usage.OutputReasoning.Value != nil || usage.OutputOther.Value != nil {
			t.Fatalf("stale breakdown was retained: reasoning=%+v other=%+v", usage.OutputReasoning, usage.OutputOther)
		}
		if !strings.Contains(wire, `"completion_tokens":10`) || !strings.Contains(wire, `"total_tokens":30`) || strings.Contains(wire, `"reasoning_tokens":1`) {
			t.Fatalf("wire did not carry updated totals without stale reasoning: %s", wire)
		}
		if countApproximatedDiagnostic(diagnostics, "usage.output_total") != 0 || countApproximatedDiagnostic(diagnostics, "usage.total") != 0 {
			t.Fatalf("unexpected reconciliation diagnostics: %+v", diagnostics)
		}

		decoded, decodedDiags, err := NewBuiltinEngine().DecodeResponseStream(
			llmprotocol.OpenAIChatV1, payload, llmprotocol.StreamContext{Context: t.Context(), PublicModel: "public-model"},
		)
		if err != nil {
			t.Fatalf("DecodeResponseStream: %v", err)
		}
		if decoded.Usage.OutputTotal.Value == nil || *decoded.Usage.OutputTotal.Value != 10 ||
			decoded.Usage.Total.Value == nil || *decoded.Usage.Total.Value != 30 {
			t.Fatalf("DecodeResponseStream usage = %+v, want output=10 total=30", decoded.Usage)
		}
		if countApproximatedDiagnostic(decodedDiags, "usage.output_total") != 0 || countApproximatedDiagnostic(decodedDiags, "usage.total") != 0 {
			t.Fatalf("DecodeResponseStream unexpected diagnostics: %+v", decodedDiags)
		}
	})

	t.Run("totals-only growth with inconsistent total reconciles total without pulling output down", func(t *testing.T) {
		payload := []byte(
			"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":1}}}\n\n" +
				"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_2\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":50}}\n\n" +
				"data: [DONE]\n\n",
		)
		wire, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, payload, true)
		if usage.OutputTotal.Value == nil || *usage.OutputTotal.Value != 10 || usage.OutputTotal.Provenance != llmprotocol.UsageAuthoritative {
			t.Fatalf("OutputTotal = %+v, want 10 (authoritative)", usage.OutputTotal)
		}
		if usage.Total.Value == nil || *usage.Total.Value != 30 || usage.Total.Provenance != llmprotocol.UsageDerived {
			t.Fatalf("Total = %+v, want 30 (derived)", usage.Total)
		}
		if !strings.Contains(wire, `"completion_tokens":10`) || !strings.Contains(wire, `"total_tokens":30`) {
			t.Fatalf("wire did not carry output=10 total=30: %s", wire)
		}
		if countApproximatedDiagnostic(diagnostics, "usage.output_total") != 0 || countApproximatedDiagnostic(diagnostics, "usage.total") != 1 {
			t.Fatalf("diagnostics = %+v, want only usage.total approximated once", diagnostics)
		}
	})

	t.Run("rejects decreasing output other count across omitted totals-only chunk", func(t *testing.T) {
		payload := []byte(
			"data: {\"id\":\"chatcmpl_3\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_3\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":1}}}\n\n" +
				"data: {\"id\":\"chatcmpl_3\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":30}}\n\n" +
				"data: {\"id\":\"chatcmpl_3\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_3\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":12,\"total_tokens\":32,\"completion_tokens_details\":{\"reasoning_tokens\":10}}}\n\n" +
				"data: [DONE]\n\n",
		)
		includeUsage := true
		stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
			Context:     t.Context(),
			PublicModel: "public-model",
			Options:     llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
		})
		if err != nil {
			t.Fatalf("NewStream: %v", err)
		}
		_, _, _, err = stream.Push(payload)
		var protocolErr *llmprotocol.ProtocolError
		if !errors.As(err, &protocolErr) || protocolErr.Code != "usage_decreased" {
			t.Fatalf("Push error = %v, want protocol error code %q", err, "usage_decreased")
		}
	})

	t.Run("grok breakdown followed by larger totals-only chunk clears stale breakdown", func(t *testing.T) {
		payload := []byte(
			"data: {\"id\":\"chatcmpl_4\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_4\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":42,\"completion_tokens_details\":{\"reasoning_tokens\":30}}}\n\n" +
				"data: {\"id\":\"chatcmpl_4\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_4\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":40,\"total_tokens\":50}}\n\n" +
				"data: [DONE]\n\n",
		)
		_, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, payload, true)
		if usage.OutputTotal.Value == nil || *usage.OutputTotal.Value != 40 || usage.OutputTotal.Provenance != llmprotocol.UsageAuthoritative {
			t.Fatalf("OutputTotal = %+v, want 40 (authoritative)", usage.OutputTotal)
		}
		if usage.Total.Value == nil || *usage.Total.Value != 50 || usage.Total.Provenance != llmprotocol.UsageAuthoritative {
			t.Fatalf("Total = %+v, want 50 (authoritative)", usage.Total)
		}
		if usage.OutputReasoning.Value != nil || usage.OutputOther.Value != nil {
			t.Fatalf("stale Grok breakdown retained: reasoning=%+v other=%+v", usage.OutputReasoning, usage.OutputOther)
		}
		if len(diagnostics) != 0 {
			t.Fatalf("unexpected diagnostics: %+v", diagnostics)
		}
	})

	t.Run("excess breakdown followed by totals-only growth stays monotonic", func(t *testing.T) {
		state := newTestStreamState()
		startTestStream(t, state)
		in, out1, reason, other, out2, out3 := int64(10), int64(5), int64(9), int64(0), int64(6), int64(12)
		first := llmprotocol.Usage{
			State:           llmprotocol.UsageAvailable,
			InputTotal:      llmprotocol.TokenCount{Value: &in, Provenance: llmprotocol.UsageAuthoritative},
			OutputReasoning: llmprotocol.TokenCount{Value: &reason, Provenance: llmprotocol.UsageAuthoritative},
			OutputOther:     llmprotocol.TokenCount{Value: &other, Provenance: llmprotocol.UsageAuthoritative},
			OutputTotal:     llmprotocol.TokenCount{Value: &out1, Provenance: llmprotocol.UsageAuthoritative},
		}
		ev1, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &first})
		if err != nil {
			t.Fatal(err)
		}
		// Smaller totals-only update (6 < 9) keeps the excess breakdown intact.
		second := llmprotocol.Usage{
			State:       llmprotocol.UsageAvailable,
			OutputTotal: llmprotocol.TokenCount{Value: &out2, Provenance: llmprotocol.UsageAuthoritative},
		}
		ev2, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &second})
		if err != nil {
			t.Fatal(err)
		}
		u1, u2 := *ev1.Usage, *ev2.Usage
		llmprotocol.ReconcileUsageTotals(&u1)
		llmprotocol.ReconcileUsageTotals(&u2)
		if *u1.OutputTotal.Value != 9 || *u2.OutputTotal.Value != 9 {
			t.Fatalf("reconciled outputs = %d, %d; want 9, 9", *u1.OutputTotal.Value, *u2.OutputTotal.Value)
		}
		// Larger totals-only update (12 > 9) clears stale breakdown and keeps 12 authoritative.
		third := llmprotocol.Usage{
			State:       llmprotocol.UsageAvailable,
			OutputTotal: llmprotocol.TokenCount{Value: &out3, Provenance: llmprotocol.UsageAuthoritative},
		}
		ev3, err := state.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &third})
		if err != nil {
			t.Fatal(err)
		}
		if ev3.Usage.OutputReasoning.Value != nil || ev3.Usage.OutputOther.Value != nil {
			t.Fatalf("stale excess breakdown retained after growth to 12: %+v", ev3.Usage)
		}
		u3 := *ev3.Usage
		if diags := llmprotocol.ReconcileUsageTotals(&u3); len(diags) != 0 {
			t.Fatalf("unexpected diagnostics after growth to 12: %+v", diags)
		}
		if *u3.OutputTotal.Value != 12 || u3.OutputTotal.Provenance != llmprotocol.UsageAuthoritative {
			t.Fatalf("OutputTotal = %+v, want 12 (authoritative)", u3.OutputTotal)
		}
	})

	t.Run("rejects decreasing reasoning count across omitted totals-only chunk", func(t *testing.T) {
		payload := []byte(
			"data: {\"id\":\"chatcmpl_5\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_5\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":3}}}\n\n" +
				"data: {\"id\":\"chatcmpl_5\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":30}}\n\n" +
				"data: {\"id\":\"chatcmpl_5\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_5\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":12,\"total_tokens\":32,\"completion_tokens_details\":{\"reasoning_tokens\":1}}}\n\n" +
				"data: [DONE]\n\n",
		)
		includeUsage := true
		stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
			Context:     t.Context(),
			PublicModel: "public-model",
			Options:     llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
		})
		if err != nil {
			t.Fatalf("NewStream: %v", err)
		}
		_, _, _, err = stream.Push(payload)
		var protocolErr *llmprotocol.ProtocolError
		if !errors.As(err, &protocolErr) || protocolErr.Code != "usage_decreased" {
			t.Fatalf("Push error = %v, want protocol error code %q", err, "usage_decreased")
		}
	})

	t.Run("accepts non-decreasing reasoning count across omitted totals-only chunk", func(t *testing.T) {
		payload := []byte(
			"data: {\"id\":\"chatcmpl_6\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n" +
				"data: {\"id\":\"chatcmpl_6\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"completion_tokens_details\":{\"reasoning_tokens\":3}}}\n\n" +
				"data: {\"id\":\"chatcmpl_6\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":10,\"total_tokens\":30}}\n\n" +
				"data: {\"id\":\"chatcmpl_6\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
				"data: {\"id\":\"chatcmpl_6\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":12,\"total_tokens\":32,\"completion_tokens_details\":{\"reasoning_tokens\":5}}}\n\n" +
				"data: [DONE]\n\n",
		)
		_, usage, diagnostics := runStreamEngineFixture(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, payload, true)
		if usage.OutputTotal.Value == nil || *usage.OutputTotal.Value != 12 ||
			usage.OutputReasoning.Value == nil || *usage.OutputReasoning.Value != 5 ||
			usage.OutputOther.Value == nil || *usage.OutputOther.Value != 7 {
			t.Fatalf("usage = %+v, want output=12 reasoning=5 other=7", usage)
		}
		if len(diagnostics) != 0 {
			t.Fatalf("unexpected diagnostics: %+v", diagnostics)
		}
	})
}
