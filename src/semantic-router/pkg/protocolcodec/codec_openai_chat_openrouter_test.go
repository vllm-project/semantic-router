package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func openRouterFixture(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", "contracts", name))
	if err != nil {
		t.Fatal(err)
	}
	return body
}

func TestOpenRouterBufferedReplyTranslatesAcrossClientFormats(t *testing.T) {
	body := openRouterFixture(t, "openrouter-chat-response-in.json")
	for _, target := range []llmprotocol.WireFormat{
		llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1,
	} {
		t.Run(string(target), func(t *testing.T) {
			result, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIChatV1, target, body, nil)
			if err != nil {
				t.Fatalf("TranslateResponse(%s): %v", target, err)
			}
			if len(result.Response.Output) != 1 || result.Response.Usage.Total.Value == nil ||
				*result.Response.Usage.Total.Value != 13 {
				t.Fatalf("translated response = %+v", result.Response)
			}
			forbiddenFields := []string{`"provider":`, `"native_finish_reason":`, `"cost":`, `"is_byok":`, `"cost_details":`, `"video_tokens":`, `"image_tokens":`}
			if target != llmprotocol.AnthropicMessagesV1 {
				forbiddenFields = append(forbiddenFields, `"server_tool_use":`)
			}
			for _, forbidden := range forbiddenFields {
				if bytes.Contains(result.Body, []byte(forbidden)) {
					t.Errorf("public %s reply leaked %s: %s", target, forbidden, result.Body)
				}
			}
			expectedDiagnostics := []string{
				"provider", "choices.native_finish_reason", "usage.cost", "usage.is_byok",
				"usage.cost_details", "usage.server_tool_use", "usage.prompt_tokens_details.video_tokens",
				"usage.completion_tokens_details.image_tokens",
			}
			if target == llmprotocol.AnthropicMessagesV1 {
				expectedDiagnostics = append(expectedDiagnostics, "usage.cache")
			}
			assertDiagnosticFields(t, result.Diagnostics, expectedDiagnostics...)
		})
	}
}

func TestOpenRouterBufferedReplyKeepsUnknownFieldsClosed(t *testing.T) {
	body := string(openRouterFixture(t, "openrouter-chat-response-in.json"))
	for name, changed := range map[string]string{
		"top_level":    strings.Replace(body, `"provider": "OpenAI",`, `"provider": "OpenAI", "unknown": true,`, 1),
		"cost_details": strings.Replace(body, `"server_tool_cost": null`, `"server_tool_cost": null, "unknown": true`, 1),
	} {
		t.Run(name, func(t *testing.T) {
			_, _, _, err := conformanceEngine().DecodeResponse(llmprotocol.OpenAIChatV1, []byte(changed))
			assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_json")
		})
	}
}

func TestOpenRouterStreamRepeatFinishTranslatesAcrossClientFormats(t *testing.T) {
	var fixture struct {
		Chunks []json.RawMessage `json:"chunks"`
	}
	if err := json.Unmarshal(openRouterFixture(t, "openrouter-chat-stream-in.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	if len(fixture.Chunks) != 3 {
		t.Fatalf("stream fixture chunks = %d, want 3", len(fixture.Chunks))
	}
	for _, target := range []llmprotocol.WireFormat{
		llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1,
	} {
		t.Run(string(target), func(t *testing.T) {
			stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, target,
				llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model", ProviderModel: "openai/gpt-4.1-nano"})
			if err != nil {
				t.Fatal(err)
			}
			var public []byte
			var diagnostics llmprotocol.Diagnostics
			completionCount := 0
			itemCompletionCount := 0
			for _, chunk := range fixture.Chunks {
				var compact bytes.Buffer
				if compactErr := json.Compact(&compact, chunk); compactErr != nil {
					t.Fatal(compactErr)
				}
				frames, events, observed, pushErr := stream.Push(append(append([]byte("data: "), compact.Bytes()...), []byte("\n\n")...))
				if pushErr != nil {
					t.Fatalf("Push() error = %v", pushErr)
				}
				public = append(public, bytes.Join(frames, nil)...)
				diagnostics = append(diagnostics, observed...)
				for _, event := range events {
					if event.Type == llmprotocol.EventOutputItemCompleted {
						itemCompletionCount++
					}
					if event.Type == llmprotocol.EventResponseCompleted {
						completionCount++
					}
				}
			}
			frames, events, observed, err := stream.Push([]byte("data: [DONE]\n\n"))
			if err != nil {
				t.Fatalf("Push([DONE]) error = %v", err)
			}
			public = append(public, bytes.Join(frames, nil)...)
			diagnostics = append(diagnostics, observed...)
			for _, event := range events {
				if event.Type == llmprotocol.EventResponseCompleted {
					completionCount++
				}
			}
			frames, events, observed, err = stream.Finalize(nil)
			if err != nil {
				t.Fatalf("Finalize() error = %v", err)
			}
			public = append(public, bytes.Join(frames, nil)...)
			diagnostics = append(diagnostics, observed...)
			for _, event := range events {
				if event.Type == llmprotocol.EventResponseCompleted {
					completionCount++
				}
			}
			if completionCount != 1 || itemCompletionCount != 1 {
				t.Fatalf("terminal event counts: response=%d item=%d", completionCount, itemCompletionCount)
			}
			for _, forbidden := range []string{`"provider":`, `"native_finish_reason":`, `"cost":`, `"is_byok":`, `"cost_details":`} {
				if bytes.Contains(public, []byte(forbidden)) {
					t.Errorf("public %s stream leaked %s: %s", target, forbidden, public)
				}
			}
			expectedDiagnostics := []string{
				"stream.provider", "stream.choices.native_finish_reason", "stream.usage.cost",
				"stream.usage.is_byok", "stream.usage.cost_details", "stream.usage.server_tool_use",
				"stream.usage.prompt_tokens_details.video_tokens", "stream.usage.completion_tokens_details.image_tokens",
			}
			if target == llmprotocol.AnthropicMessagesV1 {
				expectedDiagnostics = append(expectedDiagnostics, "usage.cache")
			}
			assertDiagnosticFields(t, diagnostics, expectedDiagnostics...)
		})
	}
}

// The OpenRouter stream fixture as its gateway may send it: whole, with its
// charge zero or left out, or ended between its two stop chunks, before the
// one that carries usage. The charge is usage.cost, in credits, once; the
// upstream_inference_cost beside it is what OpenRouter paid, never the
// customer's charge; and a stream that ended before usage reported no charge,
// not a zero one. The same cost from a backend that is not OpenRouter has no
// unit the Router knows, so it is no charge. No client frame carries one.
func TestOpenRouterStreamReportsItsChargeOnceInCredits(t *testing.T) {
	credits := func(amount float64) *llmprotocol.Charge {
		return &llmprotocol.Charge{Amount: amount, Unit: llmprotocol.ChargeUnitCredits}
	}
	withCost := func(cost string) func(string) string {
		return func(fixture string) string { return strings.Replace(fixture, `"cost": 0.00014,`, cost, 1) }
	}
	for _, tc := range []struct {
		name   string
		other  bool
		edit   func(string) string
		chunks int
		done   bool
		cut    error
		charge *llmprotocol.Charge
		total  int64
	}{
		{name: "other_backend", other: true, chunks: 3, done: true, total: 13},
		{name: "through_done", chunks: 3, done: true, charge: credits(0.00014), total: 13},
		{name: "zero_cost", edit: withCost(`"cost": 0,`), chunks: 3, done: true, charge: credits(0), total: 13},
		{name: "no_cost", edit: withCost(""), chunks: 3, done: true, total: 13},
		{name: "closed_after_first_stop", chunks: 2},
		{name: "cut_after_first_stop", chunks: 2, cut: io.ErrUnexpectedEOF},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fixture := string(openRouterFixture(t, "openrouter-chat-stream-in.json"))
			if tc.edit != nil {
				fixture = tc.edit(fixture)
			}
			var stream struct {
				Chunks []json.RawMessage `json:"chunks"`
			}
			if err := json.Unmarshal([]byte(fixture), &stream); err != nil {
				t.Fatal(err)
			}
			policy := llmprotocol.DefaultPolicy()
			if !tc.other {
				policy.ResponseVendor = llmprotocol.ResponseVendorOpenRouter
			}
			engine, err := NewEngine(NewBuiltinRegistry(), policy)
			if err != nil {
				t.Fatal(err)
			}
			translator, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1,
				llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model", ProviderModel: "openai/gpt-4.1-nano"})
			if err != nil {
				t.Fatal(err)
			}
			var public []byte
			var settled *llmprotocol.Usage
			terminals := 0
			collect := func(frames [][]byte, events []llmprotocol.Event) {
				public = append(public, bytes.Join(frames, nil)...)
				for _, event := range events {
					if event.Type == llmprotocol.EventResponseCompleted || event.Type == llmprotocol.EventResponseFailed {
						settled = event.Usage
						terminals++
					}
				}
			}
			frames := make([][]byte, 0, tc.chunks+1)
			for _, chunk := range stream.Chunks[:tc.chunks] {
				var compact bytes.Buffer
				if compactErr := json.Compact(&compact, chunk); compactErr != nil {
					t.Fatal(compactErr)
				}
				frames = append(frames, []byte("data: "+compact.String()+"\n\n"))
			}
			if tc.done {
				frames = append(frames, []byte("data: [DONE]\n\n"))
			}
			for _, frame := range frames {
				out, events, _, pushErr := translator.Push(frame)
				if pushErr != nil {
					t.Fatalf("Push(%s) error = %v", frame, pushErr)
				}
				collect(out, events)
			}
			out, events, _, err := translator.Finalize(tc.cut)
			if err != nil && tc.cut == nil {
				t.Fatalf("Finalize() error = %v", err)
			}
			collect(out, events)

			if terminals != 1 {
				t.Fatalf("terminal events = %d, want 1", terminals)
			}
			var charge *llmprotocol.Charge
			if settled != nil {
				charge = settled.ReportedCharge
				if settled.BilledCost != nil {
					t.Fatalf("billed cost = %v, want none: OpenRouter's cost is not total_cost", *settled.BilledCost)
				}
			}
			if (charge == nil) != (tc.charge == nil) || charge != nil && *charge != *tc.charge {
				t.Fatalf("reported charge = %+v, want %+v", charge, tc.charge)
			}
			if tc.total > 0 && (settled == nil || settled.Total.Value == nil || *settled.Total.Value != tc.total) {
				t.Fatalf("settled usage = %+v, want %d tokens", settled, tc.total)
			}
			if tc.total == 0 && settled != nil && settled.State == llmprotocol.UsageAvailable {
				t.Fatalf("a stream that ended before its usage settled with usage %+v", settled)
			}
			for _, field := range []string{`"cost":`, `"total_cost":`, `"upstream_inference_cost":`} {
				if bytes.Contains(public, []byte(field)) {
					t.Errorf("client stream carries %s: %s", field, public)
				}
			}
		})
	}
}
