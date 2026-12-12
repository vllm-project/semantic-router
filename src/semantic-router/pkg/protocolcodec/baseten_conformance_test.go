package protocolcodec

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Baseten Model APIs return reasoning on the OpenAI-compatible Chat surface as
// message.reasoning_content, both buffered and streamed. These two captures
// hold that shape so the closed wire structs keep accepting it: every member
// is declared, and the strict policy must decode them without a diagnostic.
const (
	basetenReasoningReplyCapture  = "baseten-chat-reasoning-out.json"
	basetenReasoningStreamCapture = "baseten-chat-reasoning-stream.sse"
)

func basetenCapture(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", "providers", name))
	if err != nil {
		t.Fatalf("no Baseten provider capture %s: %v", name, err)
	}
	return body
}

func basetenPolicies() []llmprotocol.Policy {
	return []llmprotocol.Policy{llmprotocol.DefaultPolicy(), conformancePolicy()}
}

func TestBasetenReasoningReplyDecodesUnderStrictPolicy(t *testing.T) {
	body := basetenCapture(t, basetenReasoningReplyCapture)
	for _, policy := range basetenPolicies() {
		response, _, diagnostics, err := OpenAIChatCodec{}.DecodeResponse(body, policy)
		if err != nil {
			t.Fatalf("DecodeResponse (conformance %t): %v", policy.RejectUnknownUpstreamFields, err)
		}
		if len(diagnostics) != 0 {
			t.Fatalf("diagnostics = %+v, want none", diagnostics)
		}
		if response.Model != "deepseek-ai/DeepSeek-V4-Pro-0813" {
			t.Fatalf("model = %q", response.Model)
		}
		if response.StopReason != llmprotocol.StopEndTurn {
			t.Fatalf("stop reason = %q", response.StopReason)
		}
		if len(response.Output) != 1 {
			t.Fatalf("output messages = %d, want 1", len(response.Output))
		}
		var kinds []string
		text, reasoning := "", ""
		for _, content := range response.Output[0].Content {
			kinds = append(kinds, string(content.Kind))
			switch content.Kind {
			case llmprotocol.ContentText:
				text = content.Text
			case llmprotocol.ContentReasoning:
				reasoning = content.Text
			}
		}
		if strings.Join(kinds, ",") != "reasoning,text" || text != "4" || reasoning != "The user asks for a short answer. Two plus two is four, so I will answer with just the number." {
			t.Fatalf("content kinds = %v, text = %q, reasoning = %q", kinds, text, reasoning)
		}
		if response.Usage.OutputReasoning.Value == nil || *response.Usage.OutputReasoning.Value != 61 {
			t.Fatalf("usage reasoning tokens = %+v, want 61", response.Usage.OutputReasoning)
		}
	}
}

func TestBasetenReasoningStreamDecodesUnderStrictPolicy(t *testing.T) {
	body := basetenCapture(t, basetenReasoningStreamCapture)
	for _, policy := range basetenPolicies() {
		engine, err := NewEngine(NewBuiltinRegistry(), policy)
		if err != nil {
			t.Fatal(err)
		}
		out, diagnostics, err := translateVLLMStream(engine, llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatalf("stream (conformance %t): %v\n%s", policy.RejectUnknownUpstreamFields, err, out)
		}
		if len(diagnostics) != 0 {
			t.Fatalf("stream (conformance %t) diagnostics = %+v, want none", policy.RejectUnknownUpstreamFields, diagnostics)
		}
		for _, want := range []string{
			`"reasoning_content":"Two plus two is four."`,
			`"delta":{"content":"4"}`,
			`"finish_reason":"stop"`,
			"data: [DONE]",
		} {
			if !strings.Contains(out, want) {
				t.Fatalf("stream (conformance %t) lost %s:\n%s", policy.RejectUnknownUpstreamFields, want, out)
			}
		}
	}
}
