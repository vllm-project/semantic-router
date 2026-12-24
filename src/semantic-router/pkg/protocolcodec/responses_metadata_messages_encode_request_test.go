package protocolcodec

import (
	"bytes"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func droppedMetadataCount(diagnostics llmprotocol.Diagnostics) int {
	count := 0
	for _, diagnostic := range diagnostics {
		if diagnostic.Field == "metadata" && diagnostic.Action == llmprotocol.DiagnosticDropped {
			count++
		}
	}
	return count
}

// EncodeRequest drops a Responses request's metadata for a Messages backend,
// reporting it once as dropped. Chat and Responses targets keep it, and a Chat
// Completions source's metadata is still refused for a Messages backend.
func TestEncodeRequestDropsResponsesMetadataForMessages(t *testing.T) {
	engine := NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1,
		[]byte(`{"model":"public-model","input":"hello","max_output_tokens":64,"metadata":{"conversation":"c-1"}}`))
	if err != nil {
		t.Fatal(err)
	}

	encoded, err := engine.EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
	if err != nil {
		t.Fatalf("EncodeRequest(messages): %v", err)
	}
	if bytes.Contains(encoded.Body, []byte("metadata")) || bytes.Contains(encoded.Body, []byte("c-1")) {
		t.Fatalf("Messages body still carries metadata: %s", encoded.Body)
	}
	if got := droppedMetadataCount(encoded.Diagnostics); got != 1 {
		t.Fatalf("dropped metadata diagnostics = %d, want 1: %+v", got, encoded.Diagnostics)
	}
	if request.Metadata["conversation"] != "c-1" {
		t.Fatalf("EncodeRequest mutated the source metadata: %v", request.Metadata)
	}

	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		encoded, err := engine.EncodeRequest(target, request, envelope)
		if err != nil {
			t.Fatalf("EncodeRequest(%s): %v", target, err)
		}
		if !bytes.Contains(encoded.Body, []byte(`"metadata":{"conversation":"c-1"}`)) {
			t.Errorf("EncodeRequest(%s) lost metadata: %s", target, encoded.Body)
		}
		if got := droppedMetadataCount(encoded.Diagnostics); got != 0 {
			t.Errorf("EncodeRequest(%s) dropped metadata diagnostics = %d, want 0", target, got)
		}
	}

	chat, chatEnvelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIChatV1,
		[]byte(`{"model":"public-model","messages":[{"role":"user","content":"hello"}],"metadata":{"conversation":"c-1"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := engine.EncodeRequest(llmprotocol.AnthropicMessagesV1, chat, chatEnvelope); err == nil {
		t.Fatal("EncodeRequest(messages) accepted Chat metadata, want refusal")
	}
}
