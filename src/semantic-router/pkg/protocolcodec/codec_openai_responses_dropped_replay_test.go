package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A field the decoder reports as dropped must not reach the backend through a
// same-format replay of the source bytes that carry it.
func TestADroppedClientMetadataIsNotReplayed(t *testing.T) {
	engine := NewBuiltinEngine()
	body := []byte(`{"model":"m","input":"hi","client_metadata":{"session_id":"abc"}}`)
	request, envelope, diagnostics, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, body)
	if err != nil {
		t.Fatal(err)
	}
	assertDroppedFields(t, diagnostics, "client_metadata")
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("dispatched body: %s", encoded.Body)
	var wire map[string]json.RawMessage
	if err := json.Unmarshal(encoded.Body, &wire); err != nil {
		t.Fatal(err)
	}
	if _, forwarded := wire["client_metadata"]; forwarded {
		t.Fatalf("dropped client_metadata was forwarded upstream: %s", encoded.Body)
	}
}

// The same defect for the per-item Codex metadata the decoder strips.
func TestADroppedItemMetadataIsNotReplayed(t *testing.T) {
	engine := NewBuiltinEngine()
	body := []byte(`{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}],"internal_chat_message_metadata_passthrough":{"turn_id":"t1"}}]}`)
	request, envelope, diagnostics, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, body)
	if err != nil {
		t.Fatal(err)
	}
	assertDroppedFields(t, diagnostics, "input[].internal_chat_message_metadata_passthrough")
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("dispatched body: %s", encoded.Body)
	var wire map[string]json.RawMessage
	if err := json.Unmarshal(encoded.Body, &wire); err != nil {
		t.Fatal(err)
	}
	var items []map[string]json.RawMessage
	if err := json.Unmarshal(wire["input"], &items); err != nil {
		t.Fatal(err)
	}
	for _, item := range items {
		if _, forwarded := item["internal_chat_message_metadata_passthrough"]; forwarded {
			t.Fatalf("dropped item metadata was forwarded upstream: %s", encoded.Body)
		}
	}
}
