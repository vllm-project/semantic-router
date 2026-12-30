package protocolcodec

import (
	"context"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestAnthropicStopSequencePresenceConsistency(t *testing.T) {
	for _, present := range []bool{true, false} {
		name := "explicit_null_control"
		if !present {
			name = "absent_stop_sequence"
		}
		t.Run(name, func(t *testing.T) {
			extra := ""
			if present {
				extra = `,"stop_sequence":null`
			}
			body := []byte(`{"id":"msg1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"OK"}],"stop_reason":"end_turn"` + extra + `,"usage":{"input_tokens":1,"output_tokens":1}}`)
			for _, target := range []llmprotocol.WireFormat{
				llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1,
			} {
				result, err := NewBuiltinEngine().TranslateResponse(llmprotocol.AnthropicMessagesV1, target, body, nil)
				if err != nil {
					t.Fatalf("buffered %s: %v", target, err)
				}
				if len(result.Diagnostics) != 0 {
					t.Fatalf("diagnostics = %+v, want none: nothing was there to lose", result.Diagnostics)
				}
			}
			decoder := AnthropicMessagesCodec{}.NewDecoder(llmprotocol.StreamContext{Context: context.Background()}, llmprotocol.DefaultPolicy())
			start := []byte("event: message_start\ndata: " + `{"type":"message_start","message":{"id":"msg1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null` + extra + `,"usage":{"input_tokens":1,"output_tokens":0}}}` + "\n\n")
			_, startDiagnostics, err := decoder.Push(start)
			if err != nil {
				t.Fatal(err)
			}
			delta := []byte("event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_reason":"end_turn"` + extra + `},"usage":{"input_tokens":1,"output_tokens":1}}` + "\n\n")
			_, deltaDiagnostics, err := decoder.Push(delta)
			if err != nil {
				t.Fatalf("nullable stop_sequence must be accepted consistently: %v", err)
			}
			if len(startDiagnostics)+len(deltaDiagnostics) != 0 {
				t.Fatalf("diagnostics = %+v %+v, want none: nothing was there to lose", startDiagnostics, deltaDiagnostics)
			}
		})
	}
}

func TestAnthropicMessageDeltaStillRequiresStopReason(t *testing.T) {
	decoder := newProviderStreamDecoder(llmprotocol.AnthropicMessagesV1)
	body := []byte("event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_sequence":null},"usage":{"output_tokens":1}}` + "\n\n")
	_, _, err := decoder.Push(body)
	assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "stream_required_field")
}

func TestAnthropicStopSequenceReasonRequiresMatchedValue(t *testing.T) {
	for _, suffix := range []string{"", `,"stop_sequence":null`, `,"stop_sequence":""`} {
		decoder := newProviderStreamDecoder(llmprotocol.AnthropicMessagesV1)
		body := []byte("event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_reason":"stop_sequence"` + suffix + `},"usage":{"output_tokens":1}}` + "\n\n")
		_, _, err := decoder.Push(body)
		assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "anthropic_stop_sequence_required")
	}
}

// A whitespace-only match is present, not absent: the neutral decode and the
// buffered provider validation both accept it, so the stream validation must
// agree instead of failing the same reply it passes when buffered.
func TestAnthropicStopSequenceReasonAcceptsWhitespaceMatchedValue(t *testing.T) {
	decoder := newProviderStreamDecoder(llmprotocol.AnthropicMessagesV1)
	body := []byte("event: message_start\ndata: " + `{"type":"message_start","message":{"id":"msg1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}` + "\n\n" +
		"event: message_delta\ndata: " + `{"type":"message_delta","delta":{"stop_reason":"stop_sequence","stop_sequence":" "},"usage":{"output_tokens":1}}` + "\n\n")
	_, _, err := decoder.Push(body)
	if err != nil {
		t.Fatalf("whitespace-only matched stop sequence rejected on the stream path: %v", err)
	}
}
