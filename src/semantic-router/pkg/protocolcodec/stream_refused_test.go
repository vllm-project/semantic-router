package protocolcodec

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A stream is refused before its answer when it ends with the provider's
// refusal and none of the answer: Anthropic's stop_reason refusal, OpenAI's
// content_filter, a refusal's text alone. It is settled once the answer
// starts, at which point it is not refused, or once it ends.
func TestStreamRefusedReadsARefusalBeforeTheAnswer(t *testing.T) {
	messageStart := sseEvent("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`)
	refusal := sseEvent("message_delta", `{"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null,"stop_details":{"type":"refusal","category":"cyber","explanation":null}},"usage":{"output_tokens":1}}`) +
		sseEvent("message_stop", `{"type":"message_stop"}`)
	endTurn := sseEvent("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}`) +
		sseEvent("message_stop", `{"type":"message_stop"}`)
	text := sseEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`) +
		sseEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Here"}}`)
	role := chatStartChunk(`{"role":"assistant"}`, "null")
	done := "data: [DONE]\n\n"

	tests := []struct {
		name             string
		format           llmprotocol.WireFormat
		head             string
		settled, refused bool
	}{
		{"messages opening", llmprotocol.AnthropicMessagesV1, messageStart, false, false},
		{"messages refused before its answer", llmprotocol.AnthropicMessagesV1, messageStart + refusal, true, true},
		{"messages refused after its answer started", llmprotocol.AnthropicMessagesV1, messageStart + text + refusal, true, false},
		{"messages empty answer", llmprotocol.AnthropicMessagesV1, messageStart + endTurn, true, false},
		{"messages answer", llmprotocol.AnthropicMessagesV1, messageStart + text, true, false},
		{"chat opening", llmprotocol.OpenAIChatV1, role, false, false},
		{"chat filtered before its answer", llmprotocol.OpenAIChatV1, role + chatStartChunk(`{}`, `"content_filter"`) + done, true, true},
		{"chat refusal alone", llmprotocol.OpenAIChatV1, role + chatStartChunk(`{"refusal":"I can't help with that."}`, "null") + chatStartChunk(`{}`, `"stop"`) + done, true, true},
		{"chat empty answer", llmprotocol.OpenAIChatV1, role + chatStartChunk(`{}`, `"stop"`) + done, true, false},
		{"chat answer", llmprotocol.OpenAIChatV1, role + chatStartChunk(`{"content":"Hi"}`, "null"), true, false},
		{"bytes the decoder refuses", llmprotocol.OpenAIChatV1, role + "data: {not json}\n\n", true, false},
	}
	engine := NewBuiltinEngine()
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			settled, refused := engine.StreamRefused(test.format, []byte(test.head))
			if settled != test.settled || refused != test.refused {
				t.Fatalf("StreamRefused = (%t, %t), want (%t, %t) for:\n%s", settled, refused, test.settled, test.refused, strings.TrimSpace(test.head))
			}
		})
	}
}
