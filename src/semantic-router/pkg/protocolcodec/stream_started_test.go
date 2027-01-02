package protocolcodec

import (
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func chatStartChunk(delta, finish string) string {
	return `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":` +
		delta + `,"finish_reason":` + finish + `}]}` + "\n\n"
}

func sseEvent(name, data string) string {
	return "event: " + name + "\ndata: " + data + "\n\n"
}

// A stream has started once it carries text, reasoning, a tool call, an end or
// an error; an on-prem model that sends its role or an empty text part and
// then stalls has not, whichever format it streams.
func TestStreamStartedWaitsForTheAnswer(t *testing.T) {
	role := chatStartChunk(`{"role":"assistant"}`, "null")
	emptyText := chatStartChunk(`{"role":"assistant","content":""}`, "null")
	text := chatStartChunk(`{"content":"Hi"}`, "null")

	messageStart := sseEvent("message_start", `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`)
	ping := sseEvent("ping", `{"type":"ping"}`)
	textBlock := sseEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`)

	created := sseEvent("response.created", `{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","model":"m","status":"in_progress","output":[]}}`)
	messageItem := sseEvent("response.output_item.added", `{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}}`)
	textPart := sseEvent("response.content_part.added", `{"type":"response.content_part.added","sequence_number":2,"output_index":0,"content_index":0,"item_id":"msg_1","part":{"type":"output_text","text":"","annotations":[]}}`)
	imageItem := sseEvent("response.output_item.added", `{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"image_generation_call","id":"ig_1","status":"in_progress","result":null}}`)

	tests := []struct {
		name    string
		format  llmprotocol.WireFormat
		head    string
		started bool
	}{
		{"chat role", llmprotocol.OpenAIChatV1, role, false},
		{"chat empty text", llmprotocol.OpenAIChatV1, emptyText, false},
		{"chat keep-alive", llmprotocol.OpenAIChatV1, ": keep-alive\n\n" + role, false},
		{"chat text cut short", llmprotocol.OpenAIChatV1, role + text[:len(text)/2], false},
		{"chat text", llmprotocol.OpenAIChatV1, role + text, true},
		{"chat text with its role", llmprotocol.OpenAIChatV1, chatStartChunk(`{"role":"assistant","content":"Hi"}`, "null"), true},
		{"chat reasoning", llmprotocol.OpenAIChatV1, role + chatStartChunk(`{"reasoning_content":"Checking."}`, "null"), true},
		{"chat tool call", llmprotocol.OpenAIChatV1, role + chatStartChunk(`{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":""}}]}`, "null"), true},
		{"chat empty answer", llmprotocol.OpenAIChatV1, emptyText + chatStartChunk(`{}`, `"stop"`), true},
		{"chat refused", llmprotocol.OpenAIChatV1, role + "data: {not json}\n\n", true},

		{"messages opening", llmprotocol.AnthropicMessagesV1, messageStart + ping + textBlock, false},
		{"messages text", llmprotocol.AnthropicMessagesV1, messageStart + textBlock +
			sseEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}`), true},
		{"messages thinking", llmprotocol.AnthropicMessagesV1, messageStart +
			sseEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`) +
			sseEvent("content_block_delta", `{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Checking."}}`), true},
		{"messages thinking with its text left out", llmprotocol.AnthropicMessagesV1, messageStart +
			sseEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`), true},
		{"chat empty reasoning", llmprotocol.OpenAIChatV1, chatStartChunk(`{"role":"assistant","content":"","reasoning_content":""}`, "null"), false},
		{"messages tool use", llmprotocol.AnthropicMessagesV1, messageStart +
			sseEvent("content_block_start", `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}`), true},
		{"messages error", llmprotocol.AnthropicMessagesV1, messageStart +
			sseEvent("error", `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`), true},
		{"messages empty answer", llmprotocol.AnthropicMessagesV1, messageStart +
			sseEvent("message_delta", `{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}`) +
			sseEvent("message_stop", `{"type":"message_stop"}`), true},

		{"responses opening", llmprotocol.OpenAIResponsesV1, created + messageItem + textPart, false},
		{"responses text", llmprotocol.OpenAIResponsesV1, created + messageItem + textPart +
			sseEvent("response.output_text.delta", `{"type":"response.output_text.delta","sequence_number":3,"output_index":0,"content_index":0,"item_id":"msg_1","delta":"Hi"}`), true},
		{"responses function call", llmprotocol.OpenAIResponsesV1, created +
			sseEvent("response.output_item.added", `{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"read","arguments":"","status":"in_progress"}}`), true},
		{"responses image opening", llmprotocol.OpenAIResponsesV1, created + imageItem, false},
		{"responses image progress", llmprotocol.OpenAIResponsesV1, created + imageItem +
			sseEvent("response.image_generation_call.in_progress", `{"type":"response.image_generation_call.in_progress","sequence_number":2,"output_index":0,"item_id":"ig_1"}`), true},
	}
	engine := NewBuiltinEngine()
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := engine.StreamStarted(test.format, []byte(test.head)); got != test.started {
				t.Fatalf("StreamStarted = %t, want %t for:\n%s", got, test.started, strings.TrimSpace(test.head))
			}
			for _, chunkSize := range []int{1, 7, 4096} {
				t.Run(fmt.Sprintf("whole answer chunks %d", chunkSize), func(t *testing.T) {
					answer := engine.WholeAnswer(test.format)
					for offset := 0; offset < len(test.head); offset += chunkSize {
						if _, err := answer.Write([]byte(test.head[offset:min(offset+chunkSize, len(test.head))])); err != nil {
							break
						}
					}
					if got := answer.Started(); got != test.started {
						t.Fatalf("WholeAnswer.Started = %t, want %t", got, test.started)
					}
				})
			}
		})
	}
}
