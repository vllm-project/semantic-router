package protocolcodec

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// TensorRT-LLM 1.3.0 puts "reasoning_content":"" in every delta after the
// role, with or without a reasoning parser (chat_stream_post_processor in
// tensorrt_llm/serve/postprocess_handlers.py). An empty string is no
// reasoning, so each client gets the stream it gets without the field.
func TestChatStreamEmptyReasoningIsNotReasoning(t *testing.T) {
	for name, stream := range map[string]string{
		"answer": chatItemOrderStream("stop",
			`{"role":"assistant"}`,
			`{"content":"Hello","reasoning_content":""}`,
			`{"content":" there","reasoning_content":""}`,
			`{"content":"","reasoning_content":""}`),
		"reasoning then answer": chatItemOrderStream("stop",
			`{"role":"assistant"}`,
			`{"content":"","reasoning_content":"Check"}`,
			`{"content":"Hello","reasoning_content":""}`,
			`{"content":" there","reasoning_content":""}`,
			`{"content":"","reasoning_content":""}`),
		"tool call": chatItemOrderStream("tool_calls",
			`{"role":"assistant"}`,
			`{"content":"","reasoning_content":""}`,
			`{"content":"","reasoning_content":"","tool_calls":[{"id":"call_1","type":"function","index":0,"function":{"name":"get_weather","arguments":""}}]}`,
			`{"content":"","reasoning_content":"","tool_calls":[{"type":"function","index":0,"function":{"arguments":"{\"city\": \"Goa\"}"}}]}`,
			`{"content":"","reasoning_content":""}`),
	} {
		withoutField := strings.ReplaceAll(stream, `,"reasoning_content":""`, "")
		for _, target := range builtinFormats {
			t.Run(name+"/"+string(target), func(t *testing.T) {
				want := translateMatchedStopStream(t, llmprotocol.OpenAIChatV1, target, withoutField)
				if got := translateMatchedStopStream(t, llmprotocol.OpenAIChatV1, target, stream); got != want {
					t.Fatalf("got:\n%s\nwant:\n%s", got, want)
				}
			})
		}
	}
}

// An empty refusal beside the answer is no refusal, and an empty reasoning
// field does not hide the text of the other one. Whitespace is still text.
func TestChatStreamEmptyFieldsLeaveTheOthersAlone(t *testing.T) {
	stream := chatStream(`{"role":"assistant","reasoning":"Check","reasoning_content":""}`, `{"reasoning_content":"\n"}`, `{"content":"Hello","refusal":""}`, `{"content":" there","refusal":""}`)
	assertChatStreamOrder(t, stream, llmprotocol.AnthropicMessagesV1, `"thinking":"Check"`, `"thinking":"\n"`, `"text":"Hello"`, `"text":" there"`)
	assertChatStreamOrder(t, stream, llmprotocol.OpenAIResponsesV1, `"delta":"Check"`, `"delta":"\n"`, `"delta":"Hello"`, `"delta":" there"`)
}
