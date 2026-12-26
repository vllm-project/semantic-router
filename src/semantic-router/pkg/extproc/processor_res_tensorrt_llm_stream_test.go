package extproc

import (
	"strings"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// TensorRT-LLM 1.3.0 puts "reasoning_content":"" beside every answer and tool
// call delta. The client still gets the whole answer with one ending, and the
// Router keeps it with its token counts, as the cache, the Responses store,
// Replay and the metrics need.
func TestTensorRTLLMStreamReachesTheClientAndIsKept(t *testing.T) {
	chunk := func(fields string) string {
		return `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"provider-model",` + fields + "}\n\n"
	}
	for _, tc := range []struct {
		name, finish, kept string
		deltas             []string
	}{
		{"answer", "stop", "Hello there", []string{`"content":"Hello"`, `"content":" there"`}},
		{"tool call", "tool_calls", `{"city": "Goa"}`, []string{
			`"content":"","tool_calls":[{"id":"call_1","type":"function","index":0,"function":{"name":"get_weather","arguments":""}}]`,
			`"content":"","tool_calls":[{"type":"function","index":0,"function":{"arguments":"{\"city\": \"Goa\"}"}}]`,
		}},
	} {
		frames := []string{chunk(`"choices":[{"index":0,"delta":{"role":"assistant"}}]`)}
		for _, delta := range tc.deltas {
			frames = append(frames, chunk(`"choices":[{"index":0,"delta":{"reasoning_content":"",`+delta+`}}]`))
		}
		frames = append(frames,
			chunk(`"choices":[{"index":0,"delta":{"content":"","reasoning_content":""},"finish_reason":"`+tc.finish+`"}]`),
			chunk(`"choices":[],"usage":{"prompt_tokens":5,"total_tokens":9,"completion_tokens":4}`),
			"data: [DONE]\n\n")
		ending := map[llmprotocol.WireFormat]string{
			llmprotocol.OpenAIChatV1:        `"finish_reason":"` + tc.finish + `"`,
			llmprotocol.OpenAIResponsesV1:   "event: response.completed",
			llmprotocol.AnthropicMessagesV1: "event: message_stop",
		}
		for _, client := range extProcMatrixFormats {
			for layout, reads := range map[string][]string{"one read": {strings.Join(frames, "")}, "split reads": frames} {
				t.Run(tc.name+"/"+string(client)+"/"+layout, func(t *testing.T) {
					router := &OpenAIRouter{}
					ctx := looperTransportContext(llmprotocol.OpenAIChatV1, true)
					ctx.LooperRequest = false
					ctx.SourceFormat = client
					_, err := router.handleResponseHeaders(looperTransportHeaders(200, "text/event-stream"), ctx)
					require.NoError(t, err)
					var received strings.Builder
					for i, read := range reads {
						response, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
							ResponseBody: &ext_proc.HttpBody{Body: []byte(read), EndOfStream: i == len(reads)-1},
						}, ctx)
						require.NoError(t, err)
						if mutation := response.GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
							read = string(mutation.GetBody())
						}
						received.WriteString(read)
					}
					require.Equal(t, 1, strings.Count(received.String(), ending[client]), received.String())
					require.NotNil(t, ctx.SemanticResponse, "the Router kept no answer")
					require.Len(t, ctx.SemanticResponse.Output, 1)
					require.Len(t, ctx.SemanticResponse.Output[0].Content, 1)
					kept := ctx.SemanticResponse.Output[0].Content[0]
					if kept.ToolCall != nil {
						kept.Text = kept.ToolCall.Arguments
					}
					require.Equal(t, tc.kept, kept.Text)
					usage := router.takeNeutralResponseUsage(ctx)
					require.Equal(t, []int{5, 4}, []int{usage.promptTokens, usage.completionTokens})
				})
			}
		}
	}
}
