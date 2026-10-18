package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestChatPassthroughSemanticStream(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.PreserveUnknownChatFields = true
	engine, err := router.protocolEngine(nil)
	require.NoError(t, err)
	const text = `data: {"id":"1","model":"backend","vendor_meta":true,"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}

data: {"id":"1","model":"backend","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}

data: {"id":"1","model":"backend","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

`
	const tool = `data: {"id":"1","model":"backend","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":"}}]},"finish_reason":null}]}

data: {"id":"1","model":"backend","vendor_meta":true,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]},"finish_reason":null}]}

data: {"id":"1","model":"backend","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: [DONE]

`
	firstTool := strings.Replace(tool, `"vendor_meta":true,`, "", 1)
	firstTool = strings.Replace(firstTool, `"choices":`, `"vendor_meta":true,"choices":`, 1)
	for name, body := range map[string]string{"text": text, "tool": tool, "tool opening": firstTool} {
		t.Run(name, func(t *testing.T) {
			stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{Context: t.Context(), PublicModel: "public"})
			require.NoError(t, err)
			ctx := &RequestContext{ProtocolResponseStream: stream, SemanticStreamState: &semanticResponseStreamState{items: make(map[int]*semanticStreamItem)}}
			var buffers semanticStreamBuffers
			for frame := range strings.SplitAfterSeq(body, "\n\n") {
				buffers.push([]byte(frame), ctx)
			}
			buffers.finalize(ctx)
			require.NoError(t, buffers.streamErr)
			response, err := ctx.SemanticStreamState.response()
			require.NoError(t, err)
			require.Len(t, response.Output, 1)
			require.Len(t, response.Output[0].Content, 1)
			content := response.Output[0].Content[0]
			wire := string(buffers.translated)
			require.Equal(t, 1, strings.Count(wire, `"vendor_meta":true`))
			if name == "text" {
				require.Equal(t, "hi!", content.Text)
				require.Equal(t, 1, strings.Count(wire, `"content":"hi"`))
				require.Equal(t, 1, strings.Count(wire, `"content":"!"`))
			} else {
				require.NotNil(t, content.ToolCall)
				require.JSONEq(t, `{"city":"Paris"}`, content.ToolCall.Arguments)
				require.Equal(t, 1, strings.Count(wire, "Paris"))
				require.Equal(t, 1, strings.Count(wire, "city"))
			}
		})
	}
}
