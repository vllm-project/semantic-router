package protocolcodec

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

var longToolCallID = "call_" + strings.Repeat("CiQBjz1rX+9yT/v2", 28)[:434] + "=="

func TestAMutationThatChangesNothingKeepsTheProvidersBytes(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},"credits_used":7}`)
	engine := NewBuiltinEngine()
	plain, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
	require.NoError(t, err)
	unchanged, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body,
		func(*llmprotocol.Response) error { return ErrResponseUnchanged })
	require.NoError(t, err)
	require.Equal(t, plain.Body, unchanged.Body)
	require.Equal(t, plain.Response.Generation, unchanged.Response.Generation)

	changed, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body,
		func(response *llmprotocol.Response) error { response.ID = "chatcmpl-2"; return nil })
	require.NoError(t, err)
	require.Contains(t, string(changed.Body), `"chatcmpl-2"`)
}

func TestThePublicChatStreamFilterRenamesToolCallIDs(t *testing.T) {
	stream := `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Reading it."},"finish_reason":null}]}

data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"` + longToolCallID + `","type":"function","function":{"name":"read","arguments":"{\"path\":"}}]},"finish_reason":null}]}

data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"a.md\"}"}}]},"finish_reason":"tool_calls"}]}

data: [DONE]

`
	filter := NewBuiltinEngine().NewChatPublicStreamFilter(false)
	filter.SetToolCallIDMapper(func(id string) string {
		if id == longToolCallID {
			return "call_short"
		}
		return id
	})
	output, err := filter.Push([]byte(stream))
	require.NoError(t, err)
	tail, err := filter.Finalize()
	require.NoError(t, err)
	public := string(output) + string(tail)
	require.Contains(t, public, `"id":"call_short"`)
	require.NotContains(t, public, "CiQBjz1rX")
	require.Contains(t, public, `"arguments":"\"a.md\"}"`, "the call's argument fragments still follow it")
	require.Contains(t, public, `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Reading it."},"finish_reason":null}]}`,
		"a frame without tool calls keeps its bytes")
}
