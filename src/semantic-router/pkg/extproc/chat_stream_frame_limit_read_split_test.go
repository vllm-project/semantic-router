package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A transport read can carry complete SSE frames and then one the frame limit
// rejects. What a client gets must not depend on how Envoy grouped the frames
// into reads: the accepted frames arrive first, then the Router's frame limit
// error. See #7671.

// chatContentFrame is one Chat completion chunk carrying content.
func chatContentFrame(content string) string {
	return `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":{"content":"` +
		content + `"},"logprobs":null,"finish_reason":null}]}` + "\n\n"
}

// chatOversizedFrame is a frame the default policy's SSE frame limit rejects.
func chatOversizedFrame() string {
	return "data: " + strings.Repeat("x", llmprotocol.DefaultPolicy().Limits.SSEFrameBytes+1) + "\n\n"
}

// A content frame that shares a read with an oversized frame still reaches the
// client before the Router's frame limit error.
func TestChatContentReachesTheClientBeforeTheFrameLimitError(t *testing.T) {
	content := chatContentFrame("partial")
	oversized := chatOversizedFrame()
	for _, includeUsage := range []bool{true, false} {
		name := "include_usage=false"
		if includeUsage {
			name = "include_usage=true"
		}
		t.Run(name, func(t *testing.T) {
			body := func(reads ...string) string {
				return chatUpstreamClientBody(t, llmprotocol.OpenAIChatV1, false, includeUsage, reads)
			}
			split := body(content, oversized, "")
			coalesced := body(content+oversized, "")
			require.Equal(t, split, coalesced)
			require.Contains(t, coalesced, "partial")
		})
	}
}

// A provider error event that shares a read with an oversized frame must not
// change what a Chat client gets for a tool call the filter was holding: the
// held fragment arrives once, before the error frame, whether the event and
// the oversized frame arrive together or apart.
func TestChatHeldToolFragmentDoesNotDependOnReadSplitAtFrameLimit(t *testing.T) {
	chunk := func(delta string) string {
		return `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"provider-model","choices":[{"index":0,"delta":` +
			delta + `,"finish_reason":null}]}` + "\n\n"
	}
	role := chunk(`{"role":"assistant"}`)
	fragment := chunk(`{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"a\":"}}]}`)
	event := `data: {"error":{"message":"mock provider stream failed","type":"vendor_overloaded","param":null,"code":"provider_overloaded"}}` + "\n\n"
	oversized := chatOversizedFrame()

	split := chatUpstreamClientBody(t, llmprotocol.OpenAIChatV1, false, false, []string{role, fragment, event, oversized, ""})
	coalesced := chatUpstreamClientBody(t, llmprotocol.OpenAIChatV1, false, false, []string{role, fragment, event + oversized, ""})
	require.Equal(t, 1, strings.Count(split, `"id":"call_1"`))
	require.Equal(t, 1, strings.Count(coalesced, `"id":"call_1"`))
	require.Equal(t, split, coalesced)
}
