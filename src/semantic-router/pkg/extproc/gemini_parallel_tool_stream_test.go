package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Gemini's OpenAI-compatible API streams each call of a parallel turn whole,
// one call per chunk, without "index". Every client format must receive both
// calls instead of a stream_tool_identity_mismatch failure after the first.
func TestGeminiParallelToolCallsReachEveryClientFormat(t *testing.T) {
	chunk := func(delta, finish string) string {
		return `data: {"choices":[{"delta":` + delta + finish + `,"index":0}],"created":1796707129,"id":"OJMXa9O1Kbzd4-EP67iKIA","model":"gemini-2.5-flash","object":"chat.completion.chunk"}` + "\n\n"
	}
	stream := chunk(`{"role":"assistant","tool_calls":[{"extra_content":{"google":{"thought_signature":"EqQBCqEB"}},"function":{"arguments":"{\"city\":\"Paris\"}","name":"get_weather"},"id":"call_5051723961708335007","type":"function"}]}`, "") +
		chunk(`{"role":"assistant","tool_calls":[{"function":{"arguments":"{\"city\":\"Tokyo\"}","name":"get_weather"},"id":"call_5051723961708331786","type":"function"}]}`, "") +
		chunk(`{"role":"assistant"}`, `,"finish_reason":"stop"`) + "data: [DONE]\n\n"
	for _, client := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		for _, reads := range [][]string{{stream}, strings.SplitAfter(stream, "\n\n")} {
			out := chatUpstreamClientBody(t, client, false, true, reads)
			require.NotContains(t, out, "stream_tool_identity_mismatch", "client %s", client)
			require.Contains(t, out, "Paris", "client %s", client)
			require.Contains(t, out, "Tokyo", "client %s", client)
		}
	}
}
