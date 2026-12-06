package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

const serverToolHistory = `{"model":"claude","max_tokens":256,
 "tools":[{"type":"web_fetch_20250910","name":"web_fetch","max_uses":2},
          {"type":"code_execution_20250522","name":"code_execution"},
          {"name":"lookup","input_schema":{"type":"object"}}],
 "messages":[
  {"role":"user","content":"read the page"},
  {"role":"assistant","content":[
    {"type":"server_tool_use","id":"srvtoolu_1","name":"web_fetch","input":{"url":"https://example.com/in"}},
    {"type":"web_fetch_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"web_fetch_result","url":"https://example.com/in","content":{"type":"document","source":{"type":"text","media_type":"text/plain","data":"SECRET-PAGE"}}}},
    {"type":"server_tool_use","id":"srvtoolu_2","name":"code_execution","input":{"code":"print(1)"}},
    {"type":"code_execution_tool_result","tool_use_id":"srvtoolu_2","content":{"type":"code_execution_result","stdout":"SECRET-OUT","stderr":"","return_code":0}},
    {"type":"tool_use","id":"toolu_1","name":"lookup","input":{}}]},
  {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"SECRET-CLIENT-TOOL"}]}]}`

func decodeServerToolHistory(t *testing.T) llmprotocol.Request {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(serverToolHistory))
	require.NoError(t, err)
	return request
}

func storedReplayBody(t *testing.T, request llmprotocol.Request) string {
	t.Helper()
	stored, err := cache.MarshalSemanticRequest(request)
	require.NoError(t, err)
	return string(stored)
}

func TestReplaySafeRequestRemovesServerToolOutput(t *testing.T) {
	request := decodeServerToolHistory(t)
	stored := storedReplayBody(t, replaySafeSemanticRequest(request))

	for _, secret := range []string{"SECRET-PAGE", "SECRET-OUT", "SECRET-CLIENT-TOOL"} {
		require.NotContains(t, stored, secret)
	}
	for _, kept := range []string{"web_fetch_tool_result", "code_execution_tool_result", "srvtoolu_1", "srvtoolu_2"} {
		require.Contains(t, stored, kept)
	}
}

func TestReplaySafeRequestKeepsTheServerToolCall(t *testing.T) {
	stored := storedReplayBody(t, replaySafeSemanticRequest(decodeServerToolHistory(t)))

	require.Contains(t, stored, "https://example.com/in")
	require.Contains(t, stored, "print(1)")
}

func TestReplaySafeRequestLeavesTheProviderRequestAlone(t *testing.T) {
	request := decodeServerToolHistory(t)
	replaySafeSemanticRequest(request)

	require.Contains(t, storedReplayBody(t, request), "SECRET-PAGE")
}

func TestReplaySafeContentsEmptiesAServerToolBlockItCannotRead(t *testing.T) {
	contents := []llmprotocol.Content{{Kind: llmprotocol.ContentServerTool, Raw: []byte(`{"type":"web_fetch_tool_result",`)}}

	sanitized := replaySafeContents(contents)

	require.Empty(t, strings.TrimSpace(string(sanitized[0].Raw)))
}
