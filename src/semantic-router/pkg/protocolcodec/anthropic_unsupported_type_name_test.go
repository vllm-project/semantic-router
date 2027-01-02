package protocolcodec

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// The refusal has to name the block, or the log cannot say which of the many
// block types a client sent.
func TestAnthropicUnsupportedContentNamesTheType(t *testing.T) {
	body := []byte(`{"model":"m","max_tokens":64,"messages":[
		{"role":"user","content":"find a tool"},
		{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"ToolSearch","input":{"query":"notebook"}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"search_result","source":"notes","title":"Notes","content":[]}]}]}]}`)
	_, _, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, body)
	require.ErrorContains(t, err, `Anthropic content type "search_result" is unsupported`)
}
