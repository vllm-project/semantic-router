package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"
)

// A provider finds a prompt in its cache by its bytes. So a block of a message goes out
// the same way each time: its members sorted, those that an API wants there even when they
// are empty, and what was kept as raw JSON without its white space and with HTML escaped.
func TestBlocksGoOutWithTheirRequiredMembers(t *testing.T) {
	for _, tc := range []struct {
		block json.Marshaler
		want  string
	}{
		{anthropicContentWire{Type: "text"}, `{"text":"","type":"text"}`},
		{anthropicContentWire{Type: "text", Text: "a < b", CacheControl: &anthropicCacheControlWire{Type: "ephemeral"}}, `{"cache_control":{"type":"ephemeral"},"text":"a \u003c b","type":"text"}`},
		{anthropicContentWire{Type: "thinking"}, `{"thinking":"","type":"thinking"}`},
		{anthropicContentWire{Type: "thinking", signed: true}, `{"signature":"","thinking":"","type":"thinking"}`},
		{anthropicContentWire{Type: "redacted_thinking"}, `{"data":"","type":"redacted_thinking"}`},
		{anthropicContentWire{Type: "tool_use", ID: "c", Name: "n", Input: json.RawMessage(`{ "b": 1, "a": "<&>" }`)}, `{"id":"c","input":{"b":1,"a":"\u003c\u0026\u003e"},"name":"n","type":"tool_use"}`},
		{anthropicContentWire{Type: "tool_result", ToolUseID: "c"}, `{"tool_use_id":"c","type":"tool_result"}`},
		{anthropicContentWire{Type: "server_tool_use", raw: json.RawMessage(`{"type": "server_tool_use", "a": "<"}`)}, `{"type":"server_tool_use","a":"\u003c"}`},
		{responsesItemWire{Type: "message", Role: "user"}, `{"content":[],"role":"user","type":"message"}`},
		{responsesItemWire{Type: "function_call", CallID: "c", Name: "n"}, `{"arguments":"","call_id":"c","name":"n","type":"function_call"}`},
		{responsesItemWire{Type: "custom_tool_call", CallID: "c", Name: "n"}, `{"call_id":"c","input":"","name":"n","type":"custom_tool_call"}`},
		{responsesItemWire{Type: "function_call_output", CallID: "c", Output: json.RawMessage(`"out"`)}, `{"call_id":"c","output":"out","type":"function_call_output"}`},
		{responsesItemWire{Type: "reasoning", EncryptedContent: json.RawMessage(`"e"`)}, `{"encrypted_content":"e","summary":[],"type":"reasoning"}`},
		{responsesItemWire{Type: "image_generation_call", ID: "i"}, `{"id":"i","result":null,"type":"image_generation_call"}`},
		{responsesItemWire{Type: "web_search_call", raw: json.RawMessage(`{"type": "web_search_call"}`)}, `{"type":"web_search_call"}`},
		{responsesContentWire{Type: "input_text"}, `{"text":"","type":"input_text"}`},
		{responsesContentWire{Type: "output_text", Text: "a"}, `{"annotations":[],"text":"a","type":"output_text"}`},
		{responsesContentWire{Type: "refusal"}, `{"refusal":"","type":"refusal"}`},
		{responsesContentWire{Type: "reasoning_text"}, `{"text":"","type":"reasoning_text"}`},
		{responsesContentWire{Type: "summary_text"}, `{"text":"","type":"summary_text"}`},
		{responsesContentWire{Type: "input_image", ImageURL: "u"}, `{"image_url":"u","type":"input_image"}`},
	} {
		got, err := json.Marshal(tc.block)
		require.NoError(t, err)
		require.Equal(t, tc.want, string(got))
		got, err = marshalWire([]any{tc.block, tc.block})
		require.NoError(t, err)
		require.Equal(t, "["+tc.want+","+tc.want+"]", string(got))
	}
}
