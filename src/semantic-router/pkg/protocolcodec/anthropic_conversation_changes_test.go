package protocolcodec

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// changedConversation is a Messages request whose tools changed three times
// since it began: a tool search found clock, a system message offers docs by
// name and defines weather, and another takes read back. A reminder ends with
// the user's next message.
const changedConversation = `{"model":"m","max_tokens":64,
	"tools":[{"name":"read","input_schema":{"type":"object"}},
		{"name":"clock","input_schema":{"type":"object"},"defer_loading":true},
		{"name":"docs","input_schema":{"type":"object"},"defer_loading":true}],
	"messages":[
		{"role":"user","content":[{"type":"text","text":"What time is it?"}]},
		{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"tool_reference","tool_name":"clock"}]}]},
		{"role":"system","content":[{"type":"text","text":"Two tools are ready."},
			{"type":"tool_addition","tool":{"type":"tool_reference","name":"docs"}},
			{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"name":"weather","input_schema":{"type":"object"}}},"cache_control":{"type":"ephemeral"}}]},
		{"role":"assistant","content":[{"type":"text","text":"Noon."}]},
		{"role":"user","content":[{"type":"text","text":"Thanks."}]},
		{"role":"system","content":[{"type":"tool_removal","tool":{"type":"tool_reference","name":"read"}}]},
		{"role":"system","clear_at":"next_user_message","content":[{"type":"text","text":"Be brief."}]}]}`

func decodeChangedConversation(t *testing.T, body string) (llmprotocol.Request, llmprotocol.Envelope) {
	t.Helper()
	request, envelope, diagnostics, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(body))
	require.NoError(t, err)
	require.Empty(t, diagnostics)
	request.Model = "routed"
	request.Generation++
	return request, envelope
}

func toolNames(tools []llmprotocol.Tool) string {
	names := make([]string, len(tools))
	for index, tool := range tools {
		names[index] = tool.Name
	}
	return strings.Join(names, " ")
}

// Whatever asks for the request's tools sees those the model can call now.
func TestAChangedConversationHasTheToolsOfNow(t *testing.T) {
	request, _ := decodeChangedConversation(t, changedConversation)
	require.Equal(t, "clock docs weather", toolNames(request.Tools))
	require.Equal(t, "read clock docs", toolNames(request.ToolChanges.Declared))
	require.Equal(t, []string{"docs", "weather"}, request.ToolChanges.Offered, "a definition offers its tool, too")
	require.Len(t, request.Messages, 7, "a system message with nothing but changes is no message of its own")
}

// A backend that takes the changes gets each where the client put it, so
// everything before it stays as it was.
func TestAChangedConversationStaysInPlace(t *testing.T) {
	request, envelope := decodeChangedConversation(t, changedConversation)
	request.KeepConversationForms = llmprotocol.ConversationForms{DeferredTools: true, Changes: true}
	encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
	require.NoError(t, err)
	require.Empty(t, encoded.Diagnostics)
	var sent, got struct {
		Tools, Messages json.RawMessage
	}
	require.NoError(t, json.Unmarshal([]byte(changedConversation), &sent))
	require.NoError(t, json.Unmarshal(encoded.Body, &got))
	require.JSONEq(t, string(sent.Tools), string(got.Tools))
	require.JSONEq(t, string(sent.Messages), string(got.Messages))
}

// A cache boundary the Router sets on a tool of now reaches the client's own
// list of tools.
func TestAChangedConversationKeepsTheRoutersCacheBoundary(t *testing.T) {
	body := strings.Replace(changedConversation, `{"name":"read",`, `{"name":"write","input_schema":{"type":"object"}},{"name":"read",`, 1)
	request, envelope := decodeChangedConversation(t, body)
	request.KeepConversationForms = llmprotocol.ConversationForms{DeferredTools: true, Changes: true}
	require.Equal(t, "write clock docs weather", toolNames(request.Tools))
	require.True(t, llmprotocol.MarkLastCacheableTool(&request, llmprotocol.CacheDirective{Type: "ephemeral"}))
	encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
	require.NoError(t, err)
	var got struct{ Tools json.RawMessage }
	require.NoError(t, json.Unmarshal(encoded.Body, &got))
	require.JSONEq(t, `[{"name":"write","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}},
		{"name":"read","input_schema":{"type":"object"}},
		{"name":"clock","input_schema":{"type":"object"},"defer_loading":true},
		{"name":"docs","input_schema":{"type":"object"},"defer_loading":true}]`, string(got.Tools))
}

// Any other backend gets the tools of now in full and the messages without the
// blocks, once the operator accepts to lose what deferring saves.
func TestAChangedConversationIsTranslated(t *testing.T) {
	policy := llmprotocol.DefaultPolicy()
	policy.AllowedLossyFields = []string{llmprotocol.LossyFieldToolDeferLoading}
	engine, err := NewEngine(NewBuiltinRegistry(), policy)
	require.NoError(t, err)
	for _, target := range []llmprotocol.WireFormat{llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
		request, envelope := decodeChangedConversation(t, changedConversation)
		_, err := NewBuiltinEngine().EncodeRequest(target, request, envelope)
		assertProtocolError(t, err, llmprotocol.ErrorUnsupportedFeature, "unsupported_content")

		encoded, err := engine.EncodeRequest(target, request, envelope)
		require.NoError(t, err, target)
		body := string(encoded.Body)
		for _, form := range []string{"defer_loading", "tool_reference", "tool_addition", "tool_removal", "clear_at", `"read","parameters"`} {
			require.NotContains(t, body, form, target)
		}
		for _, said := range []string{"clock", "docs", "weather", "Two tools are ready.", "Be brief."} {
			require.Contains(t, body, said, target)
		}
		require.True(t, hasDiagnostic(encoded.Diagnostics, "tools.defer_loading", llmprotocol.DiagnosticDropped), "%s: %+v", target, encoded.Diagnostics)
		require.True(t, hasDiagnostic(encoded.Diagnostics, "messages[].clear_at", llmprotocol.DiagnosticApproximated), "%s: %+v", target, encoded.Diagnostics)
	}
}

// Once a filter has taken a tool out, the client's blocks would offer it again.
// The tools of now go out instead, and docs, which a block had offered, no
// longer waits for one.
func TestAChangedConversationGivesWayToAFilter(t *testing.T) {
	request, envelope := decodeChangedConversation(t, changedConversation)
	request.KeepConversationForms = llmprotocol.ConversationForms{DeferredTools: true, Changes: true}
	request.Tools = request.Tools[:2]
	encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.AnthropicMessagesV1, request, envelope)
	require.NoError(t, err)
	body := string(encoded.Body)
	require.NotContains(t, body, "tool_addition")
	require.NotContains(t, body, "weather")
	require.JSONEq(t, `[{"name":"clock","input_schema":{"type":"object"},"defer_loading":true},{"name":"docs","input_schema":{"type":"object"}}]`, toolsOf(t, encoded.Body))
}

func toolsOf(t *testing.T, body []byte) string {
	t.Helper()
	var wire struct {
		Tools json.RawMessage `json:"tools"`
	}
	require.NoError(t, json.Unmarshal(body, &wire))
	return string(wire.Tools)
}

func TestToolChangesFollowTheirOrder(t *testing.T) {
	change := func(kind, tool string) string { return `{"type":"tool_` + kind + `","tool":` + tool + `}` }
	named, defined := `{"type":"tool_reference","name":"read"}`, `{"type":"tool_definition","definition":{"name":"read","description":"New.","input_schema":{"type":"object"}}}`
	for name, test := range map[string]struct{ blocks, tools, described string }{
		"taken back":             {change("removal", named), "", ""},
		"taken back and offered": {change("removal", named) + "," + change("addition", named), "read", "Old."},
		"defined anew":           {change("addition", defined), "read", "New."},
		"new, back and offered":  {change("addition", defined) + "," + change("removal", named) + "," + change("addition", named), "read", "New."},
	} {
		request, _ := decodeChangedConversation(t, `{"model":"m","max_tokens":9,"tools":[{"name":"read","description":"Old.","input_schema":{"type":"object"}}],
			"messages":[{"role":"user","content":"Hi."},{"role":"system","content":[`+test.blocks+`]}]}`)
		require.Equal(t, test.tools, toolNames(request.Tools), name)
		if test.described != "" {
			require.Equal(t, test.described, request.Tools[0].Description, name)
		}
		require.Equal(t, "Old.", request.ToolChanges.Declared[0].Description, name)
	}
}

func TestAChangeOfTheConversationHasToMakeSense(t *testing.T) {
	system := func(message string) string {
		return `{"model":"m","max_tokens":9,"messages":[{"role":"user","content":"Hi."},` + message + `]}`
	}
	for name, test := range map[string]struct {
		body, code string
		kind       llmprotocol.ErrorCategory
	}{
		"an unknown tool": {system(`{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"clock"}}]}`), "tool_reference_unresolved", llmprotocol.ErrorInvalidRequest},
		"a whole toolset": {system(`{"role":"system","content":[{"type":"tool_addition","tool":{"type":"mcp_toolset_reference","server_name":"docs"}}]}`), "", ""},
		"a definition to remove": {
			system(`{"role":"system","content":[{"type":"tool_removal","tool":{"type":"tool_definition","definition":{"name":"clock","input_schema":{"type":"object"}}}}]}`), "unsupported_tool_removal", llmprotocol.ErrorUnsupportedFeature,
		},
		"a user's message that clears": {system(`{"role":"user","clear_at":"next_user_message","content":"Hi."}`), "invalid_clear_at", llmprotocol.ErrorInvalidRequest},
		"another time to clear":        {system(`{"role":"system","clear_at":"tomorrow","content":"Hi."}`), "invalid_clear_at", llmprotocol.ErrorInvalidRequest},
		"a tool deferred by a word":    {`{"model":"m","max_tokens":9,"tools":[{"name":"clock","input_schema":{"type":"object"},"defer_loading":"yes"}],"messages":[{"role":"user","content":"Hi."}]}`, "invalid_tool", llmprotocol.ErrorInvalidRequest},
	} {
		_, _, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(test.body))
		require.Error(t, err, name)
		if test.code != "" {
			assertProtocolError(t, err, test.kind, test.code)
		}
	}
}
