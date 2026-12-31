//go:build !windows

package extproc

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

// changingToolsRequest is Claude Code after a tool search found one of its
// deferred tools, and an MCP server connected.
const changingToolsRequest = `{"model":"vllm-sr/auto","max_tokens":64,
	"tools":[{"name":"ToolSearch","input_schema":{"type":"object"}},{"name":"WebFetch","input_schema":{"type":"object"},"defer_loading":true},
		{"name":"mcp__docs__search","input_schema":{"type":"object"},"defer_loading":true}],
	"messages":[{"role":"user","content":[{"type":"text","text":"Fetch it."}]},
		{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"ToolSearch","input":{}}]},
		{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"tool_reference","tool_name":"WebFetch"}]}]},
		{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"mcp__docs__search"}}]}]}`

// changingToolsRouter routes every request to the models, in their order.
func changingToolsRouter(t *testing.T, lossy string, models ...string) *OpenAIRouter {
	t.Helper()
	var entries, refs string
	for _, model := range models {
		settings := map[string]string{
			"anthropic": "api_format: messages, backend_refs: [{provider: anthropic}]",
			"marked":    "api_format: messages, prompt_cache: {automatic: true}, backend_refs: [{provider: anthropic}]",
			"gateway":   `api_format: messages, backend_refs: [{provider: anthropic-compatible, endpoint: "http://127.0.0.1:4000"}]`,
			"declared": `api_format: messages, capabilities: [chat, tools, mid_conversation_changes], ` +
				`backend_refs: [{provider: anthropic-compatible, endpoint: "http://127.0.0.1:4000"}]`,
			"deferring": `api_format: messages, capabilities: [chat, tools, deferred_tools], ` +
				`backend_refs: [{provider: anthropic-compatible, endpoint: "http://127.0.0.1:4000"}]`,
			"gpt": `api_format: responses, capabilities: [chat, tools, additional_tools], ` +
				`backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:4000/v1"}]`,
			"vllm": `api_format: openai, backend_refs: [{provider: vllm, endpoint: "http://127.0.0.1:8000/v1"}]`,
		}[model]
		entries += fmt.Sprintf("    - {name: %s, %s}\n", model, settings)
		refs += fmt.Sprintf("{model: %s},", model)
	}
	return dispatchPluginsRouter(t, fmt.Sprintf(`
version: v0.5
providers:
  models:
%s
recipes:
  - name: default
    decisions:
      - {name: agents, rules: {operator: AND, conditions: []}, modelRefs: [%s]}
global:
  router:
    allow_lossy_translation: %s
`, entries, refs, lossy))
}

// Anthropic's API, and a gateway said to take them, gets deferred tools and
// tool changes as the client sent them. Nobody has to accept a loss for that.
func TestToolChangesReachABackendThatTakesThem(t *testing.T) {
	for _, model := range []string{"anthropic", "declared"} {
		response, ctx := sendThroughPlugins(t, changingToolsRouter(t, "[]", model), "/v1/messages", changingToolsRequest)
		sent := forwardedJSON(t, response)
		var client map[string]any
		require.NoError(t, json.Unmarshal([]byte(changingToolsRequest), &client))
		require.Equal(t, client["tools"], sent["tools"], model)
		require.Equal(t, client["messages"], sent["messages"], model)
		require.Empty(t, ctx.ProtocolDiagnostics, model)
	}
}

// A gateway that takes deferred tools, but not the changes that need a beta
// header, gets the first as sent. A tool that a block offers comes in full.
func TestDeferredToolsReachAGatewayThatTakesNoToolChanges(t *testing.T) {
	response, ctx := sendThroughPlugins(t, changingToolsRouter(t, "[]", "deferring"), "/v1/messages", changingToolsRequest)
	sent := forwardedJSON(t, response)
	var waiting []string
	for _, tool := range sent["tools"].([]any) {
		if tool := tool.(map[string]any); tool["defer_loading"] == true {
			waiting = append(waiting, tool["name"].(string))
		}
	}
	require.Equal(t, []string{"WebFetch"}, waiting)
	require.Len(t, sent["tools"], 3)
	require.Len(t, sent["messages"], 3, "a system message with nothing but the block is left out")
	body, err := json.Marshal(sent["messages"])
	require.NoError(t, err)
	require.Contains(t, string(body), `"tool_name":"WebFetch"`)
	require.Empty(t, ctx.ProtocolDiagnostics)
}

// A GPT gets the tools that waited where the conversation named them, and its own
// list never changes. Nobody has to accept a loss for that.
func TestFoundToolsJoinAGPT(t *testing.T) {
	response, ctx := sendThroughPlugins(t, changingToolsRouter(t, "[]", "gpt"), "/v1/messages", changingToolsRequest)
	sent := forwardedJSON(t, response)
	names := func(tools any) []string {
		var names []string
		for _, tool := range tools.([]any) {
			names = append(names, tool.(map[string]any)["name"].(string))
		}
		return names
	}
	require.Equal(t, []string{"ToolSearch"}, names(sent["tools"]))
	input := sent["input"].([]any)
	require.Len(t, input, 4)
	require.Equal(t, "function_call_output", input[2].(map[string]any)["type"])
	last := input[3].(map[string]any)
	require.Equal(t, "additional_tools", last["type"])
	require.Equal(t, []string{"WebFetch", "mcp__docs__search"}, names(last["tools"]))
	require.Empty(t, ctx.ProtocolDiagnostics)
}

// The Router's own cache mark stands on a tool that can carry one: the API
// refuses it on a deferred tool.
func TestTheRoutersCacheMarkPassesOverDeferredTools(t *testing.T) {
	response, _ := sendThroughPlugins(t, changingToolsRouter(t, "[]", "marked"), "/v1/messages", changingToolsRequest)
	var marked []string
	for _, tool := range forwardedJSON(t, response)["tools"].([]any) {
		if tool := tool.(map[string]any); tool["cache_control"] != nil {
			marked = append(marked, tool["name"].(string))
		}
	}
	require.Equal(t, []string{"ToolSearch"}, marked)
}

// Any other backend needs the operator's word, as before, and then gets each
// tool in full.
func TestToolChangesAreTranslatedForAnyOtherBackend(t *testing.T) {
	for _, model := range []string{"gateway", "vllm"} {
		response, _ := sendThroughPlugins(t, changingToolsRouter(t, "[]", model), "/v1/messages", changingToolsRequest)
		requireRefused(t, response, "tool_reference")

		response, ctx := sendThroughPlugins(t, changingToolsRouter(t, "[tools.defer_loading]", model), "/v1/messages", changingToolsRequest)
		sent := forwardedJSON(t, response)
		require.Len(t, sent["tools"], 3, model)
		body, err := json.Marshal(sent)
		require.NoError(t, err)
		require.NotContains(t, string(body), "defer_loading", model)
		require.NotContains(t, string(body), "tool_addition", model)
		require.Contains(t, fmt.Sprint(ctx.ProtocolDiagnostics), "tools.defer_loading", model)
	}
}

// A decision with both kinds of model goes on with the one that takes them.
func TestToolChangesGoToTheModelThatTakesThem(t *testing.T) {
	for _, takes := range []string{"anthropic", "gpt"} {
		_, ctx := sendThroughPlugins(t, changingToolsRouter(t, "[]", "vllm", takes), "/v1/messages", changingToolsRequest)
		require.Equal(t, takes, ctx.VSRSelectedModel)
	}
}
