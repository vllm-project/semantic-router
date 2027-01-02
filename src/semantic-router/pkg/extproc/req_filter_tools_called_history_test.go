package extproc

import (
	"encoding/json"
	"errors"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

const calledToolHistory = `{"model":"claude","max_tokens":256,
 "tools":[{"name":"lookup","description":"Look up.","input_schema":{"type":"object"}},
          {"name":"other","description":"Other.","input_schema":{"type":"object"}}],
 "messages":[{"role":"user","content":"q"},
  {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"lookup","input":{}}]},
  {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}]}`

const noToolHistory = `{"model":"claude","max_tokens":256,
 "tools":[{"name":"lookup","description":"Look up.","input_schema":{"type":"object"}}],
 "messages":[{"role":"user","content":"q"}]}`

type encodedToolsBody struct {
	Tools      []map[string]any `json:"tools"`
	ToolChoice map[string]any   `json:"tool_choice"`
}

func encodeToolsRequest(t *testing.T, target llmprotocol.WireFormat, request llmprotocol.Request, envelope llmprotocol.Envelope) (encodedToolsBody, string) {
	t.Helper()
	encoded, err := protocolcodec.NewBuiltinEngine().EncodeRequest(target, request, envelope)
	require.NoError(t, err)
	var body encodedToolsBody
	require.NoError(t, json.Unmarshal(encoded.Body, &body))
	return body, string(encoded.Body)
}

func applyToolsToHistory(t *testing.T, router *OpenAIRouter, plugin config.ToolsPluginConfig, raw string) (llmprotocol.Request, llmprotocol.Envelope) {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(raw))
	require.NoError(t, err)
	applyTools(t, router, plugin, &request)
	return request, envelope
}

func toolNamesOf(body encodedToolsBody) []string {
	names := make([]string, 0, len(body.Tools))
	for _, tool := range body.Tools {
		names = append(names, tool["name"].(string))
	}
	return names
}

// A Messages backend refuses tool_use and tool_result blocks without a tools
// list, so a plugin that removes every tool keeps the called tools' definitions
// and forbids calling them.
func TestToolsPluginKeepsCalledToolsForMessagesHistory(t *testing.T) {
	notNeeded := toolsSelect(config.ToolsSelectModeFilter, nil)
	for name, test := range map[string]struct {
		plugin config.ToolsPluginConfig
		judge  *toolsJudge
	}{
		"selection finds no tool needed": {notNeeded, &toolsJudge{need: 0}},
		"selection fails and strips": {
			toolsSelect(config.ToolsSelectModeFilter, func(s *config.ToolsSelectConfig) { s.OnError = config.ToolsSelectOnErrorStrip }),
			&toolsJudge{err: errors.New("judge down")},
		},
		"policy none keeps history":      {config.ToolsPluginConfig{Enabled: true, Policy: &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeNone}}, &toolsJudge{}},
		"policy filtered allows nothing": {config.ToolsPluginConfig{Enabled: true, Policy: &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeFiltered, AllowTools: []string{"missing"}}}, &toolsJudge{}},
	} {
		t.Run(name, func(t *testing.T) {
			request, envelope := applyToolsToHistory(t, toolsRouter(test.judge), test.plugin, calledToolHistory)
			body, _ := encodeToolsRequest(t, llmprotocol.AnthropicMessagesV1, request, envelope)
			require.Equal(t, []string{"lookup"}, toolNamesOf(body))
			require.Equal(t, map[string]any{"type": "none"}, body.ToolChoice)
		})
	}
}

func TestToolsPluginKeepsCalledToolsWhenTrustedFactsDeny(t *testing.T) {
	cfg := trustedFactsTestConfig(t, &config.TrustedFactsConfig{
		Enabled: true, Enforcement: config.TrustedEnforcementAuthoritative,
		TrustSources: []string{config.TrustedSourceRuntimeFresh}, FreshnessSeconds: 60,
		StageRoles: []string{config.TrustedStageCandidate},
	})
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(calledToolHistory))
	require.NoError(t, err)
	trustedFactsRouter(nil).applyToolsPlugin(&request, &ext_proc.ProcessingResponse{}, trustedFactsTestContext(t, cfg))

	body, _ := encodeToolsRequest(t, llmprotocol.AnthropicMessagesV1, request, envelope)
	require.Equal(t, []string{"lookup"}, toolNamesOf(body))
	require.Equal(t, map[string]any{"type": "none"}, body.ToolChoice)
}

// A Chat backend gets the same request without its tools, as for any
// tool_choice none request.
func TestToolsPluginCalledToolsStayOffChatBackends(t *testing.T) {
	request, envelope := applyToolsToHistory(t, toolsRouter(&toolsJudge{need: 0}), toolsSelect(config.ToolsSelectModeFilter, nil), calledToolHistory)
	projected, _ := llmprotocol.ProjectToolChoiceNone(request, llmprotocol.OpenAIChatV1)
	body, _ := encodeToolsRequest(t, llmprotocol.OpenAIChatV1, projected, envelope)
	require.Empty(t, body.Tools)
	require.Nil(t, body.ToolChoice)
}

func TestToolsPluginLeavesTheOtherOutcomesAlone(t *testing.T) {
	t.Run("no tool history", func(t *testing.T) {
		request, envelope := applyToolsToHistory(t, toolsRouter(&toolsJudge{need: 0}), toolsSelect(config.ToolsSelectModeFilter, nil), noToolHistory)
		body, _ := encodeToolsRequest(t, llmprotocol.AnthropicMessagesV1, request, envelope)
		require.Empty(t, body.Tools)
		require.Nil(t, body.ToolChoice)
	})
	t.Run("history stripped with the tools", func(t *testing.T) {
		plugin := config.ToolsPluginConfig{Enabled: true, Policy: &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeNone, StripToolHistory: true}}
		request, envelope := applyToolsToHistory(t, toolsRouter(&toolsJudge{}), plugin, calledToolHistory)
		body, raw := encodeToolsRequest(t, llmprotocol.AnthropicMessagesV1, request, envelope)
		require.Empty(t, body.Tools)
		require.NotContains(t, raw, "tool_use")
	})
	t.Run("another tool survives", func(t *testing.T) {
		plugin := config.ToolsPluginConfig{Enabled: true, Policy: &config.ToolsPolicyConfig{Mode: config.ToolsPolicyModeFiltered, AllowTools: []string{"other"}}}
		request, envelope := applyToolsToHistory(t, toolsRouter(&toolsJudge{}), plugin, calledToolHistory)
		body, _ := encodeToolsRequest(t, llmprotocol.AnthropicMessagesV1, request, envelope)
		require.Equal(t, []string{"other"}, toolNamesOf(body))
		require.NotEqual(t, map[string]any{"type": "none"}, body.ToolChoice)
	})
}

// Live routing applies mode none before the plugin runs, so the called tools
// have to survive that first strip.
func TestToolsPolicyNoneKeepsCalledToolsThroughRouting(t *testing.T) {
	const body = `{"model":"vllm-sr/auto","store":false,"input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"draw a cat"}]},
		{"type":"function_call","id":"fc_1","status":"completed","call_id":"call_1","name":"lookup","arguments":"{}"},
		{"type":"function_call_output","id":"fco_1","call_id":"call_1","output":"ok"}],
		"tools":[{"type":"function","name":"lookup","parameters":{"type":"object","properties":{}}}]}`
	t.Run("history kept", func(t *testing.T) {
		sent := forwardResponsesUnderToolsPolicy(t, `{mode: none}`, body)
		require.Equal(t, []string{"lookup"}, forwardedToolTypeNames(t, sent))
		require.JSONEq(t, `"none"`, string(sent["tool_choice"]))
	})
	t.Run("history stripped", func(t *testing.T) {
		sent := forwardResponsesUnderToolsPolicy(t, `{mode: none, strip_tool_history: true}`, body)
		require.Empty(t, forwardedToolTypeNames(t, sent))
		require.NotContains(t, sent, "tool_choice")
		require.NotContains(t, string(sent["input"]), "function_call")
	})
}
