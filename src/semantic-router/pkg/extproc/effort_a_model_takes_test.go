package extproc

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// effortRouter serves one model over one API, with settings of its own. A
// decision gives a model with a reasoning family the effort low.
func effortRouter(t *testing.T, format, settings string) *OpenAIRouter {
	t.Helper()
	provider, ref := "openai-compatible", ""
	if format == "messages" {
		provider = "anthropic-compatible"
	}
	if strings.Contains(settings, "family") {
		ref = ", use_reasoning: true, reasoning_effort: low"
	}
	return dispatchPluginsRouter(t, fmt.Sprintf(`
version: v0.5
providers:
  models:
    - {name: model, api_format: %s, %sbackend_refs: [{provider: %s, endpoint: "http://127.0.0.1:8000/v1"}]}
recipes:
  - name: default
    decisions:
      - {name: all, rules: {operator: AND, conditions: []}, modelRefs: [{model: model%s}]}
`, format, settings, provider, ref))
}

// A gateway refuses an effort that its model doesn't have. The model gets the
// nearest one, the higher of two, with no reasoning family, and the Router reports
// the effort it sent.
func TestAModelIsAskedForAnEffortItTakes(t *testing.T) {
	deepseek, mistral := "[none, low, high, max]", "[low, medium, high]"
	qwen, grok := "[low, medium, xhigh]", "[minimal, low, medium, high, xhigh]"
	for _, test := range []struct{ takes, asked, sent string }{
		{deepseek, "none", "none"},
		{deepseek, "minimal", "low"},
		{deepseek, "medium", "high"}, // as DeepSeek's own API takes it
		{deepseek, "xhigh", "max"},
		{deepseek, "max", "max"},
		{mistral, "none", "low"}, // It always thinks, at high if nobody says less.
		{mistral, "max", "high"},
		{qwen, "minimal", "low"},
		{qwen, "high", "xhigh"},
		{"[high, low]", "none", "low"}, // in any order
		{"[high, low]", "medium", "high"},
		{grok, "none", "minimal"},
		{grok, "max", "xhigh"},
		{"[none, high]", "minimal", "high"}, // Whoever asks for thinking gets some.
		{"[none]", "high", "none"},
		{"", "medium", "medium"},
	} {
		settings := ""
		if test.takes != "" {
			settings = "reasoning_efforts: " + test.takes + ", "
		}
		for format, body := range map[string]string{
			"openai":    `{"model":"vllm-sr/auto","reasoning_effort":%q,"messages":[{"role":"user","content":"Hi."}]}`,
			"responses": `{"model":"vllm-sr/auto","reasoning_effort":%q,"messages":[{"role":"user","content":"Hi."}]}`,
		} {
			response, ctx := sendThroughPlugins(t, effortRouter(t, format, settings), "/v1/chat/completions", fmt.Sprintf(body, test.asked))
			sent := forwardedJSON(t, response)
			effort := sent["reasoning_effort"]
			if format == "responses" {
				effort = sent["reasoning"].(map[string]any)["effort"]
			}
			require.Equal(t, test.sent, effort, "%s asked for %s", test.takes, test.asked)
			require.Equal(t, test.sent, ctx.dispatchReasoningEffort)
		}
	}
}

// A Messages client turns thinking off by a mode. To a model whose efforts are
// known that is none, or its lowest effort. A family's own switch comes first, and
// a model of which nothing is known has none.
func TestThinkingOffIsAnEffortToAModelWithoutASwitch(t *testing.T) {
	const body = `{"model":"vllm-sr/auto","max_tokens":64,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"A title, please."}]}`
	for _, format := range []string{"openai", "responses"} {
		for settings, want := range map[string]any{
			"reasoning_efforts: [none, low, high, max], ":                              "none",
			"reasoning_efforts: [low, medium, high], ":                                 "low",
			"reasoning_efforts: [low, medium, xhigh], reasoning: {family: grok-4.6}, ": "low",
			"reasoning_efforts: [none, low, high], reasoning: {family: hunyuan-hy3}, ": nil,
			"": "refused",
		} {
			response, ctx := sendThroughPlugins(t, effortRouter(t, format, settings), "/v1/messages", body)
			if want == "refused" {
				requireRefused(t, response, "has no configured reasoning-off control")
				continue
			}
			sent := forwardedJSON(t, response)
			effort := sent["reasoning_effort"]
			if reasoning, ok := sent["reasoning"].(map[string]any); ok {
				effort = reasoning["effort"]
			}
			require.Equal(t, want, effort, "%s %s", format, settings)
			require.True(t, omitCrossFormatReasoning(ctx, ctx.TargetFormat), "a client that turned thinking off sees none")
		}
	}
}

// The Messages API has no effort below low. A Claude that can stop thinking does
// so for none, and any other thinks as little as it can.
func TestAClaudeIsAskedForAnEffortOfItsAPI(t *testing.T) {
	for _, test := range []struct{ settings, asked, effort, thinking string }{
		{"", "none", "low", ""},
		{"", "minimal", "low", ""},
		{"", "xhigh", "xhigh", ""},
		{"reasoning_efforts: [low, medium, high], ", "xhigh", "high", ""},
		{"reasoning: {family: claude-effort-opt-in}, ", "none", "", "disabled"},
		{"reasoning: {family: claude-effort-always-on}, ", "none", "low", ""},
	} {
		router := effortRouter(t, "messages", test.settings)
		response, _ := sendThroughPlugins(t, router, "/v1/chat/completions",
			fmt.Sprintf(`{"model":"model","max_completion_tokens":64,"reasoning_effort":%q,"messages":[{"role":"user","content":"Hi."}]}`, test.asked))
		sent := forwardedJSON(t, response)
		output, _ := sent["output_config"].(map[string]any)
		thinking, _ := sent["thinking"].(map[string]any)
		require.Equal(t, test.effort, fmt.Sprint(firstNonNil(output["effort"], "")), "%+v", test)
		require.Equal(t, test.thinking, fmt.Sprint(firstNonNil(thinking["type"], "")), "%+v", test)
	}
}

func firstNonNil(values ...any) any {
	for _, value := range values {
		if value != nil {
			return value
		}
	}
	return nil
}

// A ladder climbs only to efforts that the model takes.
func TestALadderKnowsTheEffortsAModelTakes(t *testing.T) {
	router := effortRouter(t, "openai", "reasoning: {family: grok-4.6}, reasoning_efforts: [none, low, high], ")
	require.Equal(t, []string{"low", "high"}, router.acceptedEfforts("model"))
}
