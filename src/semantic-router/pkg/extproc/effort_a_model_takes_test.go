package extproc

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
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

// A Chat and a Responses client turn thinking off by the effort none. A model can take
// that and think all the same, so one whose reasoning family has a switch gets the
// switch, as for a Messages client. A decision that has the say overrules them.
func TestNoneIsTheSwitchOfAModelThatHasOne(t *testing.T) {
	asks := map[string]string{
		"/v1/messages":         `{"model":%q,"max_tokens":64,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Hi."}]}`,
		"/v1/chat/completions": `{"model":%q,"reasoning_effort":"none","messages":[{"role":"user","content":"Hi."}]}`,
		"/v1/responses":        `{"model":%q,"reasoning":{"effort":"none"},"input":"Hi."}`,
	}
	const switched = `{"chat_template_kwargs":{"enable_thinking":false}}`
	for _, tc := range []struct{ name, model, off, on string }{
		{"a switch", "openai, reasoning: {family: glm}", switched, `{"chat_template_kwargs":{"enable_thinking":true}}`},
		{"a switch, and none isn't among its efforts", "openai, reasoning_efforts: [low, high], reasoning: {family: glm}", switched, `{"chat_template_kwargs":{"enable_thinking":true}}`},
		{"a switch beside its efforts", "openai, reasoning: {family: qwen3.8}", switched, `{"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"}}`},
		{"a switch on the Responses API", "responses, reasoning: {family: qwen3.8}", switched, `{"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"}}`},
		{"a word of its own", "openai, reasoning: {family: hunyuan-hy3}", `{"chat_template_kwargs":{"reasoning_effort":"no_think"}}`, `{"chat_template_kwargs":{"reasoning_effort":"high"}}`},
		{"none itself", "openai, reasoning_efforts: [none, low, high]", `{"reasoning_effort":"none"}`, `{"reasoning_effort":"none"}`},
		{"no way", "openai, reasoning_efforts: [low, high]", `{"reasoning_effort":"low"}`, `{"reasoning_effort":"low"}`},
		{"no way in its family", "openai, reasoning_efforts: [low, high], reasoning: {family: grok-4.6}", `{"reasoning_effort":"low"}`, `{"chat_template_kwargs":{"reasoning_effort":"high"}}`},
	} {
		ref := "{model: model}"
		if strings.Contains(tc.model, "family") {
			ref = "{model: model, use_reasoning: true}"
		}
		for _, policy := range []string{"never", "when_client_unset", "always"} {
			router := dispatchPluginsRouter(t, fmt.Sprintf(`
version: v0.5
providers:
  defaults: {reasoning_effort_policy: %s}
  models:
    - {name: model, api_format: %s, backend_refs: [{provider: openai-compatible, endpoint: "http://127.0.0.1:8000/v1"}]}
recipes:
  - name: default
    decisions:
      - {name: all, rules: {operator: AND, conditions: []}, modelRefs: [%s]}
`, policy, tc.model, ref))
			for path, body := range asks {
				for _, asked := range []string{"vllm-sr/auto", "model"} {
					response, ctx := sendThroughPlugins(t, router, path, fmt.Sprintf(body, asked))
					sent, want, name := map[string]any{}, tc.off, fmt.Sprintf("%s, %s, %s to %s", tc.name, policy, path, asked)
					for member, value := range forwardedJSON(t, response) {
						if member == "reasoning_effort" || member == "chat_template_kwargs" {
							sent[member] = value
						}
					}
					overruled := policy == "always" && asked != "model" && path != "/v1/messages"
					if overruled {
						want = tc.on
					}
					got, err := json.Marshal(sent)
					require.NoError(t, err)
					require.JSONEq(t, want, string(got), name)
					noWay := strings.HasPrefix(tc.name, "no way")
					if want == tc.off && tc.off != tc.on && !noWay {
						require.Equal(t, "off", ctx.VSRReasoningMode, name)
					}
					told := slices.ContainsFunc(ctx.ProtocolDiagnostics, func(d llmprotocol.Diagnostic) bool { return strings.HasPrefix(d.Reason, "no way is known") })
					require.Equal(t, noWay, told, name)
				}
			}
		}
	}
}

// The Messages API has a mode for it, whatever switch a model's family has. And none stays
// where it is how the family turns thinking off.
func TestNoneIsNoSwitch(t *testing.T) {
	for format, want := range map[string][2]string{
		"messages": {"qwen3.8", "thinking.type=disabled"},
		"openai":   {"gpt-5.6", "reasoning_effort=none"},
	} {
		response, _ := sendThroughPlugins(t, effortRouter(t, format, "reasoning: {family: "+want[0]+"}, "), "/v1/chat/completions",
			`{"model":"model","reasoning_effort":"none","messages":[{"role":"user","content":"Hi."}]}`)
		require.Equal(t, want[1], askedToThink(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()), format)
	}
}

// The Messages API has no effort below low. A Claude that is known to stop thinking, by
// its family or without one by its efforts, does so for none. Any other thinks as little
// as it can, and the client hears of it.
func TestAClaudeIsAskedForAnEffortOfItsAPI(t *testing.T) {
	for _, test := range []struct{ settings, asked, effort, thinking string }{
		{"", "none", "low", ""},
		{"", "minimal", "low", ""},
		{"", "xhigh", "xhigh", ""},
		{"reasoning_efforts: [low, medium, high], ", "xhigh", "high", ""},
		{"reasoning: {family: claude-effort-opt-in}, ", "none", "", "disabled"},
		{"reasoning: {family: claude-effort-always-on}, ", "none", "low", ""},
		{"reasoning_efforts: [none, low, medium, high], ", "none", "", "disabled"},
		{"reasoning_efforts: [none, low, medium, high], ", "minimal", "low", ""},
		{"reasoning_efforts: [none, low, medium, high], ", "xhigh", "high", ""},
		{"reasoning_efforts: [low, medium, high], ", "none", "low", ""},
		{"reasoning_efforts: [none, low, high], reasoning: {family: claude-effort-always-on}, ", "none", "low", ""},
	} {
		router := effortRouter(t, "messages", test.settings)
		response, ctx := sendThroughPlugins(t, router, "/v1/chat/completions",
			fmt.Sprintf(`{"model":"model","max_completion_tokens":64,"reasoning_effort":%q,"messages":[{"role":"user","content":"Hi."}]}`, test.asked))
		sent := forwardedJSON(t, response)
		output, _ := sent["output_config"].(map[string]any)
		thinking, _ := sent["thinking"].(map[string]any)
		require.Equal(t, test.effort, fmt.Sprint(firstNonNil(output["effort"], "")), "%+v", test)
		require.Equal(t, test.thinking, fmt.Sprint(firstNonNil(thinking["type"], "")), "%+v", test)
		told := slices.ContainsFunc(ctx.ProtocolDiagnostics, func(d llmprotocol.Diagnostic) bool { return strings.HasPrefix(d.Reason, "no way is known") })
		require.Equal(t, test.asked == "none" && test.thinking == "", told, "%+v", test)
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
