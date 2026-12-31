package extproc

import (
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// askedToThink is what a provider's request says of thinking.
func askedToThink(body []byte) string {
	var says []string
	for _, member := range []string{
		"thinking.type", "thinking.budget_tokens", "output_config.effort", "reasoning.effort", "reasoning_effort",
		"thinking_token_budget", "reasoning_budget_tokens", "chat_template_kwargs",
	} {
		if value := gjson.GetBytes(body, member); value.Exists() {
			says = append(says, member+"="+value.String())
		}
	}
	return strings.Join(says, " ")
}

// A client can say how much to think by a number of tokens. Most models take an effort
// and refuse a number, and each gets what it takes.
func TestAThinkingBudgetGoesTheWayItsModelHas(t *testing.T) {
	const refused, budgeted = "refused", "thinking.type=enabled thinking.budget_tokens=2048"
	const approximated, dropped = llmprotocol.DiagnosticApproximated, llmprotocol.DiagnosticDropped
	asks := map[string]string{
		"/v1/messages":         `{"model":%q,"max_tokens":9000,"thinking":{"type":"enabled","budget_tokens":2048},"messages":[{"role":"user","content":"Hi."}]}`,
		"/v1/chat/completions": `{"model":%q,"max_tokens":9000,"reasoning_budget_tokens":2048,"messages":[{"role":"user","content":"Hi."}]}`,
	}
	for _, tc := range []struct {
		name, model, sent string
		warns             llmprotocol.DiagnosticAction
		decided           string // by a decision that has the say
	}{
		{"efforts of its own", "openai, reasoning_efforts: [none, low, high, max]", "reasoning_effort=low", approximated, ""},
		{"efforts of its family", "openai, reasoning: {family: grok-4.6}", "reasoning_effort=low", approximated, `chat_template_kwargs={"reasoning_effort":"high"}`},
		{"efforts on the Responses API", "responses, reasoning: {family: gpt-5.6}", "reasoning.effort=low", approximated, "reasoning.effort=high"},
		{"a switch alone", "openai, reasoning: {family: glm}", refused, dropped, `chat_template_kwargs={"enable_thinking":true}`},
		{"none alone", "openai, reasoning_efforts: [none]", refused, dropped, ""},
		{"nothing that is known", "openai", refused, dropped, ""},
		{"nothing that is known on the Responses API", "responses", refused, dropped, ""},
		{"a vLLM server", "vllm", "thinking_token_budget=2048", "", ""},
		{"a Claude that thinks by an effort", "messages, reasoning: {family: claude-effort-adaptive}", "thinking.type=adaptive output_config.effort=low", approximated, "thinking.type=adaptive output_config.effort=high"},
		{"a Claude that takes a budget", "messages, reasoning: {type: reasoning_effort, parameter: effort, levels: [high], modes: [enabled, adaptive], default_mode: enabled}", budgeted, "", budgeted + " output_config.effort=high"},
		{"a Messages model without a family", "messages", budgeted, "", ""},
	} {
		format, settings, _ := strings.Cut(tc.model, ",")
		provider, ref := map[string]string{"messages": "anthropic-compatible", "responses": "openai", "vllm": "vllm"}[format], "{model: model}"
		if provider == "" {
			provider = "openai-compatible"
		}
		if format == "vllm" {
			format = "openai"
		}
		if tc.decided != "" {
			ref = "{model: model, use_reasoning: true, reasoning_effort: high}"
		}
		if tc.name == "a switch alone" {
			ref = "{model: model, use_reasoning: true}"
		}
		if settings != "" {
			settings += ","
		}
		for _, policy := range []string{"never", "when_client_unset", "always"} {
			for _, accepts := range []string{"", "reasoning_budget_tokens"} {
				router := dispatchPluginsRouter(t, fmt.Sprintf(`
version: v0.5
providers:
  defaults: {reasoning_effort_policy: %s}
  models:
    - {name: model, api_format: %s, %s backend_refs: [{provider: %s, endpoint: "http://127.0.0.1:8000/v1"}]}
recipes:
  - name: default
    decisions:
      - {name: all, rules: {operator: AND, conditions: []}, modelRefs: [%s]}
global:
  router: {allow_lossy_translation: [%s]}
`, policy, format, settings, provider, ref, accepts))
				for path, body := range asks {
					for _, asked := range []string{"vllm-sr/auto", "model"} {
						name := fmt.Sprintf("%s, %s, %s to %s, accepts %q", tc.name, policy, path, asked, accepts)
						response, ctx := sendThroughPlugins(t, router, path, fmt.Sprintf(body, asked))
						want, warns := tc.sent, tc.warns
						if tc.decided != "" && policy == "always" && asked != "model" {
							want, warns = tc.decided, ""
						}
						if want == refused {
							if accepts == "" {
								requireRefused(t, response, "reasoning_budget_tokens")
								continue
							}
							want = ""
						}
						require.Equal(t, want, askedToThink(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()), name)
						var told []llmprotocol.DiagnosticAction
						for _, diagnostic := range ctx.ProtocolDiagnostics {
							if diagnostic.Field == "reasoning_budget_tokens" {
								told = append(told, diagnostic.Action)
							}
						}
						if warns == "" {
							require.Empty(t, told, name)
						} else {
							require.Equal(t, []llmprotocol.DiagnosticAction{warns}, told, name)
						}
						if policy != "always" && ctx.dispatchReasoningEffort != "" {
							require.Equal(t, "client", reasoningEffortSource(ctx), name)
						}
					}
				}
			}
		}
	}
}

// A model is asked for a level that it has, be that from its own list or its family's.
func TestAThinkingBudgetIsALevelThatTheModelHas(t *testing.T) {
	const body = `{"model":"model","max_tokens":64000,"thinking":{"type":"enabled","budget_tokens":%d},"messages":[{"role":"user","content":"Hi."}]}`
	for settings, efforts := range map[string]map[int]string{
		"reasoning_efforts: [low, medium, xhigh], ": {1024: "low", 8192: "medium", 16384: "xhigh", 32000: "xhigh"},
		"reasoning: {family: grok-4.6}, ":           {1024: "low", 8192: "medium", 16384: "high", 32000: "xhigh"},
	} {
		for budget, effort := range efforts {
			response, _ := sendThroughPlugins(t, effortRouter(t, "openai", settings), "/v1/messages", fmt.Sprintf(body, budget))
			require.Equal(t, "reasoning_effort="+effort, askedToThink(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()), "%s%d", settings, budget)
		}
	}
}

// An effort beside the budget says it better.
func TestAnEffortBesideAThinkingBudgetStays(t *testing.T) {
	for path, body := range map[string]string{
		"/v1/messages":         `{"model":"vllm-sr/auto","max_tokens":9000,"thinking":{"type":"enabled","budget_tokens":2048},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"Hi."}]}`,
		"/v1/chat/completions": `{"model":"vllm-sr/auto","reasoning_effort":"high","reasoning_budget_tokens":2048,"messages":[{"role":"user","content":"Hi."}]}`,
	} {
		response, _ := sendThroughPlugins(t, effortRouter(t, "openai", "reasoning_efforts: [low, high], "), path, body)
		require.Equal(t, "reasoning_effort=high", askedToThink(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()), path)
	}
}

// A budget is no reason to pass a model over: the recorded sessions of OpenClaw and Pi go
// to the same models with one as without, the steps of their tool loops too.
func TestAThinkingBudgetKeepsTheModelsOfASession(t *testing.T) {
	edits := []func(string) string{
		replacing(t, "{name: open,", "{name: open, reasoning_efforts: [low, medium, high],"),
		replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: never"),
		replacing(t, "- name: agent\n", `- name: agent
    signals: {keywords: [{name: tests, operator: OR, keywords: [test, tests, fix], case_sensitive: false}]}
`), replacing(t, "    decisions:\n", `    decisions:
      - {name: tests, priority: 2, rules: {operator: AND, conditions: [{type: keyword, name: tests}]}, modelRefs: [{model: other}, {model: claude}]}
`),
	}
	went := func(recording harnessRecording, budget int) (models, efforts []string) {
		v := newViewer(t, "{model: open}, {model: claude}", edits...)
		v.answers = func(w http.ResponseWriter, model string, _ []byte) bool {
			w.Header().Set("Content-Type", "application/json")
			answer := `{"id":"1","type":"message","role":"assistant","model":"m","content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn","usage":{"input_tokens":9,"output_tokens":2}}`
			if model == "open" {
				answer = `{"id":"1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Done."},"finish_reason":"stop"}],"usage":{"prompt_tokens":9,"completion_tokens":2,"total_tokens":11}}`
			}
			_, _ = io.WriteString(w, answer)
			return true
		}
		for _, call := range recording.Requests {
			body, _ := sjson.SetBytes(call.Body, "stream", false)
			body, _ = sjson.DeleteBytes(body, "stream_options")
			if budget > 0 {
				body, _ = sjson.SetBytes(body, "reasoning_budget_tokens", budget)
			}
			var headers []routing.HeaderField
			for name, value := range call.Headers {
				headers = append(headers, routing.HeaderField{Name: strings.ToLower(name), Value: value})
			}
			answer := v.h.exchange(t, recording.Path, string(body), headers...)
			models = append(models, answer.header.Get("x-vsr-selected-model"))
			efforts = append(efforts, answer.header.Get("x-vsr-selected-reasoning-effort"))
			require.Less(t, answer.status, 300, "%s", answer.body)
		}
		return models, efforts
	}
	seen := 0
	for _, recording := range loadHarnessRecordings(t) {
		if recording.Client != "openclaw" && recording.Client != "pi" {
			continue
		}
		seen++
		want, _ := went(recording, 0)
		require.Contains(t, want, "open", recording.name)
		for budget, effort := range map[int]string{2048: "low", 16384: "high"} {
			models, efforts := went(recording, budget)
			require.Equal(t, want, models, "%s with %d", recording.name, budget)
			require.Equal(t, slices.Repeat([]string{effort}, len(efforts)), efforts, "%s with %d", recording.name, budget)
		}
	}
	require.Equal(t, 4, seen)
}

// The tokens of a request are counted as it will be asked.
func TestTokensAreCountedWithoutAThinkingBudgetThatAClaudeRefuses(t *testing.T) {
	v := newViewer(t, "{model: claude}")
	v.answers = func(w http.ResponseWriter, _ string, body []byte) bool {
		require.Equal(t, "thinking.type=adaptive", askedToThink(body)) // A count takes no effort.
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"input_tokens":7}`)
		return true
	}
	answer := v.h.exchange(t, "/v1/messages/count_tokens", `{"model":"claude","thinking":{"type":"enabled","budget_tokens":2048},"messages":[{"role":"user","content":"Hi."}]}`)
	require.Equal(t, http.StatusOK, answer.status)
	require.JSONEq(t, `{"input_tokens":7}`, string(answer.body))
}
