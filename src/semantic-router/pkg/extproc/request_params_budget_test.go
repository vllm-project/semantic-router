package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestDecisionReasoningBudget(t *testing.T) {
	router := newReasoningRouter(config.ReasoningConfig{}, nil, nil)
	payload, err := config.NewStructuredPayload(map[string]any{"reasoning_budget_tokens": 256})
	require.NoError(t, err)
	decision := config.Decision{Plugins: []config.DecisionPlugin{{Type: "request_params", Configuration: payload}}}
	ctx := &RequestContext{VSRSelectedDecision: &decision}
	for _, tc := range []struct {
		name, provider, body string
		want                 any
	}{
		{"configured", "vllm", `{}`, 256.0},
		{"caller lower", "vllm", `{"reasoning_budget_tokens":64}`, 64.0},
		{"caller higher", "vllm", `{"reasoning_budget_tokens":512}`, 256.0},
		{"native lower", "vllm", `{"thinking_token_budget":128}`, 128.0},
		{"disabled", "vllm", `{"chat_template_kwargs":{"enable_thinking":false}}`, nil},
		{"unsupported", "openai", `{}`, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dispatch := &providerDispatch{
				logicalModel: "local", targetFormat: llmprotocol.OpenAIChatV1,
				useReasoning: true, profile: &config.ProviderProfile{Type: tc.provider},
			}
			body, err := router.adaptProviderRequest([]byte(tc.body), dispatch, ctx)
			require.NoError(t, err)
			request := unmarshalReasoningRequest(t, body)
			require.Equal(t, tc.want, request["thinking_token_budget"])
			require.NotContains(t, request, "reasoning_budget_tokens")
		})
	}
}

func budgetHarnessConfig(cfg string) string {
	return strings.Replace(withWindowModels(cfg), "      - name: fitwindow\n        priority: 200",
		`      - name: fitwindow
        priority: 200
        plugins:
          - type: request_params
            configuration: {max_tokens_limit: 2000, default_max_tokens: 2000, reasoning_budget_tokens: 1900}`, 1)
}

func TestServedDecisionReasoningBudget(t *testing.T) {
	h := newServedModelHarness(t, budgetHarnessConfig)
	send := func(extra string, words int) map[string]any {
		resp := h.send(t, "/v1/chat/completions", fmt.Sprintf(`{"model":"vllm-sr/auto",%s"messages":[{"role":"user","content":%q}]}`,
			extra, windowPrompt("FITWINDOW", words)))
		require.Equal(t, http.StatusOK, resp.status, string(resp.body))
		require.Equal(t, []string{"window-model"}, resp.called)
		return resp.bodies[0]
	}
	body := send("", 3)
	require.Equal(t, int64(2000), sentOutputLimit(t, body))
	require.Equal(t, 1900.0, body["thinking_token_budget"])
	require.NotContains(t, body, "reasoning_budget_tokens")

	for _, tc := range []struct {
		fields           string
		total, reasoning int64
	}{
		{`"max_tokens":8192,`, 2000, 1900},
		{`"max_completion_tokens":512,`, 512, 511},
		{`"max_tokens":512,"reasoning_budget_tokens":128,`, 512, 128},
		{`"max_tokens":1,`, 1, 0},
	} {
		body = send(tc.fields, 3)
		require.Equal(t, tc.total, sentOutputLimit(t, body))
		require.Equal(t, float64(tc.reasoning), body["thinking_token_budget"])
	}

	body = send(`"max_tokens":2000,`, 2200)
	total := sentOutputLimit(t, body)
	require.Less(t, total, int64(1800))
	require.Equal(t, float64(total-1), body["thinking_token_budget"])
}
