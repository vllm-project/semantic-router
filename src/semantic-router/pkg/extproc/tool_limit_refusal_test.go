package extproc

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/parity"
)

func toolsRequestBody(path, model string, count int) string {
	tools := make([]string, 0, count)
	for index := range count {
		if path == "/v1/messages" {
			tools = append(tools, fmt.Sprintf(`{"name":"tool_%d","input_schema":{"type":"object"}}`, index))
		} else {
			tools = append(tools, fmt.Sprintf(`{"type":"function","function":{"name":"tool_%d","parameters":{"type":"object"}}}`, index))
		}
	}
	return `{"model":"` + model + `","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"tools":[` + strings.Join(tools, ",") + `]}`
}

// A request that declares more tools than the Router accepts is refused
// before routing, and the client reads the count and the limit.
func TestATooManyToolsRefusalNamesTheCountAndTheLimit(t *testing.T) {
	limit := config.DefaultMaxToolsPerRequest
	for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
		t.Run(path, func(t *testing.T) {
			record := runClientErrorCase(t, context.Background(), path, toolsRequestBody(path, "vllm-sr/auto", limit+1), nil)
			require.Nil(t, record.Upstream)
			require.Equal(t, http.StatusBadRequest, record.Response.Status)
			require.Contains(t, string(record.Response.Body),
				fmt.Sprintf("tool limit exceeded: the request declares %d tools, and the Router accepts at most %d", limit+1, limit))
		})
	}
}

// toolLimitConfig is clientErrorsConfig with chat-model taking at most
// chatLimit tools and other-model otherLimit (0: no limit of its own), both
// candidates of the decision, and the Router admitting routerLimit (0: the
// default).
func toolLimitConfig(t *testing.T, chatLimit, otherLimit, routerLimit int) *config.RouterConfig {
	t.Helper()
	yaml := strings.Replace(clientErrorsConfig, "          - model: chat-model\n",
		"          - model: chat-model\n          - model: other-model\n", 1)
	yaml = strings.Replace(yaml, "    - name: chat-model\n      api_format: chat_completions\n",
		fmt.Sprintf("    - name: chat-model\n      api_format: chat_completions\n      max_tools: %d\n", chatLimit), 1)
	if otherLimit > 0 {
		yaml = strings.Replace(yaml, "    - name: other-model\n      api_format: chat_completions\n",
			fmt.Sprintf("    - name: other-model\n      api_format: chat_completions\n      max_tools: %d\n", otherLimit), 1)
	}
	if routerLimit > 0 {
		yaml = strings.Replace(yaml, "global:\n", fmt.Sprintf("global:\n  router:\n    max_tools_per_request: %d\n", routerLimit), 1)
	}
	cfg, err := config.ParseYAMLBytes([]byte(yaml))
	require.NoError(t, err)
	require.Equal(t, chatLimit, cfg.ModelConfig["chat-model"].MaxTools)
	return cfg
}

func runToolLimitCase(t *testing.T, cfg *config.RouterConfig, model string, tools int) *parity.Record {
	t.Helper()
	record := parity.NewRecorder(newParityRouter(t, cfg), routing.DefaultOptions).Run(context.Background(), parity.Case{
		Name: t.Name(),
		Request: parity.CaseRequest{
			Method: "POST", Path: "/v1/chat/completions",
			Headers: [][]string{{"content-type", "application/json"}}, Body: toolsRequestBody("/v1/chat/completions", model, tools),
		},
		Upstream: chatBackendReply(`{"id":"c1","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`),
	})
	require.Empty(t, record.Error)
	require.NotNil(t, record.Response)
	return record
}

// global.router.max_tools_per_request raises the Router's limit: a request
// with more tools than the default reaches the backend, and one beyond the
// setting is refused with it.
func TestTheRouterAdmitsAsManyToolsAsItsSettingAllows(t *testing.T) {
	cfg := toolLimitConfig(t, 0, 0, 600)
	require.Equal(t, 600, cfg.EffectiveMaxToolsPerRequest())
	record := runToolLimitCase(t, cfg, "other-model", config.DefaultMaxToolsPerRequest+1)
	require.Equal(t, http.StatusOK, record.Response.Status, "%s", record.Response.Body)
	require.NotNil(t, record.Upstream)

	record = runToolLimitCase(t, cfg, "other-model", 601)
	require.Nil(t, record.Upstream)
	require.Equal(t, http.StatusBadRequest, record.Response.Status)
	require.Contains(t, string(record.Response.Body), "tool limit exceeded: the request declares 601 tools, and the Router accepts at most 600")
}

// A model that takes fewer tools than a request declares is passed over for
// a candidate that takes them; when none does, and when the request names
// the model, the client reads the model's limit.
func TestAutoRoutingPassesOverAModelThatTakesTooFewTools(t *testing.T) {
	cfg := toolLimitConfig(t, 3, 0, 0)
	record := runToolLimitCase(t, cfg, "vllm-sr/auto", 2)
	require.Equal(t, http.StatusOK, record.Response.Status, "%s", record.Response.Body)
	require.Contains(t, string(record.Upstream.Body), `"model":"chat-model"`, "within its limit the first candidate serves")

	record = runToolLimitCase(t, cfg, "vllm-sr/auto", 5)
	require.Equal(t, http.StatusOK, record.Response.Status, "%s", record.Response.Body)
	require.Contains(t, string(record.Upstream.Body), `"model":"other-model"`, "the candidate that takes 5 tools serves")

	record = runToolLimitCase(t, cfg, "chat-model", 5)
	require.Nil(t, record.Upstream)
	require.Equal(t, http.StatusBadRequest, record.Response.Status)
	require.Contains(t, string(record.Response.Body), `tool limit exceeded: the request declares 5 tools, and model \"chat-model\" accepts at most 3`)

	record = runToolLimitCase(t, toolLimitConfig(t, 3, 4, 0), "vllm-sr/auto", 5)
	require.Nil(t, record.Upstream)
	require.Equal(t, http.StatusBadRequest, record.Response.Status)
	require.Contains(t, string(record.Response.Body), "tool limit exceeded: the request declares 5 tools, and model")
}

// The setting is bounded by what the codecs decode, and a model's limit
// can't be negative.
func TestToolLimitSettingsAreValidated(t *testing.T) {
	for _, test := range []struct{ old, replacement, want string }{
		{"global:\n", "global:\n  router:\n    max_tools_per_request: 5000\n", "global.router.max_tools_per_request must be between 0"},
		{"    - name: chat-model\n      api_format: chat_completions\n", "    - name: chat-model\n      api_format: chat_completions\n      max_tools: -1\n", "providers.models[chat-model].max_tools must not be negative"},
	} {
		_, err := config.ParseYAMLBytes([]byte(strings.Replace(clientErrorsConfig, test.old, test.replacement, 1)))
		require.ErrorContains(t, err, test.want)
	}
}
