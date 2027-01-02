package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

const pausingWorkerWindow = 135_168

// newPausingWorkflow serves a static workflow whose worker calls a tool when it
// is offered one. workerLimit is the workflow's own output limit, and zero sets
// none. The returned function sends a client's turn; limit zero leaves
// max_tokens out.
func newPausingWorkflow(
	t *testing.T, newEngine func(*OpenAIRouter) routing.Engine, onError string, workerLimit int,
) (*umbrellaBackend, func(limit int, tools, messages string) *httptest.ResponseRecorder) {
	t.Helper()
	const document = `version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: worker}
  models:
    - {name: worker, context_window_size: %d, backend_refs: [{name: worker, endpoint: %q, protocol: http, provider: vllm}]}
    - {name: final, context_window_size: 1048576, backend_refs: [{name: final, endpoint: %q, protocol: http, provider: vllm}]}
recipes:
  - name: default
    decisions:
      - name: flow
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: worker}, {model: final}]
        algorithm: {type: workflows, on_error: %s, workflows: {mode: static, max_completion_tokens: %d, roles: [{name: worker, models: [worker]}], final: {model: final}}}
entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}]
`
	worker, workerServer := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	_, finalServer := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	cfg, err := config.ParseYAMLBytes([]byte(fmt.Sprintf(document, pausingWorkerWindow,
		strings.TrimPrefix(workerServer.URL, "http://"), strings.TrimPrefix(finalServer.URL, "http://"), onError, workerLimit)))
	require.NoError(t, err)
	cfg.Looper.Flow.State.File.Directory = t.TempDir()
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	handler, err := gateway.NewHandler(gateway.Options{Listener: "public", Serving: gateway.Static(gateway.Serving{
		Engine: newEngine(newLooperRouter(t, cfg)), Upstream: pools,
	})})
	require.NoError(t, err)
	return worker, func(limit int, tools, messages string) *httptest.ResponseRecorder {
		body := fmt.Sprintf(`{"model":"vllm-sr/auto","tools":%s,"messages":[%s]`, tools, messages)
		if limit > 0 {
			body += fmt.Sprintf(`,"max_tokens":%d`, limit)
		}
		request := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body+"}"))
		request.Header.Set("Content-Type", "application/json")
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, request)
		return recorder
	}
}

// requireWorkerLimit checks the worker's only call: it has limit for its output,
// or what its window holds beside the input when that is less.
func requireWorkerLimit(t *testing.T, worker *umbrellaBackend, limit int) {
	t.Helper()
	calls := worker.ownCalls()
	require.Len(t, calls, 1)
	sent := calls[0].Sampling.MaxOutputTokens
	require.NotNil(t, sent)
	if limit < pausingWorkerWindow/2 {
		require.Equal(t, int64(limit), *sent)
		return
	}
	require.Less(t, *sent, int64(limit))
	require.Greater(t, *sent, int64(pausingWorkerWindow*85/100))
}

const readFileTool = `[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]`

// A paused workflow goes on with its worker whatever output limit the client
// sends with the tool result, as long as the worker's window holds the input.
func TestPausedWorkflowResumesUnderASmallerOutputLimit(t *testing.T) {
	for adapter, newEngine := range looperAdapters {
		for _, tc := range []struct{ first, second, result int }{
			{8_192, 8_192, 500},
			{128_000, 128_000, 500},
			{128_000, 64_000, 500},
			{124_000, 8_192, 500},
			{128_000, 8_192, 500},
			{128_000, 0, 500},
			// The result is longer than the worker's window.
			{128_000, 128_000, 200_000},
			{128_000, 8_192, 200_000},
		} {
			for _, onError := range []string{config.WorkflowOnErrorSkip, config.WorkflowOnErrorFail} {
				t.Run(fmt.Sprintf("%s/%s/%d then %d, result %d", adapter, onError, tc.first, tc.second, tc.result), func(t *testing.T) {
					worker, send := newPausingWorkflow(t, newEngine, onError, 0)
					user := fmt.Sprintf(`{"role":"user","content":%q}`, promptOfTokens(t, 4_000))
					paused := send(tc.first, readFileTool, user)
					require.Equal(t, http.StatusOK, paused.Code, paused.Body.String())
					var reply struct {
						Choices []struct {
							Message struct {
								ToolCalls []struct {
									ID       string          `json:"id"`
									Type     string          `json:"type"`
									Function json.RawMessage `json:"function"`
								} `json:"tool_calls"`
							} `json:"message"`
						} `json:"choices"`
					}
					require.NoError(t, json.Unmarshal(paused.Body.Bytes(), &reply))
					require.Len(t, reply.Choices, 1)
					calls := reply.Choices[0].Message.ToolCalls
					require.NotEmpty(t, calls, "the worker's tool call pauses the workflow")
					encoded, err := json.Marshal(calls)
					require.NoError(t, err)
					worker.ownCalls()

					resumed := send(tc.second, readFileTool, fmt.Sprintf(`%s,{"role":"assistant","content":null,"tool_calls":%s},{"role":"tool","tool_call_id":%q,"content":%q}`,
						user, encoded, calls[0].ID, promptOfTokens(t, tc.result)))
					if tc.result > pausingWorkerWindow {
						require.NotEqual(t, http.StatusOK, resumed.Code)
						require.Empty(t, worker.ownCalls(), "the worker cannot hold its tool's result")
						return
					}
					require.Equal(t, http.StatusOK, resumed.Code, resumed.Body.String())
					requireWorkerLimit(t, worker, tc.first)
				})
			}
		}
	}
}

// A workflow's own output limit may be far above the client's.
func TestWorkflowServesAWorkerLimitAboveTheClients(t *testing.T) {
	for adapter, newEngine := range looperAdapters {
		for _, limit := range []int{256, 8_192, 0} {
			for name, tools := range map[string]string{"tool": readFileTool, "no tool": "[]"} {
				t.Run(fmt.Sprintf("%s/%d/%s", adapter, limit, name), func(t *testing.T) {
					worker, send := newPausingWorkflow(t, newEngine, config.WorkflowOnErrorFail, 128_000)
					answered := send(limit, tools, fmt.Sprintf(`{"role":"user","content":%q}`, promptOfTokens(t, 4_000)))
					require.Equal(t, http.StatusOK, answered.Code, answered.Body.String())
					requireWorkerLimit(t, worker, 128_000)
				})
			}
		}
	}
}
