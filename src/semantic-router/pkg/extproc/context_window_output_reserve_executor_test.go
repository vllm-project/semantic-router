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
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// The model listed first is the one that pauses a dynamic workflow.
const (
	wideFirst   = "[{model: deepseek}, {model: kimi}]"
	narrowFirst = "[{model: kimi}, {model: deepseek}]"
)

// newMixedTierExecutor serves the reported pair of windows through algorithm,
// with a third model, rescue, outside the decision's candidates.
func newMixedTierExecutor(t *testing.T, adapter, candidates, algorithm string) (http.Handler, map[string]*umbrellaBackend) {
	t.Helper()
	backends, addresses := map[string]*umbrellaBackend{}, map[string]string{}
	for _, model := range []string{"kimi", "deepseek", "rescue"} {
		backend, server := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
		backends[model], addresses[model] = backend, strings.TrimPrefix(server.URL, "http://")
	}
	document := fmt.Sprintf(mixedContextTierConfig, addresses["kimi"], addresses["deepseek"])
	document = strings.Replace(document, "recipes:\n", fmt.Sprintf("    - name: rescue\n      context_window_size: 1048576\n"+
		"      backend_refs: [{name: rescue, endpoint: %q, protocol: http, provider: vllm}]\nrecipes:\n", addresses["rescue"]), 1)
	document = strings.Replace(document, narrowFirst, candidates, 1)
	cfg, err := config.ParseYAMLBytes([]byte(strings.Replace(document, "{type: static}", algorithm, 1)))
	require.NoError(t, err)
	cfg.Looper.Flow.State.File.Directory = t.TempDir()
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	handler, err := gateway.NewHandler(gateway.Options{Listener: "public", Serving: gateway.Static(gateway.Serving{
		Engine: looperAdapters[adapter](newLooperRouter(t, cfg)), Upstream: pools, TrustIdentity: gateway.IdentityTrust{Headers: true},
	})})
	require.NoError(t, err)
	return handler, backends
}

func postExecutor(handler http.Handler, path, body string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, req)
	return recorder
}

// A workflow names its workers, and a Fusion quorum counts them: a candidate
// that cannot hold the output limit whole stays in their pool, and its own
// call gets the limit lowered to what its window holds, so the workflow keeps
// its final model and the quorum is met without its fallback.
func TestOutputLimitLeavesAnExecutorItsConfiguredModels(t *testing.T) {
	for _, tc := range []struct{ name, algorithm string }{
		{"workflow role", "{type: workflows, on_error: skip, workflows: {mode: static, roles: [{name: worker, models: [kimi, deepseek]}], final: {model: deepseek}}}"},
		{"workflow final model", "{type: workflows, on_error: skip, workflows: {mode: static, roles: [{name: worker, models: [deepseek]}], final: {model: kimi}}}"},
		{"fusion quorum fallback", "{type: fusion, on_error: skip, fusion: {model: deepseek, analysis_mode: one_call, min_successful_responses: 2, quorum_failure_policy: fallback, quorum_fallback_target: rescue}}"},
	} {
		for adapter := range looperAdapters {
			for _, wire := range agentWires {
				t.Run(tc.name+"/"+adapter+"/"+wire.name, func(t *testing.T) {
					handler, backends := newMixedTierExecutor(t, adapter, wideFirst, tc.algorithm)
					reply := postExecutor(handler, wire.path, agentBody(t, wire, reportedInputTokens, outputLimit(reportedOutputTokens), false))
					require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
					calls := backends["kimi"].ownCalls()
					require.NotEmpty(t, calls, "the model keeps its place")
					for _, call := range calls {
						require.NotNil(t, call.Sampling.MaxOutputTokens)
						require.Positive(t, *call.Sampling.MaxOutputTokens)
						require.LessOrEqual(t, *call.Sampling.MaxOutputTokens, int64(kimiWindow-reportedInputTokens))
					}
					require.NotEmpty(t, backends["deepseek"].ownCalls())
					require.Empty(t, backends["rescue"].ownCalls())
				})
			}
		}
	}
}

// Fusion, ReMoM and ratings write their own calls, without the client's tools
// and under the limit their algorithm sets: a model that holds its call keeps
// its place, though its window could not hold the client's request.
func TestOutputLimitLeavesAnExecutorTheModelsItsCallsFit(t *testing.T) {
	for _, tc := range []struct {
		name, algorithm string
		tools           bool
		limit           int64
	}{
		{"fusion limit", "{type: fusion, on_error: skip, fusion: {model: deepseek, analysis_mode: one_call, max_completion_tokens: 1024}}", false, 1_024},
		{"fusion override", "{type: fusion, on_error: skip, fusion: {model: deepseek, analysis_mode: one_call, analysis_overrides: [{model: kimi, max_completion_tokens: 1024}]}}", false, 1_024},
		{"remom limit", "{type: remom, on_error: skip, remom: {breadth_schedule: [2], model_distribution: equal, max_completion_tokens: 1024}}", false, 1_024},
		{"fusion tools", "{type: fusion, on_error: skip, fusion: {model: deepseek, analysis_mode: one_call}}", true, reportedOutputTokens},
		{"remom tools", "{type: remom, on_error: skip, remom: {breadth_schedule: [2], model_distribution: equal}}", true, reportedOutputTokens},
		{"ratings tools", "{type: ratings, on_error: skip}", true, reportedOutputTokens},
	} {
		t.Run(tc.name, func(t *testing.T) {
			wire := agentWireNamed(t, "chat")
			body := agentBody(t, wire, reportedInputTokens, outputLimit(reportedOutputTokens), false)
			if tc.tools {
				body = countedBody(t, wire, reportedInputTokens, func(schema string) string {
					return fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":%d,"tools":[{"type":"function","function":{"name":"read_file","description":%q,`+
						`"parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"Read main.go."}]}`, reportedOutputTokens, schema)
				})
			}
			handler, backends := newMixedTierExecutor(t, "sessions", wideFirst, tc.algorithm)
			reply := postExecutor(handler, wire.path, body)
			require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
			calls := backends["kimi"].ownCalls()
			require.NotEmpty(t, calls, "the model keeps its place")
			for _, call := range calls {
				require.Equal(t, llmprotocol.Int64(tc.limit), call.Sampling.MaxOutputTokens)
			}
		})
	}
}

// resumeExecutor pauses algorithm's workflow at its first worker's tool call,
// under the first output limit, and resumes it with a tool result of result
// tokens under the second.
func resumeExecutor(t *testing.T, candidates, algorithm string, result, first, second int) (*httptest.ResponseRecorder, map[string]*umbrellaBackend) {
	t.Helper()
	const tools = `"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]`
	handler, backends := newMixedTierExecutor(t, "sessions", candidates, algorithm)
	user := fmt.Sprintf(`{"role":"user","content":%q}`, promptOfTokens(t, 4_000))
	body := func(limit int, turns string) string {
		return fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":%d,%s,"messages":[%s]}`, limit, tools, turns)
	}
	paused := postExecutor(handler, "/v1/chat/completions", body(first, user))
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
	require.NotEmpty(t, reply.Choices[0].Message.ToolCalls, "the worker's tool call pauses the workflow")
	calls, err := json.Marshal(reply.Choices[0].Message.ToolCalls)
	require.NoError(t, err)
	for _, backend := range backends {
		backend.ownCalls()
	}
	return postExecutor(handler, "/v1/chat/completions", body(second, fmt.Sprintf(
		`%s,{"role":"assistant","content":null,"tool_calls":%s},{"role":"tool","tool_call_id":%q,"content":%q}`,
		user, calls, reply.Choices[0].Message.ToolCalls[0].ID, promptOfTokens(t, result)))), backends
}

// A paused workflow is stored with its workers and resumes only with the same
// ones, so neither the tool result's length nor a new limit may change them.
func TestOutputLimitLeavesAPausedWorkflowItsWorkers(t *testing.T) {
	for _, mode := range []struct{ name, algorithm string }{
		{"static", "{type: workflows, on_error: skip, workflows: {mode: static, roles: [{name: worker, models: [deepseek]}], final: {model: deepseek}}}"},
		{"dynamic", "{type: workflows, on_error: skip, workflows: {mode: dynamic, planner: {model: deepseek}, final: {model: deepseek}}}"},
	} {
		for _, tc := range []struct {
			name                  string
			result, first, second int
		}{
			{"the result overruns the window", 14_000, 124_000, 124_000},
			{"the limit rises over the window", 200, 8_192, 132_000},
			{"the limit falls into the window", 200, 134_000, 8_192},
		} {
			t.Run(mode.name+"/"+tc.name, func(t *testing.T) {
				resumed, backends := resumeExecutor(t, wideFirst, mode.algorithm, tc.result, tc.first, tc.second)
				require.Equal(t, http.StatusOK, resumed.Code, resumed.Body.String())
				require.NotEmpty(t, backends["deepseek"].ownCalls())
			})
		}
	}
}

// A tool result belongs to the worker that asked for it. One that no longer
// fits beside the limit in that worker's window goes to that worker all the
// same, with the limit lowered, although another candidate would hold it.
func TestPausedWorkflowLowersTheLimitItsWorkerOutgrows(t *testing.T) {
	for name, algorithm := range map[string]string{
		"static":  "{type: workflows, on_error: skip, workflows: {mode: static, roles: [{name: worker, models: [kimi]}], final: {model: deepseek}}}",
		"dynamic": "{type: workflows, on_error: skip, workflows: {mode: dynamic, planner: {model: deepseek}, final: {model: deepseek}}}",
	} {
		t.Run(name, func(t *testing.T) {
			resumed, backends := resumeExecutor(t, narrowFirst, algorithm, 14_000, 124_000, 124_000)
			require.Equal(t, http.StatusOK, resumed.Code, resumed.Body.String())
			calls := backends["kimi"].ownCalls()
			require.NotEmpty(t, calls, "the worker gets its tool's result")
			require.NotNil(t, calls[0].Sampling.MaxOutputTokens)
			require.Less(t, *calls[0].Sampling.MaxOutputTokens, int64(124_000))
		})
	}
}
