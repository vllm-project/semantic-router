package looper

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/openai/openai-go"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// resumeWorkflowAfterTool runs a first turn that stops for a tool call and
// returns what the turn with the tool result gives.
func resumeWorkflowAfterTool(t *testing.T, serverURL string, newRequest func(*openai.ChatCompletionNewParams) *Request) (*Response, error) {
	t.Helper()
	cfg := workflowToolLooperConfig(serverURL, t.TempDir())
	first, err := NewWorkflowsLooper(cfg).Execute(context.Background(), newRequest(workflowToolTestRequest()))
	require.NoError(t, err)
	assistant, toolCallID := assistantToolMessageFromResponse(t, first.Body)
	return NewWorkflowsLooper(cfg).Execute(context.Background(), newRequest(workflowToolResumeRequest(t, assistant, toolCallID)))
}

// slowAfterToolServer answers like answer, but keeps slowModel waiting once it
// has its tool result.
func slowAfterToolServer(t *testing.T, slowModel string, answer func(model string) []byte) *httptest.Server {
	t.Helper()
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model    string                   `json:"model"`
			Messages []map[string]interface{} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if payload.Model == slowModel && payloadHasToolMessage(payload.Messages) {
			select {
			case <-release:
			case <-r.Context().Done():
				return
			case <-time.After(5 * time.Second):
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(answer(payload.Model))
	}))
	t.Cleanup(func() {
		close(release)
		server.Close()
	})
	return server
}

// With on_error: skip, a step goes on without a worker that fails on its tool
// result, as it does without one that fails on a first turn.
func TestWorkflowResumedStepSkipsTheFailedWorker(t *testing.T) {
	server := workflowModelServer(t, func(model string, afterTool bool) []byte {
		switch {
		case model == "worker-a" && afterTool:
			return nil
		case model == "worker-a":
			return workflowToolCallCompletion(model, "call_1")
		case model == "worker-b":
			return workflowChatCompletion(model, "worker b answer")
		default:
			return workflowChatCompletion(model, "final answer")
		}
	})
	defer server.Close()

	resp, err := resumeWorkflowAfterTool(t, server.URL, func(params *openai.ChatCompletionNewParams) *Request {
		req := workflowParallelToolLooperRequest(params)
		req.Algorithm.OnError = config.WorkflowOnErrorSkip
		return req
	})
	require.NoError(t, err)
	require.Contains(t, string(resp.Body), `"content":"final answer"`)
	require.Contains(t, string(resp.Body), `"failed_models":[{"model":"worker-a"`)
}

// A resumed step still fails under on_error: fail, and under skip when no
// worker answers. Both keep the status of the model that failed.
func TestWorkflowResumedStepFailureReachesTheClient(t *testing.T) {
	server := workflowModelServer(t, func(model string, afterTool bool) []byte {
		switch {
		case model == "worker-model" && afterTool:
			return nil
		case model == "worker-model":
			return workflowToolCallCompletion(model, "call_1")
		default:
			return workflowChatCompletion(model, "final answer")
		}
	})
	defer server.Close()

	for _, policy := range []string{config.WorkflowOnErrorFail, config.WorkflowOnErrorSkip} {
		t.Run(policy, func(t *testing.T) {
			_, err := resumeWorkflowAfterTool(t, server.URL, func(params *openai.ChatCompletionNewParams) *Request {
				req := workflowToolLooperRequest(params)
				req.Algorithm.OnError = policy
				return req
			})
			require.Error(t, err)
			require.Equal(t, http.StatusInternalServerError, UpstreamStatus(err))
		})
	}
}

// round_timeout_seconds bounds the step, or the final synthesis, that goes on
// after a tool result.
func TestWorkflowResumedTurnKeepsTheRoundTimeout(t *testing.T) {
	for name, slowModel := range map[string]string{"step": "worker-model", "final": "verifier-model"} {
		t.Run(name, func(t *testing.T) {
			server := slowAfterToolServer(t, slowModel, func(model string) []byte {
				if model == slowModel {
					return workflowToolCallCompletion(model, "call_1")
				}
				return workflowChatCompletion(model, "answer")
			})
			started := time.Now()
			_, err := resumeWorkflowAfterTool(t, server.URL, func(params *openai.ChatCompletionNewParams) *Request {
				req := workflowToolLooperRequest(params)
				req.Algorithm.Workflows.RoundTimeoutSeconds = 1
				return req
			})
			require.ErrorIs(t, err, context.DeadlineExceeded)
			require.Less(t, time.Since(started), 4*time.Second)
		})
	}
}

// The final synthesizer keeps the final tool stage when it gets its tool
// result, so the decision's stage_roles judge it as they did before the call.
func TestWorkflowResumedFinalKeepsItsToolStage(t *testing.T) {
	server := workflowModelServer(t, func(model string, afterTool bool) []byte {
		if model == "verifier-model" && !afterTool {
			return workflowToolCallCompletion(model, "call_final")
		}
		return workflowChatCompletion(model, "answer")
	})
	defer server.Close()

	var stages []llmprotocol.TrustedStage
	_, err := resumeWorkflowAfterTool(t, server.URL, func(params *openai.ChatCompletionNewParams) *Request {
		req := workflowToolLooperRequest(params)
		req.ToolStageGate = func(stage llmprotocol.TrustedStage, gated *openai.ChatCompletionNewParams) *openai.ChatCompletionNewParams {
			stages = append(stages, stage)
			return gated
		}
		return req
	})
	require.NoError(t, err)
	require.Equal(t, []llmprotocol.TrustedStage{
		llmprotocol.TrustedStageCandidate, llmprotocol.TrustedStageFinal, llmprotocol.TrustedStageFinal,
	}, stages)
}

// A worker that uses up the round leaves no time for the ones after it. They
// are not called, and the client learns that the step timed out.
func TestWorkflowResumedStepStopsWhenItsRoundIsOver(t *testing.T) {
	server := slowAfterToolServer(t, "worker-a", func(model string) []byte {
		if model == "worker-a" {
			return workflowToolCallCompletion(model, "call_1")
		}
		return workflowChatCompletion(model, "answer")
	})
	for _, policy := range []string{config.WorkflowOnErrorFail, config.WorkflowOnErrorSkip} {
		t.Run(policy, func(t *testing.T) {
			calls := 0
			_, err := resumeWorkflowAfterTool(t, server.URL, func(params *openai.ChatCompletionNewParams) *Request {
				req := workflowParallelToolLooperRequest(params)
				req.Algorithm.OnError = policy
				req.Algorithm.Workflows.RoundTimeoutSeconds = 1
				// worker-b could not take the request, which must not hide the timeout.
				req.BaseContextTokens = 100
				req.ModelParams = map[string]config.ModelParams{"worker-b": {ContextWindowSize: 10}}
				calls = 0
				req.ToolStageGate = func(_ llmprotocol.TrustedStage, gated *openai.ChatCompletionNewParams) *openai.ChatCompletionNewParams {
					calls++
					return gated
				}
				return req
			})
			require.ErrorIs(t, err, context.DeadlineExceeded)
			require.Equal(t, 1, calls)
		})
	}
}

// A turn that is cancelled gives no answer under on_error: skip either, and
// keeps the paused workflow, so the client can send the tool result again.
func TestWorkflowResumedTurnCancelledKeepsThePausedWorkflow(t *testing.T) {
	for name, tc := range map[string]struct{ asks, cancelled string }{
		"during the next worker":     {"worker-a", "worker-b"},
		"during the final synthesis": {"worker-b", "verifier-model"},
		"after the final's own tool": {"verifier-model", "verifier-model"},
	} {
		t.Run(name, func(t *testing.T) {
			var cancel context.CancelFunc
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var payload struct {
					Model    string                   `json:"model"`
					Messages []map[string]interface{} `json:"messages"`
				}
				if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
					http.Error(w, err.Error(), http.StatusBadRequest)
					return
				}
				if payload.Model == tc.cancelled && cancel != nil {
					cancel()
					<-r.Context().Done()
					return
				}
				w.Header().Set("Content-Type", "application/json")
				if payload.Model == tc.asks && !payloadHasToolMessage(payload.Messages) {
					_, _ = w.Write(workflowToolCallCompletion(payload.Model, "call_1"))
					return
				}
				_, _ = w.Write(workflowChatCompletion(payload.Model, "answer of "+payload.Model))
			}))
			t.Cleanup(server.Close)
			newRequest := func(params *openai.ChatCompletionNewParams) *Request {
				req := workflowParallelToolLooperRequest(params)
				req.Algorithm.OnError = config.WorkflowOnErrorSkip
				return req
			}

			cfg := workflowToolLooperConfig(server.URL, t.TempDir())
			first, err := NewWorkflowsLooper(cfg).Execute(context.Background(), newRequest(workflowToolTestRequest()))
			require.NoError(t, err)
			assistant, toolCallID := assistantToolMessageFromResponse(t, first.Body)
			resume := func(ctx context.Context) (*Response, error) {
				return NewWorkflowsLooper(cfg).Execute(ctx, newRequest(workflowToolResumeRequest(t, assistant, toolCallID)))
			}

			ctx, stop := context.WithCancel(context.Background())
			defer stop()
			cancel = stop
			_, err = resume(ctx)
			require.ErrorIs(t, err, context.Canceled)

			cancel = nil
			again, err := resume(context.Background())
			require.NoError(t, err)
			require.Contains(t, string(again.Body), `"content":"answer of verifier-model"`)
		})
	}
}
