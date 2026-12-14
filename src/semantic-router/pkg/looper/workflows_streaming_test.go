package looper

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

type workflowStreamingStub struct {
	mu       sync.Mutex
	calls    []string
	payloads map[string][]map[string]interface{}
}

func newWorkflowStreamingServer(t *testing.T, answers map[string]string, failing ...string) (*httptest.Server, *workflowStreamingStub) {
	t.Helper()
	stub := &workflowStreamingStub{payloads: map[string][]map[string]interface{}{}}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]interface{}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		model, _ := payload["model"].(string)
		stub.mu.Lock()
		stub.calls = append(stub.calls, model)
		stub.payloads[model] = append(stub.payloads[model], payload)
		stub.mu.Unlock()
		for _, failed := range failing {
			if model == failed {
				http.Error(w, `{"error":{"message":"boom"}}`, http.StatusInternalServerError)
				return
			}
		}
		answer, ok := answers[model]
		if !ok {
			t.Errorf("unexpected model call: %s", model)
			http.Error(w, "unexpected model", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]interface{}{
			"id":     "chatcmpl-stream-test",
			"object": "chat.completion",
			"model":  model,
			"choices": []map[string]interface{}{{
				"index":         0,
				"message":       map[string]interface{}{"role": "assistant", "content": answer},
				"finish_reason": "stop",
			}},
			"usage": map[string]int{"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
		})
	}))
	t.Cleanup(server.Close)
	return server, stub
}

func (s *workflowStreamingStub) called() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.calls...)
}

func (s *workflowStreamingStub) lastPayload(model string) map[string]interface{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	payloads := s.payloads[model]
	if len(payloads) == 0 {
		return nil
	}
	return payloads[len(payloads)-1]
}

func staticWorkflowStreamingRequest() *Request {
	temperature := 0.2
	return &Request{
		IsStreaming:     true,
		OriginalRequest: workflowTestRequest(),
		ModelRefs:       []config.ModelRef{{Model: "worker-a"}, {Model: "final-model"}},
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmWorkflows,
			Workflows: &config.WorkflowsAlgorithmConfig{
				Mode:                config.WorkflowModeStatic,
				Roles:               []config.WorkflowRoleConfig{{Name: "worker", Models: []string{"worker-a"}, Prompt: "solve"}},
				Final:               config.WorkflowFinalConfig{Model: "final-model", Prompt: "merge the worker answers"},
				MaxCompletionTokens: 321,
				Temperature:         &temperature,
				MaxSteps:            2,
				MaxParallel:         1,
			},
		},
		DecisionName: "flow-stream-test",
	}
}

func dynamicWorkflowStreamingRequest() *Request {
	return &Request{
		IsStreaming:     true,
		OriginalRequest: workflowTestRequest(),
		ModelRefs:       []config.ModelRef{{Model: "worker-a"}, {Model: "worker-b"}},
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmWorkflows,
			Workflows: &config.WorkflowsAlgorithmConfig{
				Mode:        config.WorkflowModeDynamic,
				Planner:     config.WorkflowPlannerConfig{Model: "planner"},
				MaxSteps:    3,
				MaxParallel: 2,
			},
		},
		DecisionName: "flow-stream-dynamic-test",
	}
}

const dynamicWorkflowStreamingPlan = `{"steps":[{"id":"solve","role":"worker","models":["worker-a","worker-b"],"prompt":"solve independently"}],"final":{"model":"worker-b","prompt":"merge the best answer"}}`

func TestWorkflowsPrepareStreamingSynthesisStaticFinalModel(t *testing.T) {
	server, stub := newWorkflowStreamingServer(t, map[string]string{"worker-a": "worker-a answer"})
	req := staticWorkflowStreamingRequest()

	plan, err := workflowsHopsTo(server.URL).PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)

	ownership := ResolveFinalStageOwnership(req)
	require.Equal(t, StreamingEligible, ownership.Eligibility)
	assert.Equal(t, ownership.TargetModel, plan.TargetModel)
	assert.Equal(t, "final-model", plan.TargetModel)
	assert.Equal(t, "final-model", plan.SynthesisParams.Model)
	assert.Equal(t, []string{"worker-a"}, stub.called(), "the final model is dispatched through Envoy, not called during prepare")

	last, err := json.Marshal(plan.SynthesisParams.Messages[len(plan.SynthesisParams.Messages)-1])
	require.NoError(t, err)
	assert.Contains(t, string(last), "worker-a answer")
	assert.Contains(t, string(last), "merge the worker answers")
	assert.Equal(t, int64(321), plan.SynthesisParams.MaxCompletionTokens.Value)
	assert.InDelta(t, 0.2, plan.SynthesisParams.Temperature.Value, 1e-9)

	assert.Equal(t, []string{"worker-a"}, plan.ModelsUsed)
	assert.Equal(t, 1, plan.Iterations)
	assert.Equal(t, TokenUsage{PromptTokens: 1, CompletionTokens: 1, TotalTokens: 2}, plan.IntermediateUsage)
	trace, ok := plan.Trace.(*workflowTrace)
	require.True(t, ok, "trace = %T", plan.Trace)
	require.Len(t, trace.Steps, 1)
	assert.Equal(t, "worker-a answer", trace.Steps[0].Responses[0].Content)
}

func TestWorkflowsPrepareStreamingSynthesisDynamicResolvesTargetFromPlan(t *testing.T) {
	server, stub := newWorkflowStreamingServer(t, map[string]string{
		"planner":  dynamicWorkflowStreamingPlan,
		"worker-a": "worker-a answer",
		"worker-b": "worker-b answer",
	})
	req := dynamicWorkflowStreamingRequest()

	ownership := ResolveFinalStageOwnership(req)
	require.Equal(t, BufferingReasonSelectionPending, ownership.BufferingReason)

	plan, err := workflowsHopsTo(server.URL).PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	assert.Equal(t, "worker-b", plan.TargetModel)
	assert.Equal(t, "worker-b", plan.SynthesisParams.Model)
	assert.ElementsMatch(t, []string{"planner", "worker-a", "worker-b"}, stub.called())
	assert.ElementsMatch(t, []string{"planner", "worker-a", "worker-b"}, plan.ModelsUsed)
	assert.Equal(t, 3, plan.Iterations)
	assert.Equal(t, TokenUsage{PromptTokens: 3, CompletionTokens: 3, TotalTokens: 6}, plan.IntermediateUsage)
}

func TestWorkflowsPrepareStreamingSynthesisMatchesBufferedExecution(t *testing.T) {
	answers := map[string]string{
		"planner":  dynamicWorkflowStreamingPlan,
		"worker-a": "worker-a answer",
		"worker-b": "worker-b answer",
	}
	bufferedServer, bufferedStub := newWorkflowStreamingServer(t, answers)
	bufferedReq := dynamicWorkflowStreamingRequest()
	bufferedReq.IsStreaming = false
	resp, err := workflowsHopsTo(bufferedServer.URL).Execute(context.Background(), bufferedReq)
	require.NoError(t, err)

	streamServer, _ := newWorkflowStreamingServer(t, answers)
	plan, err := workflowsHopsTo(streamServer.URL).PrepareStreamingSynthesis(context.Background(), dynamicWorkflowStreamingRequest())
	require.NoError(t, err)

	bufferedFinal := bufferedStub.lastPayload("worker-b")
	require.NotNil(t, bufferedFinal)
	streamed, err := json.Marshal(plan.SynthesisParams)
	require.NoError(t, err)
	var streamedFinal map[string]interface{}
	require.NoError(t, json.Unmarshal(streamed, &streamedFinal))
	for _, field := range []string{"stream", "stream_options"} {
		delete(bufferedFinal, field)
		delete(streamedFinal, field)
	}
	assert.Equal(t, bufferedFinal, streamedFinal)

	finalUsage := TokenUsage{PromptTokens: 1, CompletionTokens: 1, TotalTokens: 2}
	assert.Equal(t, resp.Usage, plan.IntermediateUsage.Add(&ModelResponse{Usage: finalUsage}))
	assert.Equal(t, resp.Iterations, plan.Iterations+1)
	assert.Equal(t, resp.ModelsUsed, appendUniqueWorkflowModel(plan.ModelsUsed, plan.TargetModel))
}

func TestWorkflowsPrepareStreamingSynthesisOmitsHiddenTrace(t *testing.T) {
	server, _ := newWorkflowStreamingServer(t, map[string]string{"worker-a": "worker-a answer"})
	req := staticWorkflowStreamingRequest()
	hidden := false
	req.Algorithm.Workflows.IncludeIntermediateResponses = &hidden

	plan, err := workflowsHopsTo(server.URL).PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	if plan.Trace != nil {
		t.Fatalf("trace must be an untyped nil, got %T", plan.Trace)
	}
}

func TestWorkflowsPrepareStreamingSynthesisStepFailureNeverReachesFinal(t *testing.T) {
	server, stub := newWorkflowStreamingServer(t, map[string]string{}, "worker-a")

	plan, err := workflowsHopsTo(server.URL).PrepareStreamingSynthesis(context.Background(), staticWorkflowStreamingRequest())
	require.Error(t, err)
	assert.Nil(t, plan)
	assert.NotContains(t, stub.called(), "final-model")
}

func TestWorkflowsPrepareStreamingSynthesisKeepsTheResolvedDefaultPlanner(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model  string `json:"model"`
			Format *struct {
				Type string `json:"type"`
			} `json:"response_format"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		content := "Agenda summary."
		if body.Format != nil && body.Format.Type == "json_object" {
			content = `{"steps":[{"id":"draft","role":"worker","models":["worker","second"],"prompt":"Summarize the agenda."}],"final":{"prompt":"Combine the summaries."}}`
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(workflowChatCompletion(body.Model, content))
	}))
	t.Cleanup(server.Close)

	buffered := NewWorkflowsLooper(&config.LooperConfig{Endpoint: server.URL})
	t.Cleanup(func() { _ = buffered.Close() })
	resp, err := buffered.Execute(context.Background(), dynamicPlannerCandidateRequest())
	require.NoError(t, err)

	streamed := NewWorkflowsLooper(&config.LooperConfig{Endpoint: server.URL})
	t.Cleanup(func() { _ = streamed.Close() })
	req := dynamicPlannerCandidateRequest()
	req.IsStreaming = true
	plan, err := streamed.PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	assert.Equal(t, resp.Model, plan.TargetModel)
	assert.Equal(t, "second", plan.TargetModel)
}
