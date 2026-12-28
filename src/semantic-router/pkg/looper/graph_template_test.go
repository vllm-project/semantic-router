package looper

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"time"

	"github.com/openai/openai-go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/graph"
)

// An executor's budget lowers the run's call limit to its max_calls and
// bounds the run by its deadline; the hard per-request limit still caps a
// larger max_calls.
func TestTemplateAppliesTheAlgorithmBudget(t *testing.T) {
	program, err := Template(&config.LooperConfig{}, config.DecisionAlgorithmEscalate, &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 3}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if program.Limits.MaxHops != 3 || program.Limits.Timeout != 2*time.Second {
		t.Fatalf("limits = %+v, want 3 calls within 2s", program.Limits)
	}
	program, err = Template(&config.LooperConfig{}, config.DecisionAlgorithmFusion, &config.AlgorithmBudget{Deadline: "2s", MaxCalls: 100}, nil)
	if err != nil || program.Limits.MaxHops != config.MaxUpstreamCallsPerRequest {
		t.Fatalf("limits = %+v, %v, want the per-request limit", program.Limits, err)
	}
	if _, err := Template(&config.LooperConfig{}, config.DecisionAlgorithmRatings, &config.AlgorithmBudget{Deadline: "0s", MaxCalls: 1}, nil); err == nil {
		t.Fatal("a budget without a positive deadline must not build a program")
	}
}

func TestTemplateBoundsTheRunWithTheCallBudget(t *testing.T) {
	for _, algorithm := range []string{
		config.DecisionAlgorithmFusion,
		config.DecisionAlgorithmReMoM,
		config.DecisionAlgorithmWorkflows,
	} {
		t.Run(algorithm, func(t *testing.T) {
			program, err := Template(&config.LooperConfig{}, algorithm, nil, nil)
			if err != nil {
				t.Fatalf("Template: %v", err)
			}
			if program.Limits.MaxHops != config.MaxUpstreamCallsPerRequest {
				t.Fatalf("MaxHops = %d, want %d", program.Limits.MaxHops, config.MaxUpstreamCallsPerRequest)
			}
		})
	}
}

// A static workflow with one model per role spends the 32-call budget on its
// roles, then attempts final synthesis as hop 33. on_error=skip may recover
// ordinary workflow failures, but it must not turn this exhausted run into a
// successful worker fallback.
func TestTemplateWorkflowHopBudgetStaysFatalThroughFinalFallback(t *testing.T) {
	roles := make([]config.WorkflowRoleConfig, config.MaxUpstreamCallsPerRequest)
	for i := range roles {
		roles[i] = config.WorkflowRoleConfig{Name: fmt.Sprintf("role-%d", i), Models: []string{"worker"}}
	}
	program, err := Template(&config.LooperConfig{}, config.DecisionAlgorithmWorkflows, nil, nil)
	if err != nil {
		t.Fatalf("Template: %v", err)
	}
	req := &Request{
		OriginalRequest: workflowTestRequest(),
		ModelRefs:       []config.ModelRef{{Model: "worker"}},
		Algorithm: &config.AlgorithmConfig{
			Type:    config.DecisionAlgorithmWorkflows,
			OnError: config.WorkflowOnErrorSkip,
			Workflows: &config.WorkflowsAlgorithmConfig{
				Mode:        config.WorkflowModeStatic,
				Roles:       roles,
				Final:       config.WorkflowFinalConfig{Model: "worker"},
				MaxSteps:    config.MaxUpstreamCallsPerRequest,
				MaxParallel: 1,
			},
		},
	}
	input := graph.Input{Values: map[string]any{}}
	RequestValue.Put(input.Values, req)
	caller := &workflowBudgetCaller{}
	outcome, err := graph.Run(context.Background(), program, input, graph.Options{
		Caller: caller,
		Hop:    routing.Hop{Decision: "workflow-budget-test"},
	})
	if !errors.Is(err, graph.ErrHopLimit) {
		t.Fatalf("err = %v, want ErrHopLimit", err)
	}
	if outcome.Hops != config.MaxUpstreamCallsPerRequest {
		t.Fatalf("hops = %d, want %d", outcome.Hops, config.MaxUpstreamCallsPerRequest)
	}
	if caller.calls != config.MaxUpstreamCallsPerRequest {
		t.Fatalf("caller calls = %d, want %d; final fallback must not dispatch", caller.calls, config.MaxUpstreamCallsPerRequest)
	}
	if _, ok := ResponseValue.In(outcome.Values); ok {
		t.Fatal("budget exhaustion produced a Looper response")
	}
}

type workflowBudgetCaller struct{ calls int }

func (c *workflowBudgetCaller) Call(_ context.Context, req *graph.HopRequest) (*graph.HopResponse, error) {
	c.calls++
	return &graph.HopResponse{Status: 200, Body: workflowChatCompletion(req.Model, "worker")}, nil
}

func TestTemplateStreamingReservesFinalHopBudget(t *testing.T) {
	makeReq := func() *Request {
		return &Request{
			OriginalRequest: &openai.ChatCompletionNewParams{
				Model: "router-entrypoint",
				Messages: []openai.ChatCompletionMessageParamUnion{
					openai.UserMessage("Compare protocols"),
				},
			},
			ModelRefs: []config.ModelRef{{Model: "panel-a"}, {Model: "panel-b"}, {Model: "judge"}},
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					Model:                  "judge",
					AnalysisModels:         []string{"panel-a", "panel-b"},
					AnalysisMode:           config.FusionAnalysisModeOneCall,
					MaxConcurrent:          1,
					MinSuccessfulResponses: 2,
				},
			},
			IsStreaming: true,
		}
	}

	runFusionStreaming := func(maxCalls int) (*graph.Outcome, int64, error) {
		program, err := Template(&config.LooperConfig{}, config.DecisionAlgorithmFusion, &config.AlgorithmBudget{
			Deadline: "2s",
			MaxCalls: maxCalls,
		}, nil)
		if err != nil {
			t.Fatalf("Template: %v", err)
		}
		var calls atomic.Int64
		caller := &countingFusionCaller{calls: &calls}
		input := graph.Input{Values: map[string]any{}}
		RequestValue.Put(input.Values, makeReq())
		StreamingPrepareValue.Put(input.Values, true)
		outcome, runErr := graph.Run(context.Background(), program, input, graph.Options{
			Caller: caller,
			Hop:    routing.Hop{Decision: "fusion-streaming-budget"},
		})
		return outcome, calls.Load(), runErr
	}

	t.Run("MaxCalls=1 fails immediately with ErrHopLimit", func(t *testing.T) {
		outcome, calls, err := runFusionStreaming(1)
		if !errors.Is(err, graph.ErrHopLimit) {
			t.Fatalf("err = %v, want ErrHopLimit", err)
		}
		if calls != 0 || outcome.Hops != 0 {
			t.Fatalf("calls=%d hops=%d, want 0/0", calls, outcome.Hops)
		}
	})

	t.Run("MaxCalls=2 fails with ErrHopLimit before second panel", func(t *testing.T) {
		outcome, calls, err := runFusionStreaming(2)
		if !errors.Is(err, graph.ErrHopLimit) {
			t.Fatalf("err = %v, want ErrHopLimit", err)
		}
		if calls != 1 || outcome.Hops != 1 {
			t.Fatalf("calls=%d hops=%d, want 1/1", calls, outcome.Hops)
		}
	})

	t.Run("MaxCalls=3 succeeds with Response.Final and outcome.Hops=2", func(t *testing.T) {
		outcome, calls, err := runFusionStreaming(3)
		if err != nil {
			t.Fatalf("err = %v, want nil", err)
		}
		if calls != 2 || outcome.Hops != 2 || outcome.PhysicalCalls != 3 {
			t.Fatalf("calls=%d hops=%d physical=%d, want 2/2/3", calls, outcome.Hops, outcome.PhysicalCalls)
		}
		if outcome.Response == nil || outcome.Response.Final == nil || outcome.Response.Final.Model != "judge" {
			t.Fatalf("response = %+v, want Final.Model=judge", outcome.Response)
		}
		plan, ok := StreamingPlanValue.In(outcome.Values)
		if !ok || plan == nil || plan.TargetModel != "judge" {
			t.Fatalf("plan = %+v (ok=%v), want TargetModel=judge", plan, ok)
		}
	})
}

type countingFusionCaller struct{ calls *atomic.Int64 }

func (c *countingFusionCaller) Call(ctx context.Context, req *graph.HopRequest) (*graph.HopResponse, error) {
	if err := budget.Consume(ctx); err != nil {
		return nil, err
	}
	c.calls.Add(1)
	body, _ := json.Marshal(map[string]any{
		"id":      "chatcmpl-panel",
		"object":  "chat.completion",
		"created": 1,
		"model":   req.Model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": "insight from " + req.Model},
			"finish_reason": "stop",
		}},
		"usage": map[string]any{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
	})
	return &graph.HopResponse{Status: 200, Header: routing.Header{{Name: "content-type", Value: "application/json"}}, Body: body}, nil
}
