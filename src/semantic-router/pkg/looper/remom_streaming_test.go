package looper

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/openai/openai-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestReMoMPrepareStreamingSynthesisStopsBeforeFinalRound(t *testing.T) {
	var (
		mu       sync.Mutex
		requests []remomTestRequestPayload
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		mu.Lock()
		requests = append(requests, payload)
		mu.Unlock()
		writeReMoMTestCompletionWithReasoning(t, w, payload.Model, payload.Model+" candidate", "", TokenUsage{
			PromptTokens: 3, CompletionTokens: 2, TotalTokens: 5,
		})
	}))
	defer server.Close()

	maxTokens := 321
	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:              []int{2},
		ModelDistribution:            remomDistributionRoundRobin,
		SynthesisModel:               "judge",
		Temperature:                  0.25,
		MaxCompletionTokens:          &maxTokens,
		IncludeIntermediateResponses: true,
	}, true, []config.ModelRef{
		{Model: "candidate"},
		{Model: "judge", LoRAName: "judge-lora"},
	})
	req.OriginalRequest.Tools = []openai.ChatCompletionToolParam{{
		Function: openai.FunctionDefinitionParam{Name: "lookup"},
	}}

	plan, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
		PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	require.NotNil(t, plan)

	mu.Lock()
	seen := append([]remomTestRequestPayload(nil), requests...)
	mu.Unlock()
	require.Len(t, seen, 2, "only the configured intermediate breadth should execute")
	for _, payload := range seen {
		assert.Empty(t, payload.Tools)
	}

	assert.Equal(t, "judge-lora", plan.TargetModel)
	assert.Equal(t, "judge-lora", plan.SynthesisParams.Model)
	assert.Equal(t, int64(maxTokens), plan.SynthesisParams.MaxCompletionTokens.Value)
	assert.Equal(t, 0.25, plan.SynthesisParams.Temperature.Value)
	assert.Empty(t, plan.SynthesisParams.Tools)
	assert.ElementsMatch(t, []string{"candidate", "judge-lora"}, plan.ModelsUsed)
	assert.Equal(t, 2, plan.Iterations)
	assert.Equal(t, TokenUsage{PromptTokens: 6, CompletionTokens: 4, TotalTokens: 10}, plan.IntermediateUsage)

	lastMessage, err := json.Marshal(plan.SynthesisParams.Messages[len(plan.SynthesisParams.Messages)-1])
	require.NoError(t, err)
	assert.Contains(t, string(lastMessage), "candidate candidate")
	assert.Contains(t, string(lastMessage), "judge-lora candidate")
	rounds, ok := plan.Trace.([]RoundResponse)
	require.True(t, ok)
	require.Len(t, rounds, 1)
	assert.Len(t, rounds[0].Responses, 2)
}

func TestReMoMPrepareStreamingSynthesisChainsMultipleRounds(t *testing.T) {
	var (
		calls   atomic.Int32
		mu      sync.Mutex
		prompts []string
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		mu.Lock()
		prompts = append(prompts, lastReMoMTestMessageContent(payload))
		mu.Unlock()
		if calls.Add(1) == 1 {
			writeReMoMTestCompletion(t, w, payload.Model, "round-one answer")
			return
		}
		writeReMoMTestCompletion(t, w, payload.Model, "round-two answer")
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:              []int{1, 1},
		ModelDistribution:            remomDistributionFirstOnly,
		SynthesisModel:               "judge",
		IncludeIntermediateResponses: true,
	}, true, []config.ModelRef{{Model: "candidate"}, {Model: "judge"}})

	plan, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
		PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	require.NotNil(t, plan)
	assert.Nil(t, plan.BufferedResponse)
	require.NotNil(t, plan.SynthesisParams)
	assert.Equal(t, int32(2), calls.Load())

	mu.Lock()
	seenPrompts := append([]string(nil), prompts...)
	mu.Unlock()
	require.Len(t, seenPrompts, 2)
	assert.Contains(t, seenPrompts[1], "round-one answer")

	lastMessage, err := json.Marshal(plan.SynthesisParams.Messages[len(plan.SynthesisParams.Messages)-1])
	require.NoError(t, err)
	assert.Contains(t, string(lastMessage), "round-two answer")
	assert.Equal(t, "judge", plan.TargetModel)
	rounds, ok := plan.Trace.([]RoundResponse)
	require.True(t, ok)
	require.Len(t, rounds, 2)
}

func TestReMoMPrepareStreamingSynthesisServesPriorRoundWhenLaterRoundFails(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		if calls.Add(1) == 1 {
			time.Sleep(5 * time.Millisecond)
			writeReMoMTestCompletionWithReasoning(t, w, payload.Model, "prior round answer", "", TokenUsage{
				PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10,
			})
			return
		}
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:              []int{1, 1},
		ModelDistribution:            remomDistributionFirstOnly,
		SynthesisModel:               "judge",
		IncludeIntermediateResponses: true,
	}, true, []config.ModelRef{{Model: "candidate"}, {Model: "judge"}})

	plan, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
		PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	require.NotNil(t, plan)
	assert.Nil(t, plan.SynthesisParams)
	require.NotNil(t, plan.BufferedResponse)
	assert.Equal(t, int32(2), calls.Load(), "the failed round must not trigger a replacement synthesis call")
	assert.Equal(t, "text/event-stream", plan.BufferedResponse.ContentType)
	assert.Contains(t, string(plan.BufferedResponse.ProtocolBody()), "prior round answer")
	assert.Equal(t, "candidate", plan.BufferedResponse.Model)
	assert.Equal(t, 1, plan.BufferedResponse.Iterations)
	assert.Equal(t, TokenUsage{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10}, plan.BufferedResponse.Usage)
	assert.Positive(t, plan.BufferedResponse.LatencyMs)
	assert.Equal(t, ExecutionTraceVersion, plan.BufferedResponse.ExecutionTrace.Version)
	assert.Len(t, plan.BufferedResponse.ExecutionTrace.Attempts, 2)
	rounds, ok := plan.BufferedResponse.IntermediateResponses.([]RoundResponse)
	require.True(t, ok)
	require.Len(t, rounds, 1)
}

func TestReMoMPrepareStreamingSynthesisLaterRoundFailureHonorsFailPolicy(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		if calls.Add(1) == 1 {
			writeReMoMTestCompletion(t, w, payload.Model, "prior round answer")
			return
		}
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:   []int{1, 1},
		ModelDistribution: remomDistributionFirstOnly,
	}, true, []config.ModelRef{{Model: "candidate"}})
	req.Algorithm.OnError = config.ReMoMOnErrorFail

	plan, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
		PrepareStreamingSynthesis(context.Background(), req)
	require.Error(t, err)
	assert.Nil(t, plan)
	assert.Contains(t, err.Error(), "round 2 failed")
}

func TestReMoMPrepareStreamingSynthesisFirstRoundFailureHasNoFallback(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:   []int{1, 1},
		ModelDistribution: remomDistributionFirstOnly,
	}, true, []config.ModelRef{{Model: "candidate"}})

	plan, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
		PrepareStreamingSynthesis(context.Background(), req)
	require.Error(t, err)
	assert.Nil(t, plan)
	assert.Contains(t, err.Error(), "round 1")
}

func TestReMoMPrepareStreamingSynthesisPreservesCancellationEvidence(t *testing.T) {
	var calls atomic.Int32
	blockedStarted := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		if calls.Add(1) == 1 {
			writeReMoMTestCompletionWithReasoning(t, w, payload.Model, "first candidate", "", TokenUsage{
				PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10,
			})
			return
		}
		close(blockedStarted)
		<-r.Context().Done()
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:   []int{2, 1},
		ModelDistribution: remomDistributionFirstOnly,
	}, true, []config.ModelRef{{Model: "candidate"}})
	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
			PrepareStreamingSynthesis(ctx, req)
		errCh <- err
	}()
	<-blockedStarted
	// Let the successful call reach the round collector before cancellation.
	time.Sleep(50 * time.Millisecond)
	cancel()

	err := <-errCh
	require.ErrorIs(t, err, context.Canceled)
	evidence, ok := ReMoMEvidenceFromError(err)
	require.True(t, ok)
	assert.Equal(t, []string{"candidate"}, evidence.ModelsUsed)
	assert.Equal(t, 1, evidence.Iterations)
	assert.Equal(t, TokenUsage{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10}, evidence.Usage)
	assert.Equal(t, int32(2), calls.Load(), "caller cancellation must stop before the next round or final synthesis")
}

func TestReMoMPrepareStreamingSynthesisOmitsDisabledTrace(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		writeReMoMTestCompletion(t, w, payload.Model, "candidate")
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:              []int{1},
		ModelDistribution:            remomDistributionFirstOnly,
		IncludeIntermediateResponses: false,
	}, true, []config.ModelRef{{Model: "candidate"}})
	plan, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
		PrepareStreamingSynthesis(context.Background(), req)
	require.NoError(t, err)
	assert.Nil(t, plan.Trace)
}
