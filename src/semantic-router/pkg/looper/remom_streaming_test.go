package looper

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"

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

func TestReMoMPrepareStreamingSynthesisPreservesCancellationEvidence(t *testing.T) {
	var calls atomic.Int32
	secondStarted := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		payload := decodeReMoMTestRequest(t, r)
		if calls.Add(1) == 1 {
			writeReMoMTestCompletionWithReasoning(t, w, payload.Model, "first candidate", "", TokenUsage{
				PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10,
			})
			return
		}
		close(secondStarted)
		<-r.Context().Done()
	}))
	defer server.Close()

	req := newReMoMTestRequest(&config.ReMoMAlgorithmConfig{
		BreadthSchedule:   []int{1, 1},
		ModelDistribution: remomDistributionFirstOnly,
	}, true, []config.ModelRef{{Model: "candidate"}})
	ctx, cancel := context.WithCancel(context.Background())
	errCh := make(chan error, 1)
	go func() {
		_, err := NewReMoMLooper(&config.LooperConfig{Endpoint: server.URL}).
			PrepareStreamingSynthesis(ctx, req)
		errCh <- err
	}()
	<-secondStarted
	cancel()

	err := <-errCh
	require.ErrorIs(t, err, context.Canceled)
	evidence, ok := ReMoMEvidenceFromError(err)
	require.True(t, ok)
	assert.Equal(t, []string{"candidate"}, evidence.ModelsUsed)
	assert.Equal(t, 1, evidence.Iterations)
	assert.Equal(t, TokenUsage{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10}, evidence.Usage)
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
