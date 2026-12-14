package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

func TestReMoMLooperStreamingDispatchPreparesFinalSynthesis(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
			"index": 0,
			"message": map[string]interface{}{
				"role":    "assistant",
				"content": "candidate answer",
			},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
	}))
	defer server.Close()

	router, recorder := newConfiguredFusionStreamingRouter(t, server.URL, "vllm", "          api_key: sk-judge-secret")
	replayConfig := config.DefaultRouterReplayPluginConfig()
	request := testNeutralRequest("router-entrypoint", "compare the options")
	request.Stream = true
	reqCtx := &RequestContext{
		RequestID:                "req-remom-native",
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		ExpectStreamingResponse:  true,
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	decision := &config.Decision{
		Name:      "remom-stream",
		ModelRefs: []config.ModelRef{{Model: "panel-a"}},
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmReMoM,
			ReMoM: &config.ReMoMAlgorithmConfig{
				BreadthSchedule:              []int{1},
				ModelDistribution:            "first_only",
				SynthesisModel:               "judge",
				IncludeIntermediateResponses: true,
			},
		},
	}

	response, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse())
	require.NotNil(t, response.GetRequestBody())
	require.Equal(t, ext_proc.CommonResponse_CONTINUE, response.GetRequestBody().GetResponse().GetStatus())

	mutatedBody := response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
	var body map[string]interface{}
	require.NoError(t, json.Unmarshal(mutatedBody, &body))
	require.Equal(t, "provider/judge-v2", body["model"])
	require.Equal(t, true, body["stream"])
	require.True(t, reqCtx.LooperStreamingActive)
	require.Equal(t, config.DecisionAlgorithmReMoM, reqCtx.VSRSelectionMethod)
	require.Equal(t, "judge", reqCtx.LooperTargetModel)
	require.Equal(t, looper.TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, reqCtx.LooperIntermediateUsage)
	require.Equal(t, 2, reqCtx.LooperIterations)
	require.IsType(t, []looper.RoundResponse{}, reqCtx.LooperExecutionTrace)
}

func TestReMoMLooperStreamingDispatchServesPriorRoundWhenLaterRoundFails(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		if calls.Add(1) == 1 {
			writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
				"index": 0,
				"message": map[string]interface{}{
					"role":    "assistant",
					"content": "prior round answer",
				},
				"finish_reason": "stop",
			}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
			return
		}
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer server.Close()

	router, recorder := newConfiguredFusionStreamingRouter(t, server.URL, "vllm", "          api_key: sk-judge-secret")
	replayConfig := config.DefaultRouterReplayPluginConfig()
	request := testNeutralRequest("router-entrypoint", "compare the options")
	request.Stream = true
	reqCtx := &RequestContext{
		RequestID:                "req-remom-prior-round-fallback",
		SourceFormat:             llmprotocol.OpenAIChatV1,
		SemanticRequest:          request,
		ExpectStreamingResponse:  true,
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	decision := &config.Decision{
		Name:      "remom-stream-fallback",
		ModelRefs: []config.ModelRef{{Model: "panel-a"}},
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmReMoM,
			ReMoM: &config.ReMoMAlgorithmConfig{
				BreadthSchedule:              []int{1, 1},
				ModelDistribution:            "first_only",
				SynthesisModel:               "judge",
				IncludeIntermediateResponses: true,
			},
		},
	}

	response, err := router.handleLooperExecution(context.Background(), request, decision, reqCtx)
	require.NoError(t, err)
	require.NotNil(t, response.GetImmediateResponse())
	require.Nil(t, response.GetRequestBody())
	require.EqualValues(t, http.StatusOK, response.GetImmediateResponse().GetStatus().GetCode())
	require.Contains(t, string(response.GetImmediateResponse().GetBody()), "prior round answer")
	require.Equal(t, int32(2), calls.Load(), "fallback must not repeat the schedule or dispatch final synthesis")
	require.False(t, reqCtx.LooperStreamingActive)
	require.Equal(t, "panel-a", reqCtx.VSRSelectedModel)

	record, ok := recorder.GetRecord(reqCtx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, http.StatusOK, record.ResponseStatus)
	require.Equal(t, routerreplay.LifecycleCompleted, record.LifecycleState)
	require.NotNil(t, record.TotalTokens)
	require.Equal(t, 15, *record.TotalTokens)
}

func TestAttachLooperTraceToReplaySnapshotUsesReMoMExtension(t *testing.T) {
	ctx := &RequestContext{
		LooperStreamingActive: true,
		VSRSelectionMethod:    config.DecisionAlgorithmReMoM,
		LooperExecutionTrace: []looper.RoundResponse{{
			Round:   1,
			Breadth: 1,
			Responses: []looper.IntermediateResp{{
				Model: "panel-a", Content: "candidate answer",
			}},
		}},
	}

	encoded := attachLooperTraceToReplaySnapshot(ctx, []byte(`{"id":"chatcmpl-remom","choices":[]}`))
	var body map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(encoded, &body))
	require.Contains(t, body, llmprotocol.RouterExtensionReMoM)
	require.NotContains(t, body, "looper_trace")
}
