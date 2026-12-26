package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

const looperResponsesPreviousID = "resp_previous"

type looperResponsesStream struct {
	router *OpenAIRouter
	ctx    *RequestContext
	store  *responsestore.MemoryStore
}

func newLooperResponsesStream(t *testing.T, store bool, judgeAPIFormat string) *looperResponsesStream {
	t.Helper()
	return newLooperResponsesStreamFor(t, store, judgeAPIFormat, &config.Decision{
		Name: "fusion-responses-stream",
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmFusion,
			Fusion: &config.FusionAlgorithmConfig{
				Model:          "judge",
				AnalysisModels: []string{"panel-a", "panel-b"},
				AnalysisMode:   config.FusionAnalysisModeNone,
			},
		},
	})
}

func newLooperResponsesStreamFor(t *testing.T, store bool, judgeAPIFormat string, decision *config.Decision) *looperResponsesStream {
	t.Helper()
	panel := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": "Panel insight from " + request.Model},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18})
	}))
	t.Cleanup(panel.Close)

	router, recorder := newConfiguredFusionStreamingRouter(t, panel.URL, "vllm", "          api_key: sk-judge-secret")
	judge := router.Config.ModelConfig["judge"]
	judge.APIFormat = judgeAPIFormat
	router.Config.ModelConfig["judge"] = judge
	objectStore, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, objectStore.Close()) })
	require.NoError(t, objectStore.StoreResponse(context.Background(), &responseapi.StoredResponse{
		ID: looperResponsesPreviousID, Object: "response", Status: "completed",
	}))
	router.ResponseAPIFilter = NewResponseAPIFilter(objectStore)

	replayConfig := config.DefaultRouterReplayPluginConfig()
	replayConfig.PromptCapture = config.PromptCaptureRaw
	ctx := &RequestContext{
		RequestID:                "req-looper-responses-stream",
		Headers:                  map[string]string{},
		SourceFormat:             llmprotocol.OpenAIResponsesV1,
		TraceContext:             context.Background(),
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	raw, err := json.Marshal(map[string]interface{}{
		"model":                "router-entrypoint",
		"input":                "Compare distributed consensus protocols",
		"stream":               true,
		"store":                store,
		"previous_response_id": looperResponsesPreviousID,
		"tools": []map[string]interface{}{{
			"type": "function", "name": "get_weather",
			"parameters": map[string]interface{}{"type": "object", "properties": map[string]interface{}{"city": map[string]string{"type": "string"}}},
		}},
	})
	require.NoError(t, err)
	request, rejected := router.prepareProtocolRequest(raw, ctx)
	require.Nil(t, rejected)
	require.True(t, ctx.ExpectStreamingResponse)
	_, err = router.extractRequestSignalSnapshot(ctx)
	require.NoError(t, err)

	ctx.VSRSelectedDecision = decision
	ctx.VSRSelectedDecisionName = decision.Name

	response, err := router.handleLooperExecution(context.Background(), request, decision, ctx)
	require.NoError(t, err)
	require.Nil(t, response.GetImmediateResponse(), "the synthesis stage must stream through Envoy, not buffer")
	common := response.GetRequestBody().GetResponse()
	require.Equal(t, ext_proc.CommonResponse_CONTINUE, common.GetStatus())
	wantPath := map[string]string{config.APIFormatChatCompletions: "/v1/chat/completions", config.APIFormatResponses: "/v1/responses"}[judgeAPIFormat]
	require.Equal(t, wantPath, headerValuesByName(common.GetHeaderMutation().GetSetHeaders())[":path"])
	var dispatched map[string]interface{}
	require.NoError(t, json.Unmarshal(common.GetBodyMutation().GetBody(), &dispatched))
	require.Equal(t, "provider/judge-v2", dispatched["model"])
	require.Equal(t, true, dispatched["stream"])
	require.True(t, ctx.LooperStreamingActive)
	return &looperResponsesStream{router: router, ctx: ctx, store: objectStore}
}

// relay sends the synthesis backend's reply through the response phases and
// returns what each body message released to the client.
func (s *looperResponsesStream) relay(t *testing.T, contentType string, bodies ...string) []string {
	t.Helper()
	_, err := s.router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &ext_proc.HttpHeaders{Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
			{Key: ":status", Value: "200"},
			{Key: "content-type", Value: contentType},
		}}},
	}, s.ctx)
	require.NoError(t, err)
	released := make([]string, 0, len(bodies))
	for index, body := range bodies {
		reply, bodyErr := s.router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
			ResponseBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: index == len(bodies)-1},
		}, s.ctx)
		require.NoError(t, bodyErr)
		require.Nil(t, reply.GetImmediateResponse(), "body %d", index)
		released = append(released, string(reply.GetResponseBody().GetResponse().GetBodyMutation().GetBody()))
	}
	return released
}

func chatSSE(chunk string) string {
	return "data: " + chunk + "\n\n"
}

type responsesStreamEvent struct {
	Type     string `json:"type"`
	Delta    string `json:"delta"`
	Response *struct {
		ID                 string `json:"id"`
		Model              string `json:"model"`
		PreviousResponseID string `json:"previous_response_id"`
	} `json:"response"`
}

func decodeResponsesStreamEvents(t *testing.T, body string) []responsesStreamEvent {
	t.Helper()
	var events []responsesStreamEvent
	for _, line := range strings.Split(body, "\n") {
		payload, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		var event responsesStreamEvent
		require.NoError(t, json.Unmarshal([]byte(payload), &event))
		events = append(events, event)
	}
	return events
}

func TestLooperResponsesStreamingDeliversNativeEventsWithPublicIdentity(t *testing.T) {
	stream := newLooperResponsesStream(t, true, config.APIFormatChatCompletions)
	released := stream.relay(t, "text/event-stream",
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","content":"Raft and "},"finish_reason":null}]}`),
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"content":"Paxos converge."},"finish_reason":"stop"}]}`),
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}`)+"data: [DONE]\n\n",
	)

	// The first delta leaves before the synthesis stage completes.
	first := decodeResponsesStreamEvents(t, released[0])
	require.Equal(t, "response.created", first[0].Type)
	require.Equal(t, "response.output_text.delta", first[len(first)-1].Type)
	require.Equal(t, "Raft and ", first[len(first)-1].Delta)
	require.NotContains(t, released[0], "response.completed")

	clientBody := strings.Join(released, "")
	require.NotContains(t, clientBody, "provider/judge-v2")
	require.NotContains(t, clientBody, "data: [DONE]")
	publicID := stream.ctx.ResponseObjectState.GeneratedResponseID
	require.True(t, strings.HasPrefix(publicID, "resp_"))
	objects := 0
	for _, event := range decodeResponsesStreamEvents(t, clientBody) {
		if event.Response == nil {
			continue
		}
		objects++
		require.Equal(t, publicID, event.Response.ID)
		require.Equal(t, "router-entrypoint", event.Response.Model)
		require.Equal(t, looperResponsesPreviousID, event.Response.PreviousResponseID)
	}
	require.Equal(t, 3, objects, "response.created, response.in_progress and response.completed")

	stored, err := stream.store.GetResponse(context.Background(), publicID)
	require.NoError(t, err)
	require.Equal(t, "router-entrypoint", stored.Model)
	require.Equal(t, "Raft and Paxos converge.", stored.OutputText)
	require.Equal(t, looperResponsesPreviousID, stored.PreviousResponseID)
	assertStoredResponseMatchesClientOutput(t, stream.router.ResponseAPIFilter, publicID, []byte(clientBody), true)

	record, ok := stream.ctx.RouterReplayRecorder.GetRecord(stream.ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, 24+18, *record.PromptTokens)
	require.Equal(t, 12+7, *record.CompletionTokens)
	require.Equal(t, 36+25, *record.TotalTokens)
	var replayBody map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(record.ResponseBody), &replayBody))
	require.Equal(t, "response", replayBody["object"])
	require.Equal(t, publicID, replayBody["id"])
	require.Contains(t, replayBody, "fusion")
}

func TestLooperResponsesStreamingDeliversReMoMFinalSynthesis(t *testing.T) {
	stream := newLooperResponsesStreamFor(t, true, config.APIFormatChatCompletions, &config.Decision{
		Name:      "remom-responses-stream",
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
	})
	released := stream.relay(t, "text/event-stream",
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","content":"Option B "},"finish_reason":null}]}`),
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"content":"holds up."},"finish_reason":"stop"}]}`)+"data: [DONE]\n\n",
	)
	require.NotContains(t, released[0], "response.completed")
	clientBody := strings.Join(released, "")
	require.Contains(t, clientBody, "response.completed")
	require.NotContains(t, clientBody, "provider/judge-v2")
	require.NotContains(t, clientBody, "reasoning_mom_responses")
	for _, diagnostic := range stream.ctx.ProtocolDiagnostics {
		require.NotEqual(t, "reasoning_mom_responses", diagnostic.Field)
	}

	publicID := stream.ctx.ResponseObjectState.GeneratedResponseID
	stored, err := stream.store.GetResponse(context.Background(), publicID)
	require.NoError(t, err)
	require.Equal(t, "router-entrypoint", stored.Model)
	require.Equal(t, "Option B holds up.", stored.OutputText)
	record, ok := stream.ctx.RouterReplayRecorder.GetRecord(stream.ctx.RouterReplayID)
	require.True(t, ok)
	var replayBody map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(record.ResponseBody), &replayBody))
	require.Equal(t, "response", replayBody["object"])
	require.Contains(t, replayBody, "reasoning_mom_responses")
}

// A ReMoM schedule that stops early serves its prior round without dispatching
// the synthesis; a Responses client still receives a complete, stored stream.
func TestLooperResponsesStreamingServesReMoMPriorRoundFallback(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		if calls.Add(1) == 1 {
			writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{
				"index":         0,
				"message":       map[string]interface{}{"role": "assistant", "content": "prior round answer"},
				"finish_reason": "stop",
			}}, map[string]int64{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
			return
		}
		w.WriteHeader(http.StatusBadGateway)
	}))
	t.Cleanup(server.Close)

	router, recorder := newConfiguredFusionStreamingRouter(t, server.URL, "vllm", "          api_key: sk-judge-secret")
	objectStore, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, objectStore.Close()) })
	router.ResponseAPIFilter = NewResponseAPIFilter(objectStore)
	replayConfig := config.DefaultRouterReplayPluginConfig()
	ctx := &RequestContext{
		RequestID:                "req-remom-responses-prior-round",
		Headers:                  map[string]string{},
		SourceFormat:             llmprotocol.OpenAIResponsesV1,
		TraceContext:             context.Background(),
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	raw, err := json.Marshal(map[string]interface{}{"model": "router-entrypoint", "input": "compare the options", "stream": true, "store": true})
	require.NoError(t, err)
	request, rejected := router.prepareProtocolRequest(raw, ctx)
	require.Nil(t, rejected)
	decision := &config.Decision{
		Name:      "remom-responses-fallback",
		ModelRefs: []config.ModelRef{{Model: "panel-a"}},
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmReMoM,
			ReMoM: &config.ReMoMAlgorithmConfig{
				BreadthSchedule:   []int{1, 1},
				ModelDistribution: "first_only",
				SynthesisModel:    "judge",
			},
		},
	}
	ctx.VSRSelectedDecision = decision
	ctx.VSRSelectedDecisionName = decision.Name

	response, err := router.handleLooperExecution(context.Background(), request, decision, ctx)
	require.NoError(t, err)
	immediate := response.GetImmediateResponse()
	require.NotNil(t, immediate)
	require.EqualValues(t, http.StatusOK, immediate.GetStatus().GetCode())
	require.Equal(t, int32(2), calls.Load(), "fallback must not dispatch final synthesis")
	require.False(t, ctx.LooperStreamingActive)
	events := decodeResponsesStreamEvents(t, string(immediate.GetBody()))
	require.Equal(t, "response.created", events[0].Type)
	require.Equal(t, "response.completed", events[len(events)-1].Type)

	publicID := ctx.ResponseObjectState.GeneratedResponseID
	stored, err := objectStore.GetResponse(context.Background(), publicID)
	require.NoError(t, err)
	require.Equal(t, "prior round answer", stored.OutputText)
}

func TestLooperResponsesStreamingDeliversToolCallDeltas(t *testing.T) {
	stream := newLooperResponsesStream(t, true, config.APIFormatChatCompletions)
	released := stream.relay(t, "text/event-stream",
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}`),
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":"tool_calls"}]}`),
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}`)+"data: [DONE]\n\n",
	)
	var types []string
	for _, event := range decodeResponsesStreamEvents(t, released[1]) {
		types = append(types, event.Type)
	}
	require.Equal(t, []string{
		"response.function_call_arguments.delta",
		"response.function_call_arguments.done",
		"response.output_item.done",
	}, types)
	clientBody := strings.Join(released, "")
	require.Contains(t, clientBody, `"delta":"{\"city\":\"Paris\"}"`)
	require.Contains(t, clientBody, "response.completed")

	stored, err := stream.store.GetResponse(context.Background(), stream.ctx.ResponseObjectState.GeneratedResponseID)
	require.NoError(t, err)
	require.Len(t, stored.Output, 1)
	require.Equal(t, "function_call", stored.Output[0].Type)
	require.Equal(t, "call_1", stored.Output[0].CallID)
	require.Equal(t, "get_weather", stored.Output[0].Name)
	require.JSONEq(t, `{"city":"Paris"}`, stored.Output[0].Arguments)
}

func TestLooperResponsesStreamingNeverPersistsAnIncompleteStream(t *testing.T) {
	stream := newLooperResponsesStream(t, true, config.APIFormatChatCompletions)
	released := stream.relay(t, "text/event-stream",
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","content":"Raft and "},"finish_reason":null}]}`),
		"",
	)
	clientBody := strings.Join(released, "")
	require.Contains(t, clientBody, "response.output_text.delta")
	require.NotContains(t, clientBody, "response.completed")
	require.True(t, stream.ctx.StreamingAborted)

	_, err := stream.store.GetResponse(context.Background(), stream.ctx.ResponseObjectState.GeneratedResponseID)
	require.ErrorIs(t, err, responsestore.ErrNotFound)
	record, ok := stream.ctx.RouterReplayRecorder.GetRecord(stream.ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
	require.Equal(t, "upstream_stream_incomplete", record.TerminalReason)
}

func TestLooperResponsesStreamingHonorsStoreFalse(t *testing.T) {
	stream := newLooperResponsesStream(t, false, config.APIFormatChatCompletions)
	released := stream.relay(t, "text/event-stream",
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","content":"Raft."},"finish_reason":"stop"}]}`),
		chatSSE(`{"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1700000000,"model":"provider/judge-v2","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}`)+"data: [DONE]\n\n",
	)
	require.Contains(t, strings.Join(released, ""), "response.completed")
	_, err := stream.store.GetResponse(context.Background(), stream.ctx.ResponseObjectState.GeneratedResponseID)
	require.ErrorIs(t, err, responsestore.ErrNotFound)
}

// A synthesis backend that ignores stream:true answers with one JSON object;
// the Responses client still receives a complete event stream.
func TestLooperResponsesStreamingBridgesABufferedChatAnswer(t *testing.T) {
	const completion = `{"id":"chatcmpl-synth",%s"created":1700000000,"model":"provider/judge-v2","choices":[{"index":0,"message":{"role":"assistant","content":"Raft and Paxos converge."},"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}`
	for name, object := range map[string]string{"with_object": `"object":"chat.completion",`, "without_object": ""} {
		t.Run(name, func(t *testing.T) {
			stream := newLooperResponsesStream(t, true, config.APIFormatChatCompletions)
			released := stream.relay(t, "application/json", fmt.Sprintf(completion, object))
			clientBody := strings.Join(released, "")
			require.Contains(t, clientBody, "response.output_text.delta")
			require.Contains(t, clientBody, "response.completed")
			require.NotContains(t, clientBody, "provider/judge-v2")

			publicID := stream.ctx.ResponseObjectState.GeneratedResponseID
			stored, err := stream.store.GetResponse(context.Background(), publicID)
			require.NoError(t, err)
			require.Equal(t, "Raft and Paxos converge.", stored.OutputText)
			assertStoredResponseMatchesClientOutput(t, stream.router.ResponseAPIFilter, publicID, []byte(clientBody), true)
			record, ok := stream.ctx.RouterReplayRecorder.GetRecord(stream.ctx.RouterReplayID)
			require.True(t, ok)
			require.Equal(t, 24+18, *record.PromptTokens)
		})
	}
}

// A Chat backend that answers the synthesis with an HTTP 200 error object has
// not produced a completion, so it is not bridged into a successful stream.
func TestLooperResponsesStreamingKeepsABufferedChatErrorAFailure(t *testing.T) {
	stream := newLooperResponsesStream(t, true, config.APIFormatChatCompletions)
	_, err := stream.router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
		ResponseHeaders: &ext_proc.HttpHeaders{Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
			{Key: ":status", Value: "200"},
			{Key: "content-type", Value: "application/json"},
		}}},
	}, stream.ctx)
	require.NoError(t, err)
	reply, err := stream.router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: []byte(`{"error":{"message":"synthesis backend overloaded"}}`), EndOfStream: true},
	}, stream.ctx)
	require.NoError(t, err)
	require.Equal(t, typev3.StatusCode_BadGateway, reply.GetImmediateResponse().GetStatus().GetCode())
	_, err = stream.store.GetResponse(context.Background(), stream.ctx.ResponseObjectState.GeneratedResponseID)
	require.ErrorIs(t, err, responsestore.ErrNotFound)
}

// The bridge for a Responses backend that ignores stream:true still serves a
// Looper stage dispatched to one.
func TestLooperResponsesStreamingBridgesABufferedResponsesAnswer(t *testing.T) {
	stream := newLooperResponsesStream(t, true, config.APIFormatResponses)
	released := stream.relay(t, "application/json",
		`{"id":"resp_upstream","object":"response","created_at":1700000000,"model":"provider/judge-v2","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Raft and Paxos converge.","annotations":[]}]}],"usage":{"input_tokens":18,"output_tokens":7,"total_tokens":25}}`,
	)
	clientBody := strings.Join(released, "")
	require.Contains(t, clientBody, "response.output_text.delta")
	require.Contains(t, clientBody, "response.completed")
	require.NotContains(t, clientBody, "provider/judge-v2")
	require.NotContains(t, clientBody, "resp_upstream")

	publicID := stream.ctx.ResponseObjectState.GeneratedResponseID
	stored, err := stream.store.GetResponse(context.Background(), publicID)
	require.NoError(t, err)
	require.Equal(t, "router-entrypoint", stored.Model)
	require.Equal(t, "Raft and Paxos converge.", stored.OutputText)
	assertStoredResponseMatchesClientOutput(t, stream.router.ResponseAPIFilter, publicID, []byte(clientBody), true)
	record, ok := stream.ctx.RouterReplayRecorder.GetRecord(stream.ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, 24+18, *record.PromptTokens)
}

// A Fusion stage whose output contract rewrites the answer cannot stream; a
// Responses client gets the same buffered answer whether Looper streaming is
// on or off.
func TestLooperResponsesStreamingOutputContractStaysBuffered(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string `json:"model"`
		}
		require.NoError(t, json.NewDecoder(r.Body).Decode(&request))
		writeFusionReplayCompletion(w, request.Model, []map[string]interface{}{{"index": 0, "message": map[string]interface{}{"role": "assistant", "content": "B"}, "finish_reason": "stop"}}, map[string]int64{"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3})
	}))
	defer server.Close()
	rendered := map[bool][]llmprotocol.Diagnostic{}
	for _, enabled := range []bool{false, true} {
		router, ctx, _ := quorumFallbackRouter(server.URL)
		router.Config.Looper.Streaming.Enabled = &enabled
		ctx.SourceFormat = llmprotocol.OpenAIResponsesV1
		ctx.TraceContext = context.Background()
		request, rejected := router.prepareProtocolRequest(looperIngressBody(t, llmprotocol.OpenAIResponsesV1, true), ctx)
		require.Nil(t, rejected)
		decision := &config.Decision{
			Name: "fusion-output-contract", ModelRefs: []config.ModelRef{{Model: "panel-a"}},
			OutputContractSpec: &config.OutputContractSpec{
				Type: "choice", ChoiceSet: &config.OutputContractChoiceSetSpec{Values: []string{"A", "B"}},
				Render: &config.OutputContractRenderSpec{Mode: "template", Template: "The answer is {choice}."},
			},
			Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmFusion, OnError: "fail", Fusion: &config.FusionAlgorithmConfig{
				Model: "judge", AnalysisModels: []string{"panel-a"}, AnalysisMode: config.FusionAnalysisModeNone,
			}},
		}
		ctx.VSRSelectedDecision = decision
		response, err := router.handleLooperExecution(context.Background(), request, decision, ctx)
		require.NoError(t, err)
		require.False(t, ctx.LooperStreamingActive)
		immediate := response.GetImmediateResponse()
		require.NotNil(t, immediate)
		require.EqualValues(t, 200, immediate.GetStatus().GetCode())
		require.Equal(t, "text/event-stream", immediateHeaderValue(response, "content-type"))
		require.Contains(t, string(immediate.GetBody()), "The answer is B.")
		require.Contains(t, string(immediate.GetBody()), "event: response.completed")
		rendered[enabled] = ctx.ProtocolDiagnostics
	}
	require.Equal(t, rendered[false], rendered[true])
}
