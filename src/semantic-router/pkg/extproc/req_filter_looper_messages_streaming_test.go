package extproc

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	http_ext "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

var chatSynthesisStream = []string{
	`data: {"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","content":"Raft and "},"finish_reason":null}]}` + "\n\n",
	`data: {"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"content":"Paxos converge."},"finish_reason":"stop"}]}` + "\n\n",
	`data: {"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1,"model":"provider/judge-v2","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}` + "\n\n" + "data: [DONE]\n\n",
}

var messagesSynthesisStream = []string{
	"event: message_start\n" + `data: {"type":"message_start","message":{"id":"msg_synth","type":"message","role":"assistant","model":"provider/judge-v2","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":18,"output_tokens":1}}}` + "\n\n" +
		"event: content_block_start\n" + `data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\n" +
		"event: content_block_delta\n" + `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Raft and "}}` + "\n\n",
	"event: content_block_delta\n" + `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Paxos converge."}}` + "\n\n",
	"event: content_block_stop\n" + `data: {"type":"content_block_stop","index":0}` + "\n\n" +
		"event: message_delta\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":7}}` + "\n\n" +
		"event: message_stop\n" + `data: {"type":"message_stop"}` + "\n\n",
}

const messagesFusionTurn = `[{"role":"user","content":"Compare distributed consensus protocols"}]`

// messagesFusionPanel serves both panel models, 12 prompt and 6 completion
// tokens a call, and counts the calls.
func messagesFusionPanel(t *testing.T) (string, *atomic.Int64) {
	t.Helper()
	calls := &atomic.Int64{}
	panel := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		writeFusionReplayCompletion(w, "panel", []map[string]interface{}{{
			"index":         0,
			"message":       map[string]interface{}{"role": "assistant", "content": "Panel answer"},
			"finish_reason": "stop",
		}}, map[string]int64{"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18})
	}))
	t.Cleanup(panel.Close)
	return panel.URL, calls
}

// messagesLooperDecision calls both panel models once and has the judge write
// the synthesis, with Fusion or with a one-round ReMoM.
func messagesLooperDecision(algorithm string) *config.Decision {
	if algorithm == config.DecisionAlgorithmReMoM {
		return &config.Decision{
			Name:      "remom-messages-stream",
			ModelRefs: []config.ModelRef{{Model: "panel-a"}, {Model: "panel-b"}},
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmReMoM,
				ReMoM: &config.ReMoMAlgorithmConfig{
					BreadthSchedule:   []int{2},
					ModelDistribution: "equal",
					SynthesisModel:    "judge",
				},
			},
		}
	}
	return &config.Decision{
		Name: "fusion-messages-stream",
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmFusion,
			Fusion: &config.FusionAlgorithmConfig{
				Model:          "judge",
				AnalysisModels: []string{"panel-a", "panel-b"},
				AnalysisMode:   config.FusionAnalysisModeNone,
			},
		},
	}
}

// messagesLooperRequest runs a Messages client's streamed Looper request up to
// the synthesis, with a judge whose backend speaks judgeFormat. It returns the
// Router's answer to the request phase and the number of panel calls made.
func messagesLooperRequest(
	t *testing.T, algorithm, judgeFormat, messages string,
) (*OpenAIRouter, *RequestContext, *ext_proc.ProcessingResponse, int64) {
	t.Helper()
	panelURL, panelCalls := messagesFusionPanel(t)
	router, recorder := newConfiguredFusionStreamingRouter(t, panelURL, "vllm", "          api_key: sk-judge-secret")
	judge := router.Config.ModelConfig["judge"]
	judge.APIFormat = judgeFormat
	router.Config.ModelConfig["judge"] = judge

	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(
		`{"model":"router-entrypoint","max_tokens":256,"stream":true,"tools":[`+weatherTool+`],"messages":`+messages+`}`,
	))
	require.NoError(t, err)
	replayConfig := config.DefaultRouterReplayPluginConfig()
	ctx := &RequestContext{
		RequestID:                "req-messages-looper-stream",
		Headers:                  map[string]string{},
		SourceFormat:             llmprotocol.AnthropicMessagesV1,
		SemanticRequest:          &request,
		ProtocolEnvelope:         envelope,
		ExpectStreamingResponse:  true,
		RouterReplayRecorder:     recorder,
		RouterReplayPluginConfig: &replayConfig,
	}
	response, err := router.handleLooperExecution(context.Background(), &request, messagesLooperDecision(algorithm), ctx)
	require.NoError(t, err)
	return router, ctx, response, panelCalls.Load()
}

// messagesFusionStream is messagesLooperStream for a Fusion decision.
func messagesFusionStream(t *testing.T, judgeFormat string) (*OpenAIRouter, *RequestContext, []byte) {
	t.Helper()
	return messagesLooperStream(t, config.DecisionAlgorithmFusion, judgeFormat)
}

// messagesLooperStream is messagesLooperRequest for a turn the Router streams,
// with the body it sends the judge.
func messagesLooperStream(t *testing.T, algorithm, judgeFormat string) (*OpenAIRouter, *RequestContext, []byte) {
	t.Helper()
	router, ctx, response, _ := messagesLooperRequest(t, algorithm, judgeFormat, messagesFusionTurn)
	require.Nil(t, response.GetImmediateResponse(), "the synthesis was buffered or refused")
	require.True(t, ctx.LooperStreamingActive)
	return router, ctx, response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
}

// requireTurnUsage checks that Replay settled the panel's two calls together
// with the synthesis call's input and output tokens.
func requireTurnUsage(t *testing.T, ctx *RequestContext, state string, input, output int) {
	t.Helper()
	require.True(t, ctx.LooperUsageSettled)
	record, ok := ctx.RouterReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, state, record.LifecycleState)
	assertReplayTokenCount(t, "prompt", record.PromptTokens, 2*12+input)
	assertReplayTokenCount(t, "completion", record.CompletionTokens, 2*6+output)
	assertReplayTokenCount(t, "total", record.TotalTokens, 2*18+input+output)
}

// upstreamResponseModel is the model the upstream span says answered.
func upstreamResponseModel(spans *tracetest.SpanRecorder) string {
	for _, span := range spans.Ended() {
		if span.Name() == tracing.SpanUpstreamRequest {
			return traceAttributes(span)["gen_ai.response.model"].AsString()
		}
	}
	return ""
}

// A Messages client of a streamed Fusion or ReMoM answer sees the model it asked
// for, never the judge the Router sent the synthesis to, whichever format the
// judge's backend speaks. It reads the synthesis call's usage, as a Chat client
// does: message_start counts the prompt the judge received, which message_delta
// then reports as the backend counted it. Router Replay settles the whole turn,
// and the upstream span names the model that answered.
func TestLooperStreamingMessagesClientReadsTheSynthesis(t *testing.T) {
	for _, tc := range []struct {
		name        string
		algorithm   string
		judgeFormat string
		upstream    []string
		// startInput is the input count the judge's own message_start reports,
		// 0 for a Chat judge, which reports usage only at the end.
		startInput int64
	}{
		{name: "Fusion, Chat judge", algorithm: config.DecisionAlgorithmFusion, judgeFormat: config.APIFormatOpenAI, upstream: chatSynthesisStream},
		{name: "Fusion, Messages judge", algorithm: config.DecisionAlgorithmFusion, judgeFormat: config.APIFormatAnthropic, upstream: messagesSynthesisStream, startInput: 18},
		{name: "ReMoM, Chat judge", algorithm: config.DecisionAlgorithmReMoM, judgeFormat: config.APIFormatOpenAI, upstream: chatSynthesisStream},
		{name: "ReMoM, Messages judge", algorithm: config.DecisionAlgorithmReMoM, judgeFormat: config.APIFormatAnthropic, upstream: messagesSynthesisStream, startInput: 18},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spans := routingTraceRecorder(t)
			router, ctx, sent := messagesLooperStream(t, tc.algorithm, tc.judgeFormat)
			require.Equal(t, tc.algorithm, ctx.VSRSelectionMethod)
			startInput := tc.startInput
			if startInput == 0 {
				synthesis, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, sent)
				require.NoError(t, err, "%s", sent)
				startInput = int64(estimateCountTokens(&synthesis))
				require.Greater(t, startInput, int64(estimateCountTokens(ctx.SemanticRequest)), "the judge's prompt carries the panel's answers")
			}

			streamed := answerMessagesTurn(t, router, ctx, "text/event-stream", tc.upstream...)
			events := messagesStreamEvents(t, streamed)
			require.Equal(t, "message_start", events[0].Type, streamed)
			require.Equal(t, "router-entrypoint", events[0].Message.Model, streamed)
			require.NotContains(t, streamed, "judge")
			require.Contains(t, streamed, `"text":"Raft and "`)
			require.Contains(t, streamed, `"text":"Paxos converge."`)
			require.Equal(t, startInput, events[0].Message.Usage.InputTokens, streamed)
			final := events[len(events)-2]
			require.Equal(t, "message_delta", final.Type, streamed)
			require.EqualValues(t, 18, final.Usage.InputTokens)
			require.EqualValues(t, 7, final.Usage.OutputTokens)

			require.Equal(t, "message_stop", events[len(events)-1].Type, streamed)
			requireTurnUsage(t, ctx, routerreplay.LifecycleCompleted, 18, 7)
			require.Equal(t, "provider/judge-v2", upstreamResponseModel(spans))
		})
	}
}

// A Messages request resolves its entrypoint as a Chat request does, so one
// that names a Fusion recipe's entrypoint streams under that name.
func TestLooperStreamingMessagesClientOfANamedEntrypoint(t *testing.T) {
	for _, tc := range []struct {
		name        string
		judgeFormat string
		path        string
		upstream    []string
	}{
		{name: "Chat judge", judgeFormat: config.APIFormatOpenAI, path: "/v1/chat/completions", upstream: chatSynthesisStream},
		{name: "Messages judge", judgeFormat: config.APIFormatAnthropic, path: "/v1/messages", upstream: messagesSynthesisStream},
	} {
		t.Run(tc.name, func(t *testing.T) {
			panelURL, _ := messagesFusionPanel(t)
			cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: judge
  models:
    - name: panel-a
      backend_refs: [{name: a, provider: vllm, endpoint: ` + panelURL + `}]
    - name: panel-b
      backend_refs: [{name: b, provider: vllm, endpoint: ` + panelURL + `}]
    - name: judge
      provider_model_id: provider/judge-v2
      api_format: ` + tc.judgeFormat + `
      backend_refs: [{name: j, provider: vllm, endpoint: ` + panelURL + `}]
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: default, default: true}
  - {model_names: [team/fusion], recipe: fusion}
recipes:
  - name: default
  - name: fusion
    decisions:
      - name: fuse
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: panel-a}, {model: panel-b}]
        algorithm:
          type: fusion
          fusion: {model: judge, analysis_models: [panel-a, panel-b], analysis_mode: none}
`))
			require.NoError(t, err)
			enabled := true
			cfg.Looper.Streaming.Enabled = &enabled
			router, err := buildOpenAIRouterFromConfig(cfg)
			require.NoError(t, err)
			t.Cleanup(func() { _ = router.Close() })
			router.CredentialResolver = newTestCredentialResolver(cfg)
			router.hopCaller = directLooperHops(panelURL)

			ctx := &RequestContext{Headers: map[string]string{}}
			require.NoError(t, router.processRequestHeaders(NewMockStream(nil), newRequestHeaders("POST", "/v1/messages"), ctx))
			replies := NewMockStream(nil)
			require.NoError(t, router.processRequestBody(replies, &ext_proc.ProcessingRequest_RequestBody{
				RequestBody: &ext_proc.HttpBody{
					Body:        []byte(`{"model":"team/fusion","max_tokens":256,"stream":true,"messages":` + messagesFusionTurn + `}`),
					EndOfStream: true,
				},
			}, ctx))
			require.Len(t, replies.Responses, 1)
			dispatched := replies.Responses[0]
			require.Nil(t, dispatched.GetImmediateResponse(), "the synthesis was buffered or refused")
			require.True(t, ctx.LooperStreamingActive)
			require.Equal(t, tc.path, headerValueForTest(dispatched.GetRequestBody().GetResponse().GetHeaderMutation(), ":path"))

			streamed := answerMessagesTurn(t, router, ctx, "text/event-stream", tc.upstream...)
			events := messagesStreamEvents(t, streamed)
			require.Equal(t, "message_start", events[0].Type)
			require.Equal(t, "team/fusion", events[0].Message.Model)
			require.Equal(t, "message_stop", events[len(events)-1].Type)
		})
	}
}

var chatSynthesisToolStream = []string{
	`data: {"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_weather","type":"function","function":{"name":"lookup","arguments":"{\"city\":"}}]},"finish_reason":null}]}` + "\n\n",
	`data: {"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1,"model":"provider/judge-v2","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"Paris\"}"}}]},"finish_reason":"tool_calls"}]}` + "\n\n",
	`data: {"id":"chatcmpl-synth","object":"chat.completion.chunk","created":1,"model":"provider/judge-v2","choices":[],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}` + "\n\n" + "data: [DONE]\n\n",
}

var messagesSynthesisToolStream = []string{
	"event: message_start\n" + `data: {"type":"message_start","message":{"id":"msg_synth","type":"message","role":"assistant","model":"provider/judge-v2","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":18,"output_tokens":1}}}` + "\n\n" +
		"event: content_block_start\n" + `data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_weather","name":"lookup","input":{}}}` + "\n\n" +
		"event: content_block_delta\n" + `data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"city\":"}}` + "\n\n",
	"event: content_block_delta\n" + `data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"Paris\"}"}}` + "\n\n",
	"event: content_block_stop\n" + `data: {"type":"content_block_stop","index":0}` + "\n\n" +
		"event: message_delta\n" + `data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":7}}` + "\n\n" +
		"event: message_stop\n" + `data: {"type":"message_stop"}` + "\n\n",
}

// A tool call in the synthesis reaches a Messages client as a tool_use block
// whose input_json_delta events join to the call's whole arguments.
func TestLooperStreamingMessagesClientGetsTheToolCall(t *testing.T) {
	for _, tc := range []struct {
		name        string
		judgeFormat string
		upstream    []string
		toolID      string
	}{
		{name: "Chat judge", judgeFormat: config.APIFormatOpenAI, upstream: chatSynthesisToolStream, toolID: translatedAnthropicID("toolu_", "call_weather")},
		{name: "Messages judge", judgeFormat: config.APIFormatAnthropic, upstream: messagesSynthesisToolStream, toolID: "toolu_weather"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, _ := messagesFusionStream(t, tc.judgeFormat)
			streamed := answerMessagesTurn(t, router, ctx, "text/event-stream", tc.upstream...)
			var started int
			var arguments, stopReason string
			for _, event := range messagesStreamEvents(t, streamed) {
				switch event.Type {
				case "content_block_start":
					started++
					require.Equal(t, "tool_use", event.ContentBlock.Type, streamed)
					require.Equal(t, tc.toolID, event.ContentBlock.ID)
				case "content_block_delta":
					require.Equal(t, "input_json_delta", event.Delta.Type, streamed)
					arguments += event.Delta.PartialJSON
				case "message_delta":
					stopReason = event.Delta.StopReason
				}
			}
			require.Equal(t, 1, started, streamed)
			require.JSONEq(t, `{"city":"Paris"}`, arguments)
			require.Equal(t, "tool_use", stopReason)
		})
	}
}

// partialSynthesisTokens is what Replay estimates for a synthesis that ended
// after its first piece of text, "Raft and ".
func partialSynthesisTokens(t *testing.T) int {
	t.Helper()
	estimate := contextcompression.EstimateTokens("Raft and ")
	require.Positive(t, estimate)
	return estimate
}

// A synthesis that fails or stops halfway ends a Messages client's stream with
// an error event after the text it already sent, never with message_stop.
func TestLooperStreamingMessagesClientSeesTheSynthesisFail(t *testing.T) {
	chatError := `data: {"error":{"message":"judge overloaded","type":"vendor_overloaded","param":null,"code":"provider_overloaded"}}` + "\n\n"
	messagesError := "event: error\n" + `data: {"type":"error","error":{"type":"overloaded_error","message":"judge overloaded"}}` + "\n\n"
	for _, tc := range []struct {
		name        string
		judgeFormat string
		upstream    []string
		message     string
	}{
		{name: "Chat judge reports an error", judgeFormat: config.APIFormatOpenAI, upstream: []string{chatSynthesisStream[0], chatError}, message: "judge overloaded"},
		{name: "Messages judge reports an error", judgeFormat: config.APIFormatAnthropic, upstream: []string{messagesSynthesisStream[0], messagesError}, message: "judge overloaded"},
		{name: "Chat judge is cut off", judgeFormat: config.APIFormatOpenAI, upstream: chatSynthesisStream[:1], message: "upstream stream ended before completion"},
		{name: "Messages judge is cut off", judgeFormat: config.APIFormatAnthropic, upstream: messagesSynthesisStream[:1], message: "upstream stream ended before completion"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, _ := messagesFusionStream(t, tc.judgeFormat)
			streamed := answerMessagesTurn(t, router, ctx, "text/event-stream", tc.upstream...)
			require.Contains(t, streamed, `"text":"Raft and "`)
			require.NotContains(t, streamed, "message_stop")
			require.Equal(t, 1, strings.Count(streamed, "event: error\n"), streamed)
			events := messagesStreamEvents(t, streamed)
			last := events[len(events)-1]
			require.Equal(t, "error", last.Type, streamed)
			require.Equal(t, tc.message, last.Error.Message)

			requireTurnUsage(t, ctx, routerreplay.LifecycleFailed, 0, partialSynthesisTokens(t))
		})
	}
}

// readWholeJudgeAnswer runs a judge's reply that is one JSON object, not a
// stream, through the response phases. It returns the content type the client
// is told and the Router's answer to the body.
func readWholeJudgeAnswer(t *testing.T, router *OpenAIRouter, ctx *RequestContext, body string) (string, *ext_proc.ProcessingResponse) {
	t.Helper()
	headers, err := router.handleResponseHeaders(looperTransportHeaders(http.StatusOK, "application/json"), ctx)
	require.NoError(t, err)
	require.NotEqual(t, http_ext.ProcessingMode_STREAMED, headers.GetModeOverride().GetResponseBodyMode(), "the object must arrive whole")
	answer, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
	}, ctx)
	require.NoError(t, err)
	return headerValueForTest(headers.GetResponseHeaders().GetResponse().GetHeaderMutation(), "content-type"), answer
}

// A judge's backend may ignore stream: true and send one JSON object. The
// Messages client still reads the event stream it asked for, under the model it
// asked for, and Replay settles the usage the object reports.
func TestLooperStreamingMessagesClientOfAJudgeThatDoesNotStream(t *testing.T) {
	const chatAnswer = `"id":"chatcmpl-synth","created":1,"model":"provider/judge-v2","choices":[{"index":0,"message":{"role":"assistant",` +
		`"content":"Raft and Paxos","tool_calls":[{"id":"call_weather","type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Paris\"}"}}]},` +
		`"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":18,"completion_tokens":7,"total_tokens":25}}`
	const messagesAnswer = `{"id":"msg_synth","type":"message","role":"assistant","model":"provider/judge-v2","content":[{"type":"text","text":"Raft and Paxos"},` +
		`{"type":"tool_use","id":"toolu_weather","name":"lookup","input":{"city":"Paris"}}],"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":18,"output_tokens":7}}`
	const responsesAnswer = `{"id":"resp_synth","object":"response","created_at":1,"status":"completed","model":"provider/judge-v2","output":[` +
		`{"id":"msg_synth","type":"message","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Raft and Paxos","annotations":[]}]},` +
		`{"id":"fc_weather","type":"function_call","call_id":"call_weather","name":"lookup","arguments":"{\"city\":\"Paris\"}","status":"completed"}],` +
		`"usage":{"input_tokens":18,"output_tokens":7,"total_tokens":25}}`
	for _, tc := range []struct {
		name        string
		judgeFormat string
		answer      string
	}{
		{name: "Chat judge", judgeFormat: config.APIFormatOpenAI, answer: `{"object":"chat.completion",` + chatAnswer},
		{name: "Chat judge that names no object", judgeFormat: config.APIFormatOpenAI, answer: `{` + chatAnswer},
		{name: "Messages judge", judgeFormat: config.APIFormatAnthropic, answer: messagesAnswer},
		{name: "Responses judge", judgeFormat: config.APIFormatResponses, answer: responsesAnswer},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, _ := messagesFusionStream(t, tc.judgeFormat)
			contentType, answer := readWholeJudgeAnswer(t, router, ctx, tc.answer)
			require.Contains(t, contentType, "text/event-stream")
			require.Nil(t, answer.GetImmediateResponse())
			streamed := string(answer.GetResponseBody().GetResponse().GetBodyMutation().GetBody())

			events := messagesStreamEvents(t, streamed)
			require.NotEmpty(t, events, streamed)
			require.Equal(t, "message_start", events[0].Type)
			require.Equal(t, "router-entrypoint", events[0].Message.Model)
			require.Equal(t, "message_stop", events[len(events)-1].Type)
			var text, arguments string
			var final messagesStreamEvent
			for _, event := range events {
				text += event.Delta.Text
				arguments += event.Delta.PartialJSON
				if event.Type == "message_delta" {
					final = event
				}
			}
			require.Equal(t, "Raft and Paxos", text)
			require.JSONEq(t, `{"city":"Paris"}`, arguments)
			require.Equal(t, "tool_use", final.Delta.StopReason)
			require.EqualValues(t, 18, final.Usage.InputTokens)
			require.EqualValues(t, 7, final.Usage.OutputTokens)

			requireTurnUsage(t, ctx, routerreplay.LifecycleCompleted, 18, 7)
		})
	}
}

// An HTTP 200 whose JSON object is an error is not an answer, so the client
// gets a 502 rather than an empty stream.
func TestLooperStreamingMessagesClientOfAJudgeThatAnswersAnError(t *testing.T) {
	for _, tc := range []struct {
		name        string
		judgeFormat string
		answer      string
	}{
		{name: "Chat judge", judgeFormat: config.APIFormatOpenAI, answer: `{"error":{"message":"judge overloaded","type":"server_error"}}`},
		{name: "Messages judge", judgeFormat: config.APIFormatAnthropic, answer: `{"type":"error","error":{"type":"overloaded_error","message":"judge overloaded"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, _ := messagesFusionStream(t, tc.judgeFormat)
			_, answer := readWholeJudgeAnswer(t, router, ctx, tc.answer)
			require.NotNil(t, answer.GetImmediateResponse())
			require.EqualValues(t, http.StatusBadGateway, answer.GetImmediateResponse().GetStatus().GetCode())
			record, ok := ctx.RouterReplayRecorder.GetRecord(ctx.RouterReplayID)
			require.True(t, ok)
			require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
		})
	}
}

// A Messages client that disconnects halfway leaves a Replay record of what the
// turn had used by then.
func TestLooperStreamingMessagesClientDisconnects(t *testing.T) {
	for _, tc := range []struct {
		name        string
		judgeFormat string
		upstream    string
	}{
		{name: "Chat judge", judgeFormat: config.APIFormatOpenAI, upstream: chatSynthesisStream[0]},
		{name: "Messages judge", judgeFormat: config.APIFormatAnthropic, upstream: messagesSynthesisStream[0]},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx, _ := messagesFusionStream(t, tc.judgeFormat)
			_, err := router.handleResponseHeaders(looperTransportHeaders(http.StatusOK, "text/event-stream"), ctx)
			require.NoError(t, err)
			_, err = router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
				ResponseBody: &ext_proc.HttpBody{Body: []byte(tc.upstream)},
			}, ctx)
			require.NoError(t, err)

			require.NoError(t, router.handleProcessReceiveError(ctx, context.Canceled))
			requireTurnUsage(t, ctx, routerreplay.LifecycleAborted, 0, partialSynthesisTokens(t))
		})
	}
}

// signedThinkingHistory is the second turn of a tool loop whose first answer
// carried an Anthropic backend's signed thinking.
const signedThinkingHistory = `[{"role":"user","content":"What is the weather in Paris?"},` +
	`{"role":"assistant","content":[{"type":"thinking","thinking":"Look it up.","signature":"signed-by-the-provider"},` +
	`{"type":"tool_use","id":"toolu_weather","name":"lookup","input":{"city":"Paris"}}]},` +
	`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_weather","content":"18C and sunny"}]}]`

// Looper's internal Chat calls cannot carry a thinking signature, so a Messages
// turn whose history holds one is refused before any model is called, whichever
// format the judge's backend speaks.
func TestLooperRefusesAMessagesTurnWithSignedThinking(t *testing.T) {
	for _, judgeFormat := range []string{config.APIFormatOpenAI, config.APIFormatAnthropic} {
		t.Run(judgeFormat, func(t *testing.T) {
			_, ctx, response, panelCalls := messagesLooperRequest(t, config.DecisionAlgorithmFusion, judgeFormat, signedThinkingHistory)
			refusal := response.GetImmediateResponse()
			require.NotNil(t, refusal, "the turn was dispatched")
			require.EqualValues(t, http.StatusBadRequest, refusal.GetStatus().GetCode())
			require.Zero(t, panelCalls)
			require.False(t, ctx.LooperStreamingActive)
			record, ok := ctx.RouterReplayRecorder.GetRecord(ctx.RouterReplayID)
			require.True(t, ok)
			require.Equal(t, "looper_request_unsupported", record.TerminalReason)
		})
	}
}
