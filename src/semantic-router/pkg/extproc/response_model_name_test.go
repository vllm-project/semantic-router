package extproc

import (
	"bytes"
	"io"
	"testing"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A reply the backend produced names the model the backend reports, whatever
// the client and backend formats and whether it streams. Three names differ
// here: the logical model (target-*), the one dispatch asks the backend for
// (provider-model) and the one the backend answers with (source-model).
func TestBackendReplyNamesTheModelTheBackendReports(t *testing.T) {
	forEachExtProcMatrixPair(t, func(t *testing.T, client, backend llmprotocol.WireFormat) {
		dispatched := func(stream bool) (*OpenAIRouter, *RequestContext) {
			router, model := routingTestRouterForFormat(backend)
			request := testNeutralRequest(model, "hello")
			request.Stream = stream
			ctx := routingTestContext(client, request)
			ctx.ExpectStreamingResponse = stream
			if _, err := router.prepareProviderDispatch(request, model, "", false, ctx); err != nil {
				t.Fatal(err)
			}
			if ctx.SemanticRequest.Model != "provider-model" || ctx.RequestModel != model {
				t.Fatalf("dispatch left request model %q and logical model %q", ctx.SemanticRequest.Model, ctx.RequestModel)
			}
			return router, ctx
		}
		router, ctx := dispatched(true)
		streamed := extProcStreamFixture(backend)
		if mutation := router.handleSemanticStreamingResponseBody(streamed, true, ctx).
			GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
			streamed = mutation.GetBody()
		}
		assertNamesOnlyBackendModel(t, "streamed", streamed)
		if ctx.SemanticResponse == nil || ctx.SemanticResponse.Model != "source-model" {
			t.Errorf("reconstructed stream names %+v, want source-model", ctx.SemanticResponse)
		}
		router, ctx = dispatched(false)
		buffered := extProcResponseFixture(backend)
		if mutation := router.handleNonStreamingResponseBody(buffered, ctx, 0, false).
			GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
			buffered = mutation.GetBody()
		}
		assertNamesOnlyBackendModel(t, "buffered", buffered)
	})
}

func TestLooperStreamNamesTheLogicalSelectedModel(t *testing.T) {
	forEachExtProcMatrixPair(t, func(t *testing.T, client, backend llmprotocol.WireFormat) {
		router, model := routingTestRouterForFormat(backend)
		request := testNeutralRequest(model, "hello")
		request.Stream = true
		ctx := routingTestContext(client, request)
		ctx.ExpectStreamingResponse = true
		if _, err := router.prepareProviderDispatch(request, model, "", false, ctx); err != nil {
			t.Fatal(err)
		}
		ctx.LooperStreamingActive = true
		ctx.LooperTargetModel = model
		ctx.RequestModel = model

		streamed := extProcStreamFixture(backend)
		if mutation := router.handleSemanticStreamingResponseBody(streamed, true, ctx).
			GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
			streamed = mutation.GetBody()
		}
		if !bytes.Contains(streamed, []byte(model)) || bytes.Contains(streamed, []byte("source-model")) || bytes.Contains(streamed, []byte("provider-model")) {
			t.Errorf("Looper stream does not name only logical model %q:\n%s", model, streamed)
		}
		if ctx.SemanticResponse == nil || ctx.SemanticResponse.Model != model {
			t.Errorf("reconstructed Looper stream names %+v, want %q", ctx.SemanticResponse, model)
		}
	})
}

func TestLooperBufferedProviderJSONNamesLogicalModel(t *testing.T) {
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1} {
		t.Run(string(format), func(t *testing.T) {
			router, model := routingTestRouterForFormat(format)
			request := testNeutralRequest(model, "hello")
			request.Stream = true
			ctx := routingTestContext(format, request)
			ctx.SessionID = "looper-json-fallback-" + string(format)
			ctx.ExpectStreamingResponse = true
			if _, err := router.prepareProviderDispatch(request, model, "", false, ctx); err != nil {
				t.Fatal(err)
			}
			ctx.LooperStreamingActive = true
			ctx.LooperTargetModel = model
			ctx.RequestModel = model
			ctx.LooperIntermediateUsage = looper.TokenUsage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30}
			openReplay(t, router, ctx, model, "looper-json-fallback")
			if _, err := router.handleResponseHeaders(looperTransportHeaders(200, "application/json"), ctx); err != nil {
				t.Fatal(err)
			}
			modelTokensBefore := testutil.ToFloat64(metrics.ModelTokens.WithLabelValues(model))
			completionLatencyBefore := getHistogramSampleCount("llm_model_completion_latency_seconds", model)
			tokenDurationBefore := getHistogramSampleCount("llm_model_response_duration_per_output_token_seconds", model)
			cachedTPOTBefore, hadCachedTPOT := latency.GetTPOT(model)
			providerBody := extProcResponseFixture(format)
			if format == llmprotocol.OpenAIResponsesV1 {
				providerBody = bytes.ReplaceAll([]byte(bufferedResponsesBody()), []byte("public-model"), []byte("source-model"))
			}
			response, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
				ResponseBody: &ext_proc.HttpBody{Body: providerBody, EndOfStream: true},
			}, ctx)
			if err != nil {
				t.Fatal(err)
			}
			body := response.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
			if !bytes.Contains(body, []byte(`"model":"`+model+`"`)) || bytes.Contains(body, []byte("source-model")) {
				t.Fatalf("buffered Looper answer model = %s, want %q", body, model)
			}
			if ctx.SemanticResponse == nil || ctx.SemanticResponse.Model != model || ctx.LooperBufferedProviderModel != "source-model" {
				t.Fatalf("buffered Looper identities = response %+v, provider %q", ctx.SemanticResponse, ctx.LooperBufferedProviderModel)
			}
			record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			if !ok || !bytes.Contains([]byte(record.ResponseBody), []byte(`"model":"`+model+`"`)) || bytes.Contains([]byte(record.ResponseBody), []byte("source-model")) {
				t.Fatalf("buffered Looper replay = %+v, found %t", record, ok)
			}
			wantPrompt, wantCompletion := 22, 11
			if format == llmprotocol.OpenAIResponsesV1 {
				wantPrompt, wantCompletion = 21, 12
			}
			if record.PromptTokens == nil || *record.PromptTokens != wantPrompt ||
				record.CompletionTokens == nil || *record.CompletionTokens != wantCompletion ||
				record.TotalTokens == nil || *record.TotalTokens != wantPrompt+wantCompletion {
				t.Fatalf("buffered Looper replay usage = %v/%v, want %d/%d", record.PromptTokens, record.CompletionTokens, wantPrompt, wantCompletion)
			}
			initialReplayBody := record.ResponseBody
			sessionKey := routingSessionStateKey(ctx)
			session, ok := sessiontelemetry.GetRouterSessionSnapshot(sessionKey, time.Now())
			if !ok || session.CumulativePromptTokens != int64(wantPrompt) ||
				session.CumulativeCompletionTokens != int64(wantCompletion) {
				t.Fatalf("buffered Looper session usage = %+v, found %t", session, ok)
			}
			if err := router.handleProcessReceiveError(ctx, io.EOF); err != nil {
				t.Fatal(err)
			}
			if !ctx.LooperUsageSettled || ctx.StreamingAborted {
				t.Fatalf("buffered Looper EOF settlement = settled %t, aborted %t", ctx.LooperUsageSettled, ctx.StreamingAborted)
			}
			record, ok = router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			if !ok || record.PromptTokens == nil || *record.PromptTokens != wantPrompt ||
				record.CompletionTokens == nil || *record.CompletionTokens != wantCompletion ||
				record.TotalTokens == nil || *record.TotalTokens != wantPrompt+wantCompletion ||
				record.ResponseBody != initialReplayBody {
				t.Fatalf("buffered Looper replay usage after EOF = %v/%v, found %t", record.PromptTokens, record.CompletionTokens, ok)
			}
			session, ok = sessiontelemetry.GetRouterSessionSnapshot(sessionKey, time.Now())
			if !ok || session.CumulativePromptTokens != int64(wantPrompt) ||
				session.CumulativeCompletionTokens != int64(wantCompletion) {
				t.Fatalf("buffered Looper session usage after EOF = %+v, found %t", session, ok)
			}
			if got := testutil.ToFloat64(metrics.ModelTokens.WithLabelValues(model)); got != modelTokensBefore {
				t.Errorf("buffered Looper added aggregate tokens to judge metric: %v -> %v", modelTokensBefore, got)
			}
			if got := getHistogramSampleCount("llm_model_completion_latency_seconds", model); got != completionLatencyBefore {
				t.Errorf("buffered Looper added a judge completion latency sample: %d -> %d", completionLatencyBefore, got)
			}
			if got := getHistogramSampleCount("llm_model_response_duration_per_output_token_seconds", model); got != tokenDurationBefore {
				t.Errorf("buffered Looper added a judge TPOT sample: %d -> %d", tokenDurationBefore, got)
			}
			if got, ok := latency.GetTPOT(model); got != cachedTPOTBefore || ok != hadCachedTPOT {
				t.Errorf("buffered Looper changed judge TPOT cache: (%v, %t) -> (%v, %t)", cachedTPOTBefore, hadCachedTPOT, got, ok)
			}
		})
	}
}

func TestLooperBufferedProviderJSONWithoutUsageSettlesPanelAtEOF(t *testing.T) {
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	request := testNeutralRequest(model, "hello")
	request.Stream = true
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
	ctx.SessionID = "looper-json-fallback-no-usage"
	ctx.ExpectStreamingResponse = true
	if _, err := router.prepareProviderDispatch(request, model, "", false, ctx); err != nil {
		t.Fatal(err)
	}
	ctx.LooperStreamingActive = true
	ctx.LooperTargetModel = model
	ctx.RequestModel = model
	ctx.LooperIntermediateUsage = looper.TokenUsage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30}
	openReplay(t, router, ctx, model, "looper-json-fallback-no-usage")
	if _, err := router.handleResponseHeaders(looperTransportHeaders(200, "application/json"), ctx); err != nil {
		t.Fatal(err)
	}
	providerBody := []byte(`{"id":"response_1","model":"source-model","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}`)
	if _, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: providerBody, EndOfStream: true},
	}, ctx); err != nil {
		t.Fatal(err)
	}
	if ctx.LooperUsageSettled {
		t.Fatal("unreported final usage must remain eligible for panel settlement")
	}
	if err := router.handleProcessReceiveError(ctx, io.EOF); err != nil {
		t.Fatal(err)
	}
	if !ctx.LooperUsageSettled || !ctx.StreamingAborted {
		t.Fatalf("missing-usage EOF settlement = settled %t, aborted %t", ctx.LooperUsageSettled, ctx.StreamingAborted)
	}
	record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	if !ok || record.PromptTokens == nil || *record.PromptTokens != 20 ||
		record.CompletionTokens == nil || *record.CompletionTokens != 10 {
		t.Fatalf("panel replay usage after EOF = %v/%v, found %t", record.PromptTokens, record.CompletionTokens, ok)
	}
	session, ok := sessiontelemetry.GetRouterSessionSnapshot(routingSessionStateKey(ctx), time.Now())
	if !ok || session.CumulativePromptTokens != 20 || session.CumulativeCompletionTokens != 10 {
		t.Fatalf("panel session usage after EOF = %+v, found %t", session, ok)
	}
}

func TestLooperSameFormatChatPreservesProviderFrames(t *testing.T) {
	router, ctx, model := looperSameFormatChatTestContext(t)
	streamed := bytes.ReplaceAll(
		extProcStreamFixture(llmprotocol.OpenAIChatV1),
		[]byte(`"model":"source-model"`),
		[]byte(`"created":1700000001,"model":"source-model"`),
	)
	if mutation := router.handleSemanticStreamingResponseBody(streamed, true, ctx).
		GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
		streamed = mutation.GetBody()
	}
	if !bytes.Contains(streamed, []byte(`"created":1700000001`)) {
		t.Fatalf("same-format Looper Chat stream dropped provider creation time:\n%s", streamed)
	}
	if !bytes.Contains(streamed, []byte(model)) || bytes.Contains(streamed, []byte("source-model")) {
		t.Fatalf("same-format Looper Chat stream does not name only logical model %q:\n%s", model, streamed)
	}
}

func TestLooperSameFormatChatPreservesToolArgumentDeltas(t *testing.T) {
	router, ctx, model := looperSameFormatChatTestContext(t)
	first := []byte("data: {\"id\":\"response_1\",\"object\":\"chat.completion.chunk\",\"created\":1700000001,\"model\":\"source-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\":\"}}]},\"finish_reason\":null}]}\n\n")
	firstResponse := router.handleSemanticStreamingResponseBody(first, false, ctx)
	firstBody := firstResponse.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
	for _, want := range [][]byte{[]byte(model), []byte(`"created":1700000001`), []byte("lookup"), []byte("city")} {
		if !bytes.Contains(firstBody, want) {
			t.Fatalf("first same-format Looper Chat tool delta missing %q:\n%s", want, firstBody)
		}
	}
	if bytes.Contains(firstBody, []byte("source-model")) {
		t.Fatalf("first same-format Looper Chat tool delta exposed provider model:\n%s", firstBody)
	}

	last := []byte("data: {\"id\":\"response_1\",\"object\":\"chat.completion.chunk\",\"created\":1700000001,\"model\":\"source-model\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Paris\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n")
	lastResponse := router.handleSemanticStreamingResponseBody(last, true, ctx)
	body := lastResponse.GetResponseBody().GetResponse().GetBodyMutation().GetBody()
	for _, want := range [][]byte{[]byte(model), []byte("Paris"), []byte(`"finish_reason":"tool_calls"`)} {
		if !bytes.Contains(body, want) {
			t.Fatalf("completed same-format Looper Chat tool stream missing %q:\n%s", want, body)
		}
	}
	if bytes.Contains(body, []byte("source-model")) {
		t.Fatalf("completed same-format Looper Chat stream exposed provider model:\n%s", body)
	}
}

func looperSameFormatChatTestContext(t *testing.T) (*OpenAIRouter, *RequestContext, string) {
	t.Helper()
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	request := testNeutralRequest(model, "hello")
	request.Stream = true
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
	ctx.ExpectStreamingResponse = true
	if _, err := router.prepareProviderDispatch(request, model, "", false, ctx); err != nil {
		t.Fatal(err)
	}
	ctx.LooperStreamingActive = true
	ctx.LooperTargetModel = model
	ctx.RequestModel = model
	return router, ctx, model
}

func assertNamesOnlyBackendModel(t *testing.T, path string, body []byte) {
	t.Helper()
	if !bytes.Contains(body, []byte("source-model")) || bytes.Contains(body, []byte("provider-model")) || bytes.Contains(body, []byte("target-")) {
		t.Errorf("%s reply does not name only the backend's model:\n%s", path, body)
	}
}
