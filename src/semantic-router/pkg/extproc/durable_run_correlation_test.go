package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func installInMemoryTracer(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	exporter := tracetest.NewInMemoryExporter()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	previousProvider := otel.GetTracerProvider()
	previousPropagator := otel.GetTextMapPropagator()
	otel.SetTracerProvider(provider)
	otel.SetTextMapPropagator(tracing.DefaultPropagator())
	t.Cleanup(func() {
		_ = provider.Shutdown(context.Background())
		otel.SetTracerProvider(previousProvider)
		otel.SetTextMapPropagator(previousPropagator)
	})
	return exporter
}

func spanAttrMap(span tracetest.SpanStub) map[string]attribute.Value {
	attrs := make(map[string]attribute.Value, len(span.Attributes))
	for _, attr := range span.Attributes {
		attrs[string(attr.Key)] = attr.Value
	}
	return attrs
}

func TestDirectCallCorrelatesReplayRunAndContentFreeTrace(t *testing.T) {
	exporter := installInMemoryTracer(t)
	router, logicalModel := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(64, 0))
	router.ReplayRecorder = recorder

	const (
		traceID      = "4bf92f3577b34da6a3ce929d0e0e4736"
		callerSpanID = "00f067aa0ba902b7"
		secretPrompt = "sensitive-durable-agent-prompt-do-not-export"
	)
	inbound := tracing.ExtractTraceContext(t.Context(), map[string]string{
		"traceparent": "00-" + traceID + "-" + callerSpanID + "-01",
	})
	ctx := &RequestContext{
		Headers: map[string]string{
			"x-session-id": "session-direct-1",
		},
		SourceFormat:             llmprotocol.OpenAIChatV1,
		RequestID:                "req-direct-1",
		SessionID:                "session-direct-1",
		SessionProvenance:        SessionProvenanceHeader,
		StartTime:                time.Now(),
		ProcessingStartTime:      time.Now(),
		RouterReplayPluginConfig: &config.RouterReplayPluginConfig{Enabled: true},
	}
	ctx.TraceContext, ctx.RequestSpan = tracing.StartSpan(
		inbound, tracing.SpanRequest, trace.WithSpanKind(trace.SpanKindServer),
	)

	clientBody := `{"model":"virtual","messages":[{"role":"user","content":"` + secretPrompt + `"}],"stream":false}`
	request, immediate := router.prepareProtocolRequest([]byte(clientBody), ctx)
	require.Nil(t, immediate)
	_, err := router.handleSpecifiedModelRouting(request, logicalModel, "default", ctx)
	require.NoError(t, err)
	router.startRouterReplay(ctx, "virtual", logicalModel, "default")
	require.NotEmpty(t, ctx.RouterReplayID)

	stream := NewMockStream(nil)
	require.NoError(t, router.processResponseHeaders(stream, &ext_proc.ProcessingRequest{}, looperTransportHeaders(200, "application/json"), ctx))
	require.NoError(t, router.processResponseBody(stream, &ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: extProcResponseFixture(llmprotocol.OpenAIChatV1), EndOfStream: true},
	}, ctx))
	finishRequestTrace(ctx, nil)

	rec, ok := recorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, traceID, rec.TraceID)
	require.NotEmpty(t, rec.SpanID)
	require.Empty(t, rec.Prompt, "default content-free replay policy must omit prompt text")
	require.Empty(t, rec.RequestBody)
	require.Empty(t, rec.ResponseBody)

	runCall := buildReplayRunCall(rec)
	require.Equal(t, rec.ID, runCall.RecordID)
	require.Equal(t, traceID, runCall.TraceID)
	require.Equal(t, rec.SpanID, runCall.SpanID)
	require.Empty(t, runCall.Attempts)

	var requestSpan, upstreamSpan *tracetest.SpanStub
	for i := range exporter.GetSpans() {
		span := &exporter.GetSpans()[i]
		for _, attr := range span.Attributes {
			require.NotContains(t, attr.Value.Emit(), secretPrompt, "trace attributes must stay content-free")
		}
		switch span.Name {
		case tracing.SpanRequest:
			requestSpan = span
		case tracing.SpanUpstreamRequest:
			upstreamSpan = span
		}
	}
	require.NotNil(t, requestSpan)
	require.NotNil(t, upstreamSpan)
	require.Equal(t, traceID, requestSpan.SpanContext.TraceID().String())
	require.Equal(t, callerSpanID, requestSpan.Parent.SpanID().String())
	require.Equal(t, rec.SpanID, requestSpan.SpanContext.SpanID().String())
	require.Equal(t, rec.SpanID, upstreamSpan.Parent.SpanID().String())
}

func TestResponsePhaseFallbackCorrelatesAttemptSpansAndReplayRun(t *testing.T) {
	exporter := installInMemoryTracer(t)
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(64, 0))
	router.ReplayRecorder = recorder

	var outboundTraceparent string
	router.fallbackCaller = func(_ context.Context, model string, _ []byte, reqHeaders map[string]string) ([]byte, int, error) {
		outboundTraceparent = reqHeaders["traceparent"]
		body := `{"id":"chatcmpl-fb","object":"chat.completion","model":"` + model + `","choices":[{"index":0,"message":{"role":"assistant","content":"recovered"},"finish_reason":"stop"}],"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}`
		return []byte(body), http.StatusOK, nil
	}

	const (
		traceID      = "11112222333344445555666677778888"
		callerSpanID = "9999aaaabbbbcccc"
	)
	inbound := tracing.ExtractTraceContext(t.Context(), map[string]string{
		"traceparent": "00-" + traceID + "-" + callerSpanID + "-01",
	})
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	ctx.SessionID = "session-fallback-1"
	ctx.SessionProvenance = SessionProvenanceHeader
	ctx.Headers = map[string]string{
		"x-session-id": "session-fallback-1",
		"baggage":      "token=client-secret",
	}
	ctx.RouterReplayPluginConfig = &config.RouterReplayPluginConfig{Enabled: true}
	ctx.TraceContext = tracing.ExtractTraceContext(inbound, map[string]string{"baggage": "token=client-secret"})
	ctx.TraceContext, ctx.RequestSpan = tracing.StartSpan(
		ctx.TraceContext, tracing.SpanRequest, trace.WithSpanKind(trace.SpanKindServer),
	)

	dispatch, err := router.resolveProviderDispatch("model-primary", "chat_fallback_decision", false)
	require.NoError(t, err)
	_ = router.startUpstreamSpanAndInjectHeaders(dispatch, ctx)
	primarySpanID := spanIDString(ctx.UpstreamSpan)
	require.NotEmpty(t, primarySpanID)

	router.startRouterReplay(ctx, "auto", "model-primary", "chat_fallback_decision")
	ctx.RouterReplayRecorder = recorder
	require.NotEmpty(t, ctx.RouterReplayID)

	ctx.UpstreamStatusCode = http.StatusServiceUnavailable
	resp := router.maybeExecuteFallback([]byte(`{"error":{"message":"overloaded"}}`), true, ctx)
	require.NotNil(t, resp)
	finishImmediateResponseTrace(ctx, resp)

	rec, ok := recorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, traceID, rec.TraceID)
	require.Equal(t, "model-fallback-1", rec.SelectedModel)

	runCall := buildReplayRunCall(rec)
	require.Equal(t, traceID, runCall.TraceID)
	require.NotEmpty(t, runCall.SpanID)
	require.Contains(t, runCall.Markers, routerreplay.RunMarkerFallback)
	require.Len(t, runCall.Attempts, 2)
	require.Equal(t, "model-primary", runCall.Attempts[0].Model)
	require.Equal(t, http.StatusServiceUnavailable, runCall.Attempts[0].StatusCode)
	require.True(t, runCall.Attempts[0].Discarded)
	require.Equal(t, primarySpanID, runCall.Attempts[0].SpanID)
	require.Equal(t, "model-fallback-1", runCall.Attempts[1].Model)
	require.Equal(t, http.StatusOK, runCall.Attempts[1].StatusCode)
	require.False(t, runCall.Attempts[1].Discarded)
	require.NotEmpty(t, runCall.Attempts[1].SpanID)
	require.NotEqual(t, runCall.Attempts[0].SpanID, runCall.Attempts[1].SpanID)
	require.Equal(t, "00-"+traceID+"-"+runCall.Attempts[1].SpanID+"-01", strings.ToLower(outboundTraceparent))

	upstreamByID := map[string]tracetest.SpanStub{}
	for _, span := range exporter.GetSpans() {
		if span.Name == tracing.SpanUpstreamRequest {
			upstreamByID[span.SpanContext.SpanID().String()] = span
		}
	}
	require.Len(t, upstreamByID, 2)

	span1 := upstreamByID[runCall.Attempts[0].SpanID]
	require.Equal(t, codes.Error, span1.Status.Code)
	attrs1 := spanAttrMap(span1)
	require.Equal(t, int64(http.StatusServiceUnavailable), attrs1[tracing.AttrHTTPStatusCode].AsInt64())
	require.Equal(t, "model-primary", attrs1["gen_ai.request.model"].AsString())

	span2 := upstreamByID[runCall.Attempts[1].SpanID]
	require.NotEqual(t, codes.Error, span2.Status.Code)
	attrs2 := spanAttrMap(span2)
	require.Equal(t, int64(http.StatusOK), attrs2[tracing.AttrHTTPStatusCode].AsInt64())
	require.Equal(t, "model-fallback-1", attrs2["gen_ai.request.model"].AsString())
	require.Equal(t, "model-fallback-1", attrs2["gen_ai.response.model"].AsString())
	require.Equal(t, int64(11), attrs2["gen_ai.usage.input_tokens"].AsInt64())
	require.Equal(t, int64(7), attrs2["gen_ai.usage.output_tokens"].AsInt64())
}

func TestNativeFallbackCorrelatesAttemptSpansAndReplayExecutionRecord(t *testing.T) {
	exporter := installInMemoryTracer(t)
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(64, 0))
	session.router.ReplayRecorder = recorder
	ctx := session.ctx
	ctx.RouterReplayPluginConfig = &config.RouterReplayPluginConfig{Enabled: true}

	const traceID = "aaaabbbbccccddddeeeeffff00001111"
	inbound := tracing.ExtractTraceContext(t.Context(), map[string]string{
		"traceparent": "00-" + traceID + "-2222333344445555-01",
	})
	ctx.TraceContext, ctx.RequestSpan = tracing.StartSpan(
		inbound, tracing.SpanRequest, trace.WithSpanKind(trace.SpanKindServer),
	)
	primaryDispatch, err := session.router.resolveProviderDispatch("model-primary", "chat_fallback_decision", false)
	require.NoError(t, err)
	_ = session.router.startUpstreamSpanAndInjectHeaders(primaryDispatch, ctx)
	primarySpanID := spanIDString(ctx.UpstreamSpan)

	session.router.startRouterReplay(ctx, "auto", "model-primary", "chat_fallback_decision")
	ctx.RouterReplayRecorder = session.router.ReplayRecorder

	step, err := session.Fallback().Next(ctx.TraceContext, failedWith(http.StatusServiceUnavailable, "overloaded"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)

	session.fallback.beginResponse(http.StatusOK)
	ctx.UpstreamStatusCode = http.StatusOK
	observeUpstreamResponse(ctx, "model-fallback-1", responseUsageMetrics{promptTokens: 5, completionTokens: 3})
	session.router.finishNativeFallbackResponse(ctx, "")
	finishRequestTrace(ctx, nil)

	rec, ok := session.router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, traceID, rec.TraceID)

	var exec fallback.ExecutionRecord
	for _, outcome := range rec.Outcomes {
		if outcome.Source == fallbackOutcomeSource {
			require.NoError(t, json.Unmarshal([]byte(outcome.Metadata["execution_record"]), &exec))
		}
	}
	require.Equal(t, traceID, exec.TraceID)
	require.Len(t, exec.Attempts, 2)
	require.Equal(t, primarySpanID, exec.Attempts[0].SpanID)
	require.NotEmpty(t, exec.Attempts[1].SpanID)
	require.Equal(t, "00-"+traceID+"-"+exec.Attempts[1].SpanID+"-01", strings.ToLower(step.Call.Request.Header.Get("traceparent")))

	upstreamByID := map[string]tracetest.SpanStub{}
	for _, span := range exporter.GetSpans() {
		if span.Name == tracing.SpanUpstreamRequest {
			upstreamByID[span.SpanContext.SpanID().String()] = span
		}
	}
	require.Len(t, upstreamByID, 2)
	require.Equal(t, codes.Error, upstreamByID[exec.Attempts[0].SpanID].Status.Code)
	require.Equal(t, int64(http.StatusServiceUnavailable), spanAttrMap(upstreamByID[exec.Attempts[0].SpanID])[tracing.AttrHTTPStatusCode].AsInt64())
	require.Equal(t, int64(http.StatusOK), spanAttrMap(upstreamByID[exec.Attempts[1].SpanID])[tracing.AttrHTTPStatusCode].AsInt64())
}
