package extproc

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

// The upstream span of a two-call structured output turn reports the first
// call's own usage; neither the second call's tokens nor those of the Looper's
// intermediate calls are folded into it.
func TestStructuredOutputPassKeepsSecondCallUsageOffTheFirstUpstreamSpan(t *testing.T) {
	for _, backendFormat := range extProcMatrixFormats {
		for _, c := range []struct{ stream, looper bool }{{false, false}, {true, false}, {false, true}, {true, true}} {
			stream := c.stream
			t.Run(fmt.Sprintf("%s_backend_stream_%v_looper_%v", backendFormat, stream, c.looper), func(t *testing.T) {
				exporter := tracetest.NewInMemoryExporter()
				provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
				previous := otel.GetTracerProvider()
				otel.SetTracerProvider(provider)
				t.Cleanup(func() {
					_ = provider.Shutdown(context.Background())
					otel.SetTracerProvider(previous)
				})

				client := llmprotocol.OpenAIChatV1
				backend, server := newUmbrellaBackend(t, backendFormat)
				router, model := umbrellaRouter(t, backendFormat, server)
				ctx := &RequestContext{
					Headers: map[string]string{}, RequestID: "span-usage", SourceFormat: client,
					TraceContext: t.Context(), StartTime: time.Now(),
				}
				body := umbrellaBody(t, umbrellaRequest(client, model, true, stream))
				response, err := router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
					RequestBody: &ext_proc.HttpBody{Body: body},
				}, ctx)
				require.NoError(t, err)
				_, ctx.UpstreamSpan = tracing.StartSpan(ctx.TraceContext, tracing.SpanUpstreamRequest)
				if c.looper {
					// Completed panel calls of a streaming Looper turn.
					ctx.LooperStreamingActive = true
					ctx.LooperIntermediateUsage = looper.TokenUsage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30}
				}

				dispatched := backend.decode(response.GetRequestBody().GetResponse().GetBodyMutation().GetBody())
				reply, contentType := backend.reply(dispatched)
				answerHeaders(t, router, ctx, contentType)
				answerBody(t, router, ctx, [][]byte{reply})
				require.Len(t, backend.ownCalls(), 1, "the second call was made")
				ctx.UpstreamSpan.End()

				for _, span := range exporter.GetSpans() {
					if span.Name != tracing.SpanUpstreamRequest {
						continue
					}
					attrs := map[string]int64{}
					for _, attr := range span.Attributes {
						attrs[string(attr.Key)] = attr.Value.AsInt64()
					}
					require.EqualValues(t, 20, attrs["gen_ai.usage.input_tokens"])
					require.EqualValues(t, 5, attrs["gen_ai.usage.output_tokens"])
					return
				}
				t.Fatal("upstream span was not exported")
			})
		}
	}
}

// A buffered answer that a structured output pass replaced calibrates the
// token estimator with the first call's prompt tokens, the call that sent the
// request text the estimator counted, not with the second call's.
func TestStructuredOutputPassCalibratesWithTheFirstCallPromptTokens(t *testing.T) {
	count := func(value int64) llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: llmprotocol.Int64(value), Provenance: llmprotocol.UsageAuthoritative}
	}
	usage := func(input, output int64) llmprotocol.Usage {
		return llmprotocol.Usage{State: llmprotocol.UsageAvailable, InputTotal: count(input), OutputTotal: count(output)}
	}
	classifier, err := classification.BuildClassifier(&config.RouterConfig{
		IntelligentRouting: config.IntelligentRouting{Signals: config.Signals{
			ContextRules: []config.ContextRule{{Name: "long", MinTokens: config.TokenCount("200K")}},
		}},
	})
	require.NoError(t, err)
	router := &OpenAIRouter{Classifier: classifier}
	// Long enough for the estimator to learn from (short requests are skipped).
	const textBytes = 8000
	ctx := &RequestContext{
		responseGroundingRequest: testNeutralRequest("model", strings.Repeat("a", textBytes)),
		structuredOutputPass:     &structuredOutputPass{answered: true, firstUsage: usage(2000, 5)},
		SemanticResponse:         &llmprotocol.Response{Usage: usage(2100, 7)},
	}
	ctx.Routing.SelectRecipe(&config.RoutingRecipe{Name: config.DefaultRecipeName})

	router.settleNonStreamingUsage(ctx, ctx.SemanticResponse, 0)

	mean, _, samples, _ := classifier.TokenCalibrationRatio("")
	require.EqualValues(t, 1, samples)
	require.InDelta(t, float64(textBytes)/2000, mean, 1e-9, "calibrated with the second call's prompt tokens")
}
