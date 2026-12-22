package extproc

import (
	"context"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// A response-cache hit makes no provider call, so it must not add a sample to
// the provider model-completion histogram that the latency panels and the P95
// alert read. The lookup time is already recorded by the response cache's own
// llm_response_cache_operation_duration_seconds histogram.
func TestResponseCacheHitLeavesCompletionHistogramUnchanged(t *testing.T) {
	model := t.Name()
	t.Cleanup(func() { metrics.ModelCompletionLatency.DeleteLabelValues(model) })
	metrics.RecordModelCompletionLatency(model, 45)

	router := &OpenAIRouter{}
	router.reportCacheHitTelemetry(&RequestContext{
		SourceFormat: llmprotocol.AnthropicMessagesV1,
		TargetFormat: llmprotocol.AnthropicMessagesV1,
		RequestModel: model,
		TraceContext: context.Background(),
		VSRCacheHit:  true,
	}, []byte(cacheHitChargeReply))

	var metric dto.Metric
	if err := metrics.ModelCompletionLatency.WithLabelValues(model).(prometheus.Metric).Write(&metric); err != nil {
		t.Fatal(err)
	}
	histogram := metric.GetHistogram()
	if histogram.GetSampleCount() != 1 || histogram.GetSampleSum() != 45 {
		t.Fatalf("model completion histogram: count=%d sum=%gs, want count=1 sum=45s",
			histogram.GetSampleCount(), histogram.GetSampleSum())
	}
}
