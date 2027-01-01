package upstream

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/baggage"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

func TestAttemptParentsUnderRequestHeaderTraceparentWithoutLeakingBaggage(t *testing.T) {
	exporter := tracetest.NewInMemoryExporter()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	previous := otel.GetTracerProvider()
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		_ = provider.Shutdown(context.Background())
		otel.SetTracerProvider(previous)
	})

	var gotTraceparent, gotBaggage string
	srv := backend(t, func(w http.ResponseWriter, r *http.Request) {
		gotTraceparent = r.Header.Get("Traceparent")
		gotBaggage = r.Header.Get("Baggage")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"ok":true}`))
	})
	set := newSet(t, Options{}, clusterOf("chat", endpointOf(t, "ep1", srv)))

	const (
		traceID      = "4bf92f3577b34da6a3ce929d0e0e4736"
		parentSpanID = "00f067aa0ba902b7"
	)
	req := post("chat")
	req.Header.Set("Traceparent", "00-"+traceID+"-"+parentSpanID+"-01")

	member, err := baggage.NewMember("secret", "must-not-forward")
	if err != nil {
		t.Fatal(err)
	}
	bag, err := baggage.New(member)
	if err != nil {
		t.Fatal(err)
	}
	callCtx := baggage.ContextWithBaggage(context.Background(), bag)

	// Standalone gateway calls pass an HTTP request context with no OTel span
	// attached; the upstream span context arrives on req.Header.
	resp, err := set.Do(callCtx, req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	_, _ = readAll(t, resp)

	if gotBaggage != "" {
		t.Fatalf("forwarded baggage = %q, want empty", gotBaggage)
	}
	spans := exporter.GetSpans()
	if len(spans) != 1 {
		t.Fatalf("exported %d spans, want 1", len(spans))
	}
	attemptSpan := spans[0]
	if attemptSpan.Name != tracing.SpanUpstreamAttempt {
		t.Fatalf("span name = %q, want %q", attemptSpan.Name, tracing.SpanUpstreamAttempt)
	}
	if got := attemptSpan.SpanContext.TraceID().String(); got != traceID {
		t.Fatalf("attempt trace_id = %q, want %q", got, traceID)
	}
	if got := attemptSpan.Parent.SpanID().String(); got != parentSpanID {
		t.Fatalf("attempt parent_span_id = %q, want %q", got, parentSpanID)
	}
	wantOutbound := "00-" + traceID + "-" + attemptSpan.SpanContext.SpanID().String() + "-01"
	if !strings.EqualFold(gotTraceparent, wantOutbound) {
		t.Fatalf("outbound traceparent = %q, want %q", gotTraceparent, wantOutbound)
	}
}
