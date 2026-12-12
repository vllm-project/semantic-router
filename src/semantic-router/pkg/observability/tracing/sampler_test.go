package tracing

import (
	"context"
	"testing"

	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"
)

func remoteParent(sampled bool) context.Context {
	var flags trace.TraceFlags
	if sampled {
		flags = trace.FlagsSampled
	}
	return trace.ContextWithRemoteSpanContext(context.Background(), trace.NewSpanContext(trace.SpanContextConfig{
		TraceID: trace.TraceID{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}, SpanID: trace.SpanID{1},
		TraceFlags: flags, Remote: true,
	}))
}

func decide(s sdktrace.Sampler, ctx context.Context) sdktrace.SamplingDecision {
	return s.ShouldSample(sdktrace.SamplingParameters{
		ParentContext: ctx, TraceID: trace.SpanContextFromContext(ctx).TraceID(), Name: "router",
	}).Decision
}

// A caller's sampled flag decides: a gateway that sampled a trace must find
// the Router's spans in it, and one that dropped it must not get orphan spans.
func TestSamplerHonorsCallerDecision(t *testing.T) {
	for _, typ := range []string{"always_on", "probabilistic"} {
		s := samplerFromConfig(TracingConfig{SamplingType: typ, SamplingRate: 0.0001})
		if got := decide(s, remoteParent(false)); got != sdktrace.Drop {
			t.Errorf("%s: unsampled caller parent gave %v, want Drop", typ, got)
		}
	}
	s := samplerFromConfig(TracingConfig{SamplingType: "probabilistic", SamplingRate: 0.0001})
	if got := decide(s, remoteParent(true)); got != sdktrace.RecordAndSample {
		t.Errorf("sampled caller parent gave %v, want RecordAndSample", got)
	}
}

// The Router's own run parent carries the sampled flag only to join the
// trace; the configured ratio still decides.
func TestSamplerAppliesRatioUnderRunParent(t *testing.T) {
	s := samplerFromConfig(TracingConfig{SamplingType: "probabilistic", SamplingRate: 0.0001})
	ctx := context.WithValue(remoteParent(true), runParentKey{}, struct{}{})
	if got := decide(s, ctx); got != sdktrace.Drop {
		t.Fatalf("run parent with high trace id under ratio 0.0001 gave %v, want Drop", got)
	}
	s = samplerFromConfig(TracingConfig{SamplingType: "always_on"})
	if got := decide(s, ctx); got != sdktrace.RecordAndSample {
		t.Fatalf("always_on under run parent gave %v, want RecordAndSample", got)
	}
}

func TestSamplerWithoutParentUsesConfiguredSampler(t *testing.T) {
	s := samplerFromConfig(TracingConfig{SamplingType: "always_off"})
	if got := decide(s, context.Background()); got != sdktrace.Drop {
		t.Fatalf("always_off root gave %v, want Drop", got)
	}
}
