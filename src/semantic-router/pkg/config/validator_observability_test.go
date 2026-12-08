package config

import (
	"os"
	"strings"
	"testing"
)

func observabilityTestConfig(mutate func(*ObservabilityConfig)) *RouterConfig {
	cfg := &RouterConfig{}
	cfg.Observability.Tracing = TracingConfig{
		Enabled:  true,
		Exporter: TracingExporterConfig{Type: "otlp", Endpoint: "jaeger:4317"},
		Sampling: TracingSamplingConfig{Type: "probabilistic", Rate: 0.1},
	}
	cfg.Observability.Metrics.WindowedMetrics = WindowedMetricsConfig{
		Enabled: true, TimeWindows: []string{"1m", "1h"}, UpdateInterval: "30s",
	}
	mutate(&cfg.Observability)
	return cfg
}

func TestValidateObservabilityContracts(t *testing.T) {
	tests := []struct {
		name    string
		mutate  func(*ObservabilityConfig)
		wantErr string
	}{
		{"valid", func(*ObservabilityConfig) {}, ""},
		{"unknown sampler", func(o *ObservabilityConfig) { o.Tracing.Sampling.Type = "parentbased_traceidratio" }, "sampling.type"},
		{"rate above one", func(o *ObservabilityConfig) { o.Tracing.Sampling.Rate = 5 }, "sampling.rate"},
		{"negative rate", func(o *ObservabilityConfig) { o.Tracing.Sampling.Rate = -0.1 }, "sampling.rate"},
		{"unknown exporter", func(o *ObservabilityConfig) { o.Tracing.Exporter.Type = "otlphttp" }, "exporter.type"},
		{"endpoint with scheme", func(o *ObservabilityConfig) { o.Tracing.Exporter.Endpoint = "http://jaeger:4317" }, "exporter.endpoint"},
		{"tracing disabled skips checks", func(o *ObservabilityConfig) {
			o.Tracing.Enabled = false
			o.Tracing.Exporter.Type = "bogus"
		}, ""},
		{"zero update interval", func(o *ObservabilityConfig) { o.Metrics.WindowedMetrics.UpdateInterval = "0s" }, "update_interval"},
		{"negative update interval", func(o *ObservabilityConfig) { o.Metrics.WindowedMetrics.UpdateInterval = "-1m" }, "update_interval"},
		{"day window", func(o *ObservabilityConfig) { o.Metrics.WindowedMetrics.TimeWindows = []string{"1m", "7d"} }, "time_windows"},
		{"negative max models", func(o *ObservabilityConfig) { o.Metrics.WindowedMetrics.MaxModels = -1 }, "max_models"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validateObservabilityContracts(observabilityTestConfig(tt.mutate))
			switch {
			case tt.wantErr == "" && err != nil:
				t.Fatalf("unexpected error: %v", err)
			case tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)):
				t.Fatalf("error = %v, want it to mention %q", err, tt.wantErr)
			}
		})
	}
}

// The reference configuration with one observability value changed must fail
// to load, so the Router never starts with it.
func TestReferenceConfigRejectsInvalidObservability(t *testing.T) {
	path := repoRootFromTestFile(t) + "/config/config.yaml"
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	reference := string(data)
	tests := []struct{ name, old, new, wantErr string }{
		{"zero update interval", "update_interval: 30s", "update_interval: 0s", "update_interval"},
		{"day window", "time_windows: [1m, 5m, 1h]", "time_windows: [1m, 1d, 7d]", "time_windows"},
		{"unknown sampler", "type: probabilistic\n          rate: 0.5", "type: parentbased_traceidratio\n          rate: 0.5", "sampling.type"},
		{"unknown exporter", "type: otlp\n          endpoint: jaeger:4317", "type: otlphttp\n          endpoint: jaeger:4317", "exporter.type"},
		{"endpoint with scheme", "endpoint: jaeger:4317", "endpoint: http://jaeger:4317", "exporter.endpoint"},
		{"rate above one", "rate: 0.5\n        resource:", "rate: 5\n        resource:", "sampling.rate"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if strings.Count(reference, tt.old) != 1 {
				t.Fatalf("reference config no longer contains %q exactly once", tt.old)
			}
			_, err := ParseFileBytes([]byte(strings.Replace(reference, tt.old, tt.new, 1)), path)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("load error = %v, want it to mention %q", err, tt.wantErr)
			}
		})
	}
}
