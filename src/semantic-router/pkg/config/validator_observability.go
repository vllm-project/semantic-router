package config

import (
	"fmt"
	"strings"
	"time"
)

// Tracing values the Router's tracer understands. They are checked at load:
// the tracer is built after the Router starts serving and only logs a value
// it does not know, which would leave tracing off or sampling every request.
var (
	tracingExporterTypes = []string{"otlp", "stdout"}
	tracingSamplingTypes = []string{"always_on", "always_off", "probabilistic", "traceidratio", "trace_id_ratio"}
)

func validateObservabilityContracts(cfg *RouterConfig) error {
	if err := validateTracingConfig(cfg.Observability.Tracing); err != nil {
		return err
	}
	return validateWindowedMetricsConfig(cfg.Observability.Metrics.WindowedMetrics)
}

func validateTracingConfig(tracing TracingConfig) error {
	if !tracing.Enabled {
		return nil
	}
	const path = "global.services.observability.tracing"
	exporter := strings.ToLower(strings.TrimSpace(tracing.Exporter.Type))
	if !containsString(tracingExporterTypes, exporter) {
		return fmt.Errorf("%s.exporter.type %q is not supported; use one of %s",
			path, tracing.Exporter.Type, strings.Join(tracingExporterTypes, ", "))
	}
	if exporter == "otlp" && strings.Contains(tracing.Exporter.Endpoint, "://") {
		return fmt.Errorf("%s.exporter.endpoint %q must be host:port for the OTLP gRPC exporter, without a scheme",
			path, tracing.Exporter.Endpoint)
	}
	sampling := strings.ToLower(strings.TrimSpace(tracing.Sampling.Type))
	if sampling != "" && !containsString(tracingSamplingTypes, sampling) {
		return fmt.Errorf("%s.sampling.type %q is not supported; use one of %s",
			path, tracing.Sampling.Type, strings.Join(tracingSamplingTypes, ", "))
	}
	if rate := tracing.Sampling.Rate; rate < 0 || rate > 1 {
		return fmt.Errorf("%s.sampling.rate must be between 0 and 1, got %v", path, rate)
	}
	return nil
}

func validateWindowedMetricsConfig(windowed WindowedMetricsConfig) error {
	if !windowed.Enabled {
		return nil
	}
	const path = "global.services.observability.metrics.windowed_metrics"
	if _, err := ParsePeriodicInterval(windowed.UpdateInterval, time.Second); err != nil {
		return fmt.Errorf("%s.update_interval: %w", path, err)
	}
	for _, window := range windowed.TimeWindows {
		d, err := time.ParseDuration(strings.TrimSpace(window))
		if err != nil || d <= 0 {
			return fmt.Errorf("%s.time_windows: %q is not a positive Go duration such as 5m or 24h", path, window)
		}
	}
	if windowed.MaxModels < 0 {
		return fmt.Errorf("%s.max_models must not be negative, got %d", path, windowed.MaxModels)
	}
	return nil
}
