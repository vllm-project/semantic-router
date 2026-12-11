package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	// Registers the vllm_router adapter named by runtime_metrics.type.
	_ "github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics/vllmrouter"
)

func (r *OpenAIRouter) runtimeMetricsSource(cfg config.RuntimeMetricsConfig) runtimemetrics.Source {
	return r.runtimeMetrics.Source(runtimemetrics.Options{
		Type: cfg.Type, Endpoint: cfg.Endpoint, TokenEnv: cfg.BearerTokenEnv,
		SchedulingEndpoints: cfg.SchedulingEndpoints,
		Timeout:             time.Duration(cfg.TimeoutMillis) * time.Millisecond,
		Refresh:             time.Duration(cfg.RefreshMillis) * time.Millisecond,
	})
}
