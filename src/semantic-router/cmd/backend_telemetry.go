package main

import (
	"context"
	"errors"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/backendtelemetry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/backendtelemetry/sglang"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/backendtelemetry/vllm"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func backendTelemetryRegistry() *backendtelemetry.Registry {
	registry := backendtelemetry.NewRegistry()
	for _, register := range []func(*backendtelemetry.Registry) error{vllm.Register, sglang.Register} {
		if err := register(registry); err != nil {
			panic(err) // a duplicate registration is a programming error
		}
	}
	return registry
}

// backendTelemetryRuntime owns a generation's collectors, samples and exported
// metrics. Snapshots with unchanged telemetry inputs share the whole part.
type backendTelemetryRuntime struct {
	store *backendtelemetry.Store
	// One collector per replica, so a slow scrape delays only its own polls.
	collectors []*backendtelemetry.Collector
	metrics    *metrics.BackendTelemetry
}

func (p *backendTelemetryRuntime) Activate() { p.metrics.Activate() }

func (p *backendTelemetryRuntime) Close(ctx context.Context) error {
	p.metrics.Close()
	err := p.closeCollectors(ctx)
	clearSamples := func() {
		if p.store != nil {
			p.store.Clear()
		}
	}
	if err != nil {
		// A bounded drain may end before an adapter returns. Clear only after
		// the writer has stopped, so a late result cannot repopulate the store.
		cleanupContext := context.WithoutCancel(ctx)
		go func() {
			_ = p.closeCollectors(cleanupContext)
			clearSamples()
		}()
	} else {
		clearSamples()
	}
	return err
}

func (p *backendTelemetryRuntime) closeCollectors(ctx context.Context) error {
	errs := make([]error, len(p.collectors))
	var wg sync.WaitGroup
	for i, collector := range p.collectors {
		wg.Go(func() { errs[i] = collector.Close(ctx) })
	}
	wg.Wait()
	return errors.Join(errs...)
}

func backendTelemetryPart() configsnapshot.PartBuilder {
	registry := backendTelemetryRegistry()
	return configsnapshot.PartBuilder{
		Component: configsnapshot.ComponentBackendTelemetry,
		Build: func(_ context.Context, candidate *configsnapshot.Snapshot, _ configsnapshot.Part) (configsnapshot.Part, error) {
			return startBackendTelemetry(candidate.Config(), registry)
		},
	}
}

func startBackendTelemetry(cfg *config.RouterConfig, registry *backendtelemetry.Registry) (*backendTelemetryRuntime, error) {
	telemetry := cfg.Observability.BackendTelemetry
	if !telemetry.Enabled {
		return &backendTelemetryRuntime{metrics: metrics.NewBackendTelemetry(nil, nil)}, nil
	}
	settings, err := telemetry.Settings()
	if err != nil {
		return nil, err
	}
	byEngine := backendTelemetryTargets(cfg)
	var adapters []backendtelemetry.Adapter
	var targets []backendtelemetry.Target
	for _, engine := range backendtelemetry.Engines() {
		engineTargets := byEngine[engine]
		if len(engineTargets) == 0 {
			continue
		}
		if !registry.Has(engine) {
			logging.ComponentWarnEvent("router", "backend_telemetry_engine_unsupported", map[string]interface{}{
				"engine":   string(engine),
				"backends": len(engineTargets),
				"effect":   "these backends report no load metrics; load-aware balancing falls back for their models",
			})
			continue
		}
		for _, target := range engineTargets {
			adapter, err := registry.New(engine, backendtelemetry.AdapterConfig{
				Targets: []backendtelemetry.Target{target}, RequestTimeout: settings.RequestTimeout, TTL: settings.TTL,
			})
			if err != nil {
				return nil, err
			}
			adapters = append(adapters, adapter)
			targets = append(targets, target)
		}
	}
	part := &backendTelemetryRuntime{store: backendtelemetry.NewStore(settings.TTL)}
	part.metrics = metrics.NewBackendTelemetry(part.store, targets)
	for i, adapter := range adapters {
		part.collectors = append(part.collectors, backendtelemetry.StartCollector(backendtelemetry.CollectorOptions{
			Adapters: []backendtelemetry.Adapter{adapter}, Store: part.store, Interval: settings.PollInterval,
			Report: reportBackendTelemetry(targets[i], part.metrics),
		}))
	}
	logging.ComponentEvent("router", "backend_telemetry_started", map[string]interface{}{
		"backends": len(targets), "poll_interval": settings.PollInterval.String(), "ttl": settings.TTL.String(),
	})
	return part, nil
}

func backendTelemetryTargets(cfg *config.RouterConfig) map[backendtelemetry.Engine][]backendtelemetry.Target {
	byEngine := make(map[backendtelemetry.Engine][]backendtelemetry.Target)
	for _, endpoint := range cfg.VLLMEndpoints {
		if !endpoint.Telemetry.Enabled() {
			continue
		}
		identity := endpoint.TelemetryIdentity()
		target := backendtelemetry.Target{
			Identity: identity, EndpointName: endpoint.Name, MetricsURL: endpoint.MetricsURL(),
		}
		if strings.EqualFold(endpoint.Protocol, "https") {
			tlsConfig, err := cfg.ProviderProfiles[endpoint.ProviderProfileName].TLS.ClientConfig()
			if err != nil {
				// Telemetry is optional: an unreadable TLS file leaves this
				// backend unobserved instead of failing the reload.
				logging.ComponentWarnEvent("router", "backend_telemetry_tls_unavailable", map[string]interface{}{
					"endpoint": endpoint.Name, "error": err.Error(),
					"effect": "this backend reports no load metrics; load-aware balancing falls back for its model",
				})
				continue
			}
			target.TLS = tlsConfig
		}
		byEngine[identity.Engine] = append(byEngine[identity.Engine], target)
	}
	return byEngine
}

func reportBackendTelemetry(
	target backendtelemetry.Target,
	scope *metrics.BackendTelemetry,
) func(backendtelemetry.Engine, []backendtelemetry.Observation, error) {
	return func(engine backendtelemetry.Engine, observations []backendtelemetry.Observation, err error) {
		scope.RecordScrape(target.Identity, len(observations) == 1 && observations[0].Validate() == nil)
		if err != nil {
			logging.ComponentDebugEvent("router", "backend_telemetry_scrape_failed", map[string]interface{}{
				"engine": string(engine), "error": err.Error(),
			})
		}
	}
}
