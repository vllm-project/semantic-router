package config

import (
	"fmt"
	"testing"

	yamlv3 "gopkg.in/yaml.v3"
)

func reconcileRoundTrip(t *testing.T, cfg *RouterConfig) *RouterConfig {
	t.Helper()
	canonical := CanonicalStaticConfigFromRouterConfig(cfg)
	encoded, err := yamlv3.Marshal(canonical)
	if err != nil {
		t.Fatalf("marshal canonical config: %v", err)
	}
	parsed, err := ParseYAMLBytes(encoded)
	if err != nil {
		t.Fatalf("parse canonical config: %v", err)
	}
	return parsed
}

func TestReconcilePreservesResponseCacheTTLZero(t *testing.T) {
	cfg := &RouterConfig{}
	cfg.SemanticCache.TTLSeconds = 0

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.SemanticCache.TTLSeconds != 0 {
		t.Fatalf("response_cache.ttl_seconds = %d, want 0", parsed.SemanticCache.TTLSeconds)
	}
}

func TestReconcilePreservesRouterReplayTTLZero(t *testing.T) {
	cfg := &RouterConfig{}
	cfg.RouterReplay.TTLSeconds = 0

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.RouterReplay.TTLSeconds != 0 {
		t.Fatalf("router_replay.ttl_seconds = %d, want 0", parsed.RouterReplay.TTLSeconds)
	}
}

func TestReconcilePreservesTracingInsecureFalse(t *testing.T) {
	cfg := &RouterConfig{}
	cfg.Observability.Tracing.Exporter.Insecure = false

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.Observability.Tracing.Exporter.Insecure {
		t.Fatal("tracing.exporter.insecure = true, want false")
	}
}

func TestReconcilePreservesResponseAPIZero(t *testing.T) {
	cfg := &RouterConfig{}
	cfg.ResponseAPI.TTLSeconds = 0
	cfg.ResponseAPI.MaxResponses = 0

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.ResponseAPI.TTLSeconds != 0 || parsed.ResponseAPI.MaxResponses != 0 {
		t.Fatalf("response_api = %d/%d, want 0/0",
			parsed.ResponseAPI.TTLSeconds, parsed.ResponseAPI.MaxResponses)
	}
}

func TestReconcilePreservesMemoryRetrievalLimitZero(t *testing.T) {
	cfg := &RouterConfig{}
	cfg.Memory.DefaultRetrievalLimit = 0

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.Memory.DefaultRetrievalLimit != 0 {
		t.Fatalf("memory.default_retrieval_limit = %d, want 0", parsed.Memory.DefaultRetrievalLimit)
	}
}

func TestReconcilePreservesFlowStateTTLZero(t *testing.T) {
	const doc = `
version: v0.5
providers:
  models:
    - name: m
      provider_model_id: m
      backend_refs:
        - name: primary
          endpoint: 127.0.0.1:8000
          protocol: http
          weight: 100
recipes:
  - name: default
    strategy: priority
    decisions:
      - name: r
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: m
global:
  integrations:
    looper:
      flow:
        state:
          ttl_seconds: 0
`
	cfg, err := ParseYAMLBytes([]byte(doc))
	if err != nil {
		t.Fatalf("parse source config: %v", err)
	}

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.Looper.Flow.State.TTLSeconds != 0 {
		t.Fatalf("looper.flow.state.ttl_seconds = %d, want 0", parsed.Looper.Flow.State.TTLSeconds)
	}
}

func TestReconcilePreservesTracingSamplingRateZero(t *testing.T) {
	cfg := &RouterConfig{}
	cfg.Observability.Tracing.Sampling.Rate = 0

	parsed := reconcileRoundTrip(t, cfg)
	if parsed.Observability.Tracing.Sampling.Rate != 0 {
		t.Fatalf("tracing.sampling.rate = %v, want 0", parsed.Observability.Tracing.Sampling.Rate)
	}
}

// An external gateway profile turns model selection off, which the
// metadata-only dispatch of its models depends on.
func TestStaticExportKeepsExternalGatewayDispatch(t *testing.T) {
	const model = "openai/gpt-oss-20b"
	static, err := ParseYAMLBytes([]byte(`
version: v0.5
listeners: []
providers:
  models:
    - name: openai/gpt-oss-20b
      api_format: openai
recipes:
  - name: default
global:
  router:
    model_selection:
      enabled: false
`))
	if err != nil {
		t.Fatalf("parse static config: %v", err)
	}
	if !static.UsesExternalGatewayDispatch(model) {
		t.Fatal("the static config does not use external gateway dispatch")
	}
	if !reconcileRoundTrip(t, static).UsesExternalGatewayDispatch(model) {
		t.Fatal("the static export loses external gateway dispatch")
	}
}

// A written 0 means no entry limit, and any other value is the limit.
func TestStaticExportKeepsCacheLimitAsWritten(t *testing.T) {
	for _, limit := range []int{0, 7} {
		static, err := ParseYAMLBytes([]byte(fmt.Sprintf("version: v0.5\nglobal:\n  stores:\n    response_cache:\n      max_entries: %d\n", limit)))
		if err != nil {
			t.Fatalf("parse static config: %v", err)
		}
		if got := reconcileRoundTrip(t, static).SemanticCache.MaxEntries; got != limit {
			t.Errorf("max_entries: %d comes out of the static export as %d", limit, got)
		}
	}
}

// A document decoded without the defaults must not come out with model
// selection written off.
func TestCanonicalConfigKeepsUnsetModelSelection(t *testing.T) {
	for _, router := range []string{"clear_route_cache: true", "model_selection: {}"} {
		var canonical CanonicalConfig
		if err := yamlv3.Unmarshal([]byte("version: v0.5\nglobal:\n  router:\n    "+router+"\n"), &canonical); err != nil {
			t.Fatal(err)
		}
		encoded, err := yamlv3.Marshal(canonical)
		if err != nil {
			t.Fatal(err)
		}
		parsed, err := ParseYAMLBytes(encoded)
		if err != nil {
			t.Fatal(err)
		}
		if !parsed.ModelSelection.Enabled {
			t.Errorf("router block %q: model_selection.enabled = false after an export, want true", router)
		}
	}
}

// A nil switch is on, and the defaults write it.
func TestUnsetModelSelectionIsOn(t *testing.T) {
	var cfg RouterConfig
	applyCanonicalRouterGlobal(&cfg, CanonicalRouterGlobal{})
	if !cfg.ModelSelection.Enabled {
		t.Error("an unset model_selection.enabled turns model selection off")
	}
	if enabled := DefaultCanonicalGlobal().Router.ModelSelection.Enabled; enabled == nil || !*enabled {
		t.Error("the default global block does not write model_selection.enabled: true")
	}
}
