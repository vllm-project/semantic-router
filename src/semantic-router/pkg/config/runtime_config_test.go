package config

import (
	"bytes"
	"strings"
	"testing"

	yamlv3 "gopkg.in/yaml.v3"
)

// LooperConfig.GetMaxResponseBytes bounds a single upstream model response so
// an oversized body cannot exhaust router memory. It mirrors the existing
// GetGRPCMaxMsgSize pattern: an MB knob with a safe default when unset.

func TestLooperConfigGetMaxResponseBytes_DefaultWhenUnset(t *testing.T) {
	cfg := &LooperConfig{}

	if got := cfg.GetMaxResponseBytes(); got != DefaultMaxResponseBytes {
		t.Errorf("GetMaxResponseBytes() = %d, want default %d", got, DefaultMaxResponseBytes)
	}
}

func TestLooperConfigGetMaxResponseBytes_ExplicitMB(t *testing.T) {
	cfg := &LooperConfig{MaxResponseBytesMB: 4}

	want := int64(4) * 1024 * 1024
	if got := cfg.GetMaxResponseBytes(); got != want {
		t.Errorf("GetMaxResponseBytes() = %d, want %d", got, want)
	}
}

func TestLooperConfigGetMaxResponseBytes_NonPositiveFallsBackToDefault(t *testing.T) {
	cfg := &LooperConfig{MaxResponseBytesMB: -5}

	if got := cfg.GetMaxResponseBytes(); got != DefaultMaxResponseBytes {
		t.Errorf("GetMaxResponseBytes() = %d, want default %d for non-positive input", got, DefaultMaxResponseBytes)
	}
}

func TestResponseCacheShadowCacheYAMLRoundTrip(t *testing.T) {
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
  stores:
    response_cache:
      backend_type: memory
      max_entries: 1024
      ttl_seconds: 600
      eviction_policy: shadowcache
      shadow_cache:
        prefix_cap: 16
        window_size: 256
        sample_k: 12
        eval_interval: 2
        margin_p_mult: 1.5
        default_p_per_1k: 2.25
        default_r: 0.75
        auto_calibrate_pr: false
        require_recent_non_harm: true
`
	decoder := yamlv3.NewDecoder(bytes.NewReader([]byte(doc)))
	decoder.KnownFields(true)
	var strict CanonicalConfig
	if err := decoder.Decode(&strict); err != nil {
		t.Fatalf("strict decode of shadow_cache YAML failed: %v", err)
	}

	cfg, err := ParseYAMLBytes([]byte(doc))
	if err != nil {
		t.Fatalf("ParseYAMLBytes failed: %v", err)
	}

	assertShadowCacheConfig := func(label string, parsed *RouterConfig) {
		t.Helper()
		if parsed.SemanticCache.BackendType != "memory" {
			t.Errorf("%s: backend_type = %q, want %q", label, parsed.SemanticCache.BackendType, "memory")
		}
		if parsed.SemanticCache.EvictionPolicy != "shadowcache" {
			t.Errorf("%s: eviction_policy = %q, want %q", label, parsed.SemanticCache.EvictionPolicy, "shadowcache")
		}
		sc := parsed.SemanticCache.ShadowCache
		if sc == nil {
			t.Fatalf("%s: shadow_cache is nil", label)
		}
		if sc.PrefixCap != 16 {
			t.Errorf("%s: prefix_cap = %d, want 16", label, sc.PrefixCap)
		}
		if sc.WindowSize != 256 {
			t.Errorf("%s: window_size = %d, want 256", label, sc.WindowSize)
		}
		if sc.SampleK != 12 {
			t.Errorf("%s: sample_k = %d, want 12", label, sc.SampleK)
		}
		if sc.EvalInterval != 2 {
			t.Errorf("%s: eval_interval = %d, want 2", label, sc.EvalInterval)
		}
		if sc.MarginPMult != 1.5 {
			t.Errorf("%s: margin_p_mult = %v, want 1.5", label, sc.MarginPMult)
		}
		if sc.DefaultPPer1K != 2.25 {
			t.Errorf("%s: default_p_per_1k = %v, want 2.25", label, sc.DefaultPPer1K)
		}
		if sc.DefaultR != 0.75 {
			t.Errorf("%s: default_r = %v, want 0.75", label, sc.DefaultR)
		}
		if sc.AutoCalibratePR == nil || *sc.AutoCalibratePR != false {
			t.Errorf("%s: auto_calibrate_pr = %v, want *false", label, sc.AutoCalibratePR)
		}
		if !sc.RequireRecentNonHarm {
			t.Errorf("%s: require_recent_non_harm = false, want true", label)
		}
	}

	assertShadowCacheConfig("initial parse", cfg)

	roundTripped := reconcileRoundTrip(t, cfg)
	assertShadowCacheConfig("round-trip", roundTripped)
}

func TestResponseCacheShadowCacheOmittedWhenUnset(t *testing.T) {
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
  stores:
    response_cache:
      backend_type: memory
      eviction_policy: shadowcache
`
	cfg, err := ParseYAMLBytes([]byte(doc))
	if err != nil {
		t.Fatalf("ParseYAMLBytes failed: %v", err)
	}
	if cfg.SemanticCache.EvictionPolicy != "shadowcache" {
		t.Fatalf("eviction_policy = %q, want %q", cfg.SemanticCache.EvictionPolicy, "shadowcache")
	}
	if cfg.SemanticCache.ShadowCache != nil {
		t.Fatalf("shadow_cache = %#v, want nil when omitted", cfg.SemanticCache.ShadowCache)
	}
	encoded, err := yamlv3.Marshal(CanonicalStaticConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatalf("marshal canonical config: %v", err)
	}
	if strings.Contains(string(encoded), "shadow_cache:") {
		t.Fatalf("expected omitted shadow_cache not to appear in canonical export:\n%s", encoded)
	}
}
