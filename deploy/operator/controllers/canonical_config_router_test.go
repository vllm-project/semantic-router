package controllers

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"gopkg.in/yaml.v3"
	apiextensionsv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	"k8s.io/utils/ptr"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestOperatorRouterConfigReachesParsedRouterConfig(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{
		Config: vllmv1alpha1.ConfigSpec{
			Router: &apiextensionsv1.JSON{Raw: []byte(`{
				"allow_request_extension_fields": ["logprobs", "vllm_xargs"],
				"allow_lossy_translation": ["tool_result.is_error"],
				"enabled": false,
				"max_tools_per_request": 256,
				"drain_timeout_seconds": 0,
				"clear_route_cache": false,
				"fallback": {
					"enabled": true,
					"max_attempts": 2,
					"total_timeout": "30s"
				},
				"headers": {
					"session_id_headers": ["x-session-id"]
				}
			}`)},
		},
	}}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}
	data, err := yaml.Marshal(canonical)
	if err != nil {
		t.Fatalf("marshal generated config: %v", err)
	}
	cfg, err := routerconfig.ParseYAMLBytes(data)
	if err != nil {
		t.Fatalf("router rejects operator-generated config: %v\n%s", err, data)
	}

	if !slices.Equal(cfg.AllowRequestExtensionFields, []string{"logprobs", "vllm_xargs"}) {
		t.Fatalf("allow_request_extension_fields = %v", cfg.AllowRequestExtensionFields)
	}
	if !slices.Equal(cfg.AllowLossyTranslation, []string{"tool_result.is_error"}) {
		t.Fatalf("allow_lossy_translation = %v", cfg.AllowLossyTranslation)
	}
	if cfg.MaxToolsPerRequest != 256 {
		t.Fatalf("max_tools_per_request = %d, want 256", cfg.MaxToolsPerRequest)
	}
	if cfg.DrainTimeoutSeconds == nil || *cfg.DrainTimeoutSeconds != 0 {
		t.Fatalf("drain_timeout_seconds = %v, want 0", cfg.DrainTimeoutSeconds)
	}
	if cfg.RouterEnabled == nil || *cfg.RouterEnabled {
		t.Fatalf("enabled = %v, want false", cfg.RouterEnabled)
	}
	if cfg.ClearRouteCache {
		t.Fatal("clear_route_cache = true, want false")
	}
	if !cfg.ModelSelection.Enabled {
		t.Fatal("model_selection.enabled default was lost")
	}
	if cfg.Fallback == nil || !cfg.Fallback.Enabled || cfg.Fallback.MaxAttempts != 2 || cfg.Fallback.TotalTimeout != 30*time.Second {
		t.Fatalf("fallback = %+v", cfg.Fallback)
	}
	if !slices.Equal(cfg.Headers.SessionIDHeaders, []string{"x-session-id"}) {
		t.Fatalf("headers.session_id_headers = %v", cfg.Headers.SessionIDHeaders)
	}
	if cfg.ConfigSource != routerconfig.ConfigSourceFile {
		t.Fatalf("config_source = %q, want %q", cfg.ConfigSource, routerconfig.ConfigSourceFile)
	}
}

func TestOperatorRouterConfigPreservesOmittedDefaults(t *testing.T) {
	cases := []struct {
		name string
		raw  string
	}{
		{"sparse override", `{"allow_request_extension_fields":["logprobs"]}`},
		{"explicit file config_source", `{"config_source":"file","allow_request_extension_fields":["vllm_xargs"]}`},
		{"empty object", `{}`},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := &SemanticRouterReconciler{}
			sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{
				Config: vllmv1alpha1.ConfigSpec{
					Router: &apiextensionsv1.JSON{Raw: []byte(tc.raw)},
				},
			}}

			canonical, err := r.buildCanonicalConfig(context.Background(), sr)
			if err != nil {
				t.Fatalf("buildCanonicalConfig failed: %v", err)
			}
			data, err := yaml.Marshal(canonical)
			if err != nil {
				t.Fatalf("marshal generated config: %v", err)
			}
			cfg, err := routerconfig.ParseYAMLBytes(data)
			if err != nil {
				t.Fatalf("router rejects operator-generated config: %v\n%s", err, data)
			}
			if !cfg.ClearRouteCache {
				t.Fatal("clear_route_cache default was lost")
			}
			if !cfg.ModelSelection.Enabled {
				t.Fatal("model_selection.enabled default was lost")
			}
			if cfg.ConfigSource != routerconfig.ConfigSourceFile {
				t.Fatalf("config_source = %q, want %q", cfg.ConfigSource, routerconfig.ConfigSourceFile)
			}
		})
	}
}

func TestOperatorRouterConfigSupportsStrategyAndStreamedBodyWithoutTopLevel(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{
		Config: vllmv1alpha1.ConfigSpec{
			Router: &apiextensionsv1.JSON{Raw: []byte(`{
				"strategy": "priority",
				"streamed_body": {"enabled": true, "max_bytes": 2097152, "timeout_sec": 15}
			}`)},
		},
	}}

	canonical, err := r.buildCanonicalConfig(context.Background(), sr)
	if err != nil {
		t.Fatalf("buildCanonicalConfig failed: %v", err)
	}
	data, err := yaml.Marshal(canonical)
	if err != nil {
		t.Fatalf("marshal generated config: %v", err)
	}
	cfg, err := routerconfig.ParseYAMLBytes(data)
	if err != nil {
		t.Fatalf("router rejects operator-generated config: %v\n%s", err, data)
	}
	if cfg.Strategy != "priority" {
		t.Fatalf("strategy = %q, want priority", cfg.Strategy)
	}
	if !cfg.StreamedBodyMode || cfg.MaxStreamedBodyBytes != 2097152 || cfg.StreamedBodyTimeoutSec != 15 {
		t.Fatalf("streamed_body = {enabled:%v max_bytes:%d timeout_sec:%d}",
			cfg.StreamedBodyMode, cfg.MaxStreamedBodyBytes, cfg.StreamedBodyTimeoutSec)
	}
}

func TestOperatorRouterConfigRejectsInvalidAndConflictingInputs(t *testing.T) {
	cases := []struct {
		name    string
		spec    vllmv1alpha1.ConfigSpec
		wantErr string
	}{
		{
			name: "unknown top-level key",
			spec: vllmv1alpha1.ConfigSpec{
				Router: &apiextensionsv1.JSON{Raw: []byte(`{"allow_request_ext_fields":["logprobs"]}`)},
			},
			wantErr: "config.router",
		},
		{
			name: "unknown nested key in fallback",
			spec: vllmv1alpha1.ConfigSpec{
				Router: &apiextensionsv1.JSON{Raw: []byte(`{"fallback":{"unknown_knob":1}}`)},
			},
			wantErr: "config.router",
		},
		{
			name: "non-object json",
			spec: vllmv1alpha1.ConfigSpec{
				Router: &apiextensionsv1.JSON{Raw: []byte(`["logprobs"]`)},
			},
			wantErr: "config.router",
		},
		{
			name: "null json",
			spec: vllmv1alpha1.ConfigSpec{
				Router: &apiextensionsv1.JSON{Raw: []byte(`null`)},
			},
			wantErr: "must be an object",
		},
		{
			name: "kubernetes config_source",
			spec: vllmv1alpha1.ConfigSpec{
				Router: &apiextensionsv1.JSON{Raw: []byte(`{"config_source":"kubernetes"}`)},
			},
			wantErr: "config.router.config_source",
		},
		{
			name: "empty config_source",
			spec: vllmv1alpha1.ConfigSpec{
				Router: &apiextensionsv1.JSON{Raw: []byte(`{"config_source":""}`)},
			},
			wantErr: "config.router.config_source",
		},
		{
			name: "strategy set in both router and top-level config",
			spec: vllmv1alpha1.ConfigSpec{
				Strategy: "priority",
				Router:   &apiextensionsv1.JSON{Raw: []byte(`{"strategy":"priority"}`)},
			},
			wantErr: "config.router.strategy conflicts with config.strategy",
		},
		{
			name: "streamed_body set in both router and top-level config",
			spec: vllmv1alpha1.ConfigSpec{
				StreamedBody: &vllmv1alpha1.StreamedBodyConfig{Enabled: true, MaxBytes: ptr.To[int64](10485760)},
				Router:       &apiextensionsv1.JSON{Raw: []byte(`{"streamed_body":{"enabled":true,"max_bytes":10485760}}`)},
			},
			wantErr: "config.router.streamed_body conflicts with config.streamed_body",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := &SemanticRouterReconciler{}
			sr := &vllmv1alpha1.SemanticRouter{Spec: vllmv1alpha1.SemanticRouterSpec{Config: tc.spec}}
			_, err := r.buildCanonicalConfig(context.Background(), sr)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("buildCanonicalConfig() err = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}
