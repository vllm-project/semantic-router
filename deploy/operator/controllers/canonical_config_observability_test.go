package controllers

import (
	"context"
	"path/filepath"
	"testing"

	"sigs.k8s.io/yaml"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestTracingWithoutExporterBlockPreservesRouterDefaults(t *testing.T) {
	structural := loadSemanticRouterStructural(t, filepath.Join("..", "config", "crd", "bases", "vllm.ai_semanticrouters.yaml"))
	for _, tc := range []struct {
		name         string
		tracingYAML  string
		wantType     string
		wantInsecure bool
	}{
		{
			name:         "omitted exporter block keeps router defaults",
			tracingYAML:  "{enabled: true}",
			wantType:     "otlp",
			wantInsecure: true,
		},
		{
			name:         "empty exporter block uses CRD defaults",
			tracingYAML:  "{enabled: true, exporter: {}}",
			wantType:     "otlp",
			wantInsecure: true,
		},
		{
			name:         "explicit stdout exporter overrides defaults",
			tracingYAML:  "{enabled: true, exporter: {type: stdout, insecure: false}}",
			wantType:     "stdout",
			wantInsecure: false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var spec map[string]interface{}
			if err := yaml.Unmarshal([]byte("config:\n  observability:\n    tracing: "+tc.tracingYAML+ "\n"), &spec); err != nil {
				t.Fatalf("unmarshal spec: %v", err)
			}
			sr := admitSemanticRouter(t, structural, spec)
			r := &SemanticRouterReconciler{}
			canonical, err := r.buildCanonicalConfig(context.Background(), sr)
			if err != nil {
				t.Fatalf("buildCanonicalConfig: %v", err)
			}

			tracing := canonical.Global.Services.Observability.Tracing
			if !tracing.Enabled {
				t.Fatalf("tracing.enabled = false, want true")
			}
			if tracing.Exporter.Type != tc.wantType {
				t.Fatalf("tracing.exporter.type = %q, want %q", tracing.Exporter.Type, tc.wantType)
			}
			if tracing.Exporter.Insecure != tc.wantInsecure {
				t.Fatalf("tracing.exporter.insecure = %v, want %v", tracing.Exporter.Insecure, tc.wantInsecure)
			}
			if tracing.Sampling.Type == "" {
				t.Fatalf("tracing.sampling.type is empty, want router default")
			}
			if tracing.Resource.ServiceName == "" {
				t.Fatalf("tracing.resource.service_name is empty, want router default")
			}
			if canonical.Global.Services.Observability.Metrics.Enabled == nil || !*canonical.Global.Services.Observability.Metrics.Enabled {
				t.Fatalf("observability.metrics.enabled = %v, want router default true", canonical.Global.Services.Observability.Metrics.Enabled)
			}

			raw, err := r.generateConfigYAML(context.Background(), sr)
			if err != nil {
				t.Fatalf("generateConfigYAML: %v", err)
			}
			if _, err := routerconfig.ParseYAMLBytes([]byte(raw)); err != nil {
				t.Fatalf("Router rejected Operator-generated config.yaml: %v", err)
			}
		})
	}
}
