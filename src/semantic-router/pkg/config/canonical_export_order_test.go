package config

import (
	"fmt"
	"reflect"
	"testing"
)

const providerOrderTestYAML = `
version: v0.5
providers:
  models:
    - name: mid-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8001, protocol: http}]
    - name: zeta-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8002, protocol: http}]
    - name: alpha-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8003, protocol: http}]
global:
  router:
    config_source: kubernetes
`

func TestReconcilePreservesProviderModelOrder(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(providerOrderTestYAML))
	if err != nil {
		t.Fatalf("parse source config: %v", err)
	}

	parsed := reconcileRoundTrip(t, cfg)
	want := []string{"mid-chat", "zeta-chat", "alpha-chat"}
	if !reflect.DeepEqual(parsed.ProviderModelOrder, want) {
		t.Fatalf("provider model order = %q, want the authored %q", parsed.ProviderModelOrder, want)
	}
}

// Only the static export follows ProviderModelOrder. Models it does not name
// come after the ones it does, by name; the full export stays sorted by name.
func TestCanonicalStaticExportProviderModelOrder(t *testing.T) {
	sorted := []string{"alpha-chat", "mid-chat", "zeta-chat"}
	for _, tc := range []struct {
		name  string
		order []string
		want  []string
	}{
		{"every model", []string{"mid-chat", "zeta-chat", "alpha-chat"}, []string{"mid-chat", "zeta-chat", "alpha-chat"}},
		{"one model", []string{"mid-chat"}, []string{"mid-chat", "alpha-chat", "zeta-chat"}},
		{"a model that is not exported", []string{"gone", "zeta-chat"}, []string{"zeta-chat", "alpha-chat", "mid-chat"}},
		{"a model named twice", []string{"zeta-chat", "alpha-chat", "zeta-chat"}, []string{"zeta-chat", "alpha-chat", "mid-chat"}},
		{"no order", nil, sorted},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := ParseYAMLBytes([]byte(providerOrderTestYAML))
			if err != nil {
				t.Fatalf("parse source config: %v", err)
			}
			cfg.ProviderModelOrder = tc.order

			if got := providerModelNames(CanonicalStaticConfigFromRouterConfig(cfg).Providers.Models); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("static export = %q, want %q", got, tc.want)
			}
			if got := providerModelNames(CanonicalConfigFromRouterConfig(cfg).Providers.Models); !reflect.DeepEqual(got, sorted) {
				t.Errorf("full export = %q, want %q", got, sorted)
			}
		})
	}
}

// The models stand neither by name nor in its reverse, and model-20 stands
// before model-30.
func TestOrderProviderModelsKeepsTheRestAsTheyStood(t *testing.T) {
	models := make([]CanonicalProviderModel, 40)
	want := []string{"model-30", "model-20"}
	for i := range models {
		models[i].Name = fmt.Sprintf("model-%02d", (i*7+13)%len(models))
		if models[i].Name != "model-30" && models[i].Name != "model-20" {
			want = append(want, models[i].Name)
		}
	}

	orderProviderModels(models, []string{"model-30", "model-20"})
	if got := providerModelNames(models); !reflect.DeepEqual(got, want) {
		t.Fatalf("order = %q, want %q", got, want)
	}
}

func TestCanonicalStaticExportWithoutConfig(t *testing.T) {
	if got := CanonicalStaticConfigFromRouterConfig(nil); len(got.Providers.Models) != 0 {
		t.Fatalf("static export of no config has models: %+v", got.Providers.Models)
	}
}

func providerModelNames(models []CanonicalProviderModel) []string {
	names := make([]string, 0, len(models))
	for _, model := range models {
		names = append(names, model.Name)
	}
	return names
}
