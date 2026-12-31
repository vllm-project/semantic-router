package dsl

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The documentation writes measured_at without quotes. The Router reads such a
// date as text, and a plain on as true. A merge keeps both meanings.
func TestMergeRoutingIntoBaseKeepsPlainScalars(t *testing.T) {
	for name, base := range map[string]string{
		"dates": `version: v0.5
providers:
  models:
    - name: private-chat
      released_at: 2025-08-05
      backend_refs:
        - name: primary
          provider: azure-openai
          endpoint: https://example.openai.azure.com
          api_version: 2024-10-21
evaluation:
  records:
    - model: private-chat
      benchmark: livecodebench/livecodebench@6.0.0
      metrics: {pass_at_1: 0.61}
      measured_at: 2026-09-09
      metadata: {harness_date: 2026-09-01, runs: 3}
recipes:
  - name: default
    decisions:
      - name: all
        priority: 1
        rules: {operator: AND}
        modelRefs: [{model: private-chat}]
        annotations: {reviewed: 2026-09-09}
`,
		"on and off": `version: v0.5
providers:
  models:
    - name: private-chat
global:
  router:
    list_backend_models: on
    clear_route_cache: off
recipes:
  - name: default
`,
	} {
		t.Run(name, func(t *testing.T) {
			original, err := config.ParseYAMLBytes([]byte(base))
			if err != nil {
				t.Fatalf("parse base: %v", err)
			}
			compiled, errs := Compile("ROUTE all {\n  PRIORITY 1\n  MODEL \"private-chat\"\n}\n")
			if len(errs) > 0 {
				t.Fatalf("Compile errors: %v", errs)
			}
			merged, err := MergeRoutingIntoBase(compiled, []byte(base))
			if err != nil {
				t.Fatalf("MergeRoutingIntoBase: %v", err)
			}
			reloaded, err := config.ParseYAMLBytes(merged)
			if err != nil {
				t.Fatalf("the Router refuses the merged config: %v\n%s", err, merged)
			}
			want, got := config.CanonicalConfigFromRouterConfig(original), config.CanonicalConfigFromRouterConfig(reloaded)
			if diff := cmp.Diff(want.Evaluation, got.Evaluation); diff != "" {
				t.Errorf("evaluation changed in the merge (-base +merged):\n%s", diff)
			}
			if diff := cmp.Diff(want.Providers.Models, got.Providers.Models); diff != "" {
				t.Errorf("provider models changed in the merge (-base +merged):\n%s", diff)
			}
			if diff := cmp.Diff(baseAnnotations(want), baseAnnotations(got)); diff != "" {
				t.Errorf("decision annotations changed in the merge (-base +merged):\n%s", diff)
			}
			if want.Global.Router.ListBackendModels != got.Global.Router.ListBackendModels || want.Global.Router.ClearRouteCache != got.Global.Router.ClearRouteCache {
				t.Errorf("router flags changed in the merge: %+v, want %+v", got.Global.Router, want.Global.Router)
			}
		})
	}
}

func baseAnnotations(cfg config.CanonicalConfig) []interface{} {
	var annotations []interface{}
	for _, recipe := range cfg.Recipes {
		for _, decision := range recipe.Decisions {
			if len(decision.Annotations) > 0 {
				annotations = append(annotations, decision.Annotations)
			}
		}
	}
	return annotations
}
