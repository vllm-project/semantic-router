package dsl

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The documentation writes measured_at without quotes, and the Router reads such
// a date as text.
const plainDatesBase = `version: v0.5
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
`

// mergeIntoBase gives the base and the merged config as the Router reads them.
func mergeIntoBase(t *testing.T, base, dsl string) (original, merged config.CanonicalConfig) {
	t.Helper()
	parsed, err := config.ParseYAMLBytes([]byte(base))
	if err != nil {
		t.Fatalf("parse base: %v", err)
	}
	compiled, errs := Compile(dsl)
	if len(errs) > 0 {
		t.Fatalf("Compile errors: %v", errs)
	}
	document, err := MergeRoutingIntoBase(compiled, []byte(base))
	if err != nil {
		t.Fatalf("MergeRoutingIntoBase: %v", err)
	}
	reloaded, err := config.ParseYAMLBytes(document)
	if err != nil {
		t.Fatalf("the Router refuses the merged config: %v\n%s", err, document)
	}
	return config.CanonicalConfigFromRouterConfig(parsed), config.CanonicalConfigFromRouterConfig(reloaded)
}

func TestMergeRoutingIntoBaseKeepsPlainDates(t *testing.T) {
	want, got := mergeIntoBase(t, plainDatesBase, "ROUTE all {\n  PRIORITY 1\n  MODEL \"private-chat\"\n}\n")
	if diff := cmp.Diff(want.Evaluation, got.Evaluation); diff != "" {
		t.Errorf("evaluation changed in the merge (-base +merged):\n%s", diff)
	}
	if diff := cmp.Diff(want.Providers.Models, got.Providers.Models); diff != "" {
		t.Errorf("provider models changed in the merge (-base +merged):\n%s", diff)
	}
	if diff := cmp.Diff(decisionAnnotations(want), decisionAnnotations(got)); diff != "" {
		t.Errorf("decision annotations changed in the merge (-base +merged):\n%s", diff)
	}
}

// The merge finds the base policy of a decision by its name, also when the name
// is a word that YAML 1.1 reads as a boolean.
func TestMergeRoutingIntoBaseFindsADecisionNamedYes(t *testing.T) {
	const base = `version: v0.5
providers:
  models:
    - name: private-chat
recipes:
  - name: default
    decisions:
      - name: "yes"
        priority: 1
        rules: {operator: AND}
        modelRefs: [{model: private-chat}]
        annotations: {owner: search}
`
	_, got := mergeIntoBase(t, base, "ROUTE \"yes\" {\n  PRIORITY 1\n  MODEL \"private-chat\"\n}\n")
	want := []interface{}{map[string]interface{}{"owner": "search"}}
	if diff := cmp.Diff(want, decisionAnnotations(got)); diff != "" {
		t.Errorf("annotations of the decision yes (-want +got):\n%s", diff)
	}
}

func decisionAnnotations(cfg config.CanonicalConfig) []interface{} {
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
