package dsl

import (
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestMergePreservesModelFactsTheDSLCannotExpress(t *testing.T) {
	base := []byte(`version: v0.5
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs: [{name: fake-a, endpoint: 127.0.0.1:8000, protocol: http}]
      display_name: Model A
      publisher: Acme
      presentation: {logo: package:acme, monogram: A, monochrome: false}
      distribution: {type: proprietary_api, source: https://acme.example}
      family: acme-family
      revision: r1
      released_at: "2026-01-01"
      knowledge_cutoff: "2025-06-01"
      lifecycle: active
      description: A model
      capabilities: [chat]
recipes:
  - name: default
    decisions:
      - name: shared
        priority: 1
        modelRefs: [{model: model-a}]
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`)
	original, err := config.ParseYAMLBytes(base)
	if err != nil {
		t.Fatal(err)
	}
	text, err := Decompile(original)
	if err != nil {
		t.Fatal(err)
	}
	compiled, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatal(errs)
	}
	mergedBytes, err := MergeRoutingIntoBase(compiled, base)
	if err != nil {
		t.Fatal(err)
	}
	var merged config.CanonicalConfig
	if err := yaml.Unmarshal(mergedBytes, &merged); err != nil {
		t.Fatal(err)
	}
	if len(merged.Providers.Models) == 0 {
		t.Fatalf("no provider models after merge:\n%s", mergedBytes)
	}
	got := merged.Providers.Models[0]
	var missing []string
	for name, value := range map[string]string{
		"display_name":     got.DisplayName,
		"publisher":        got.Publisher,
		"family":           got.Family,
		"revision":         got.Revision,
		"released_at":      got.ReleasedAt,
		"knowledge_cutoff": got.KnowledgeCutoff,
		"lifecycle":        got.Lifecycle,
	} {
		if value == "" {
			missing = append(missing, name)
		}
	}
	if got.Presentation == nil {
		missing = append(missing, "presentation")
	}
	if got.Distribution == nil {
		missing = append(missing, "distribution")
	}
	if len(missing) > 0 {
		t.Fatalf("DSL merge dropped model facts %v; providers.models[0] after merge:\n%s", missing, mergedBytes)
	}
}
