package dsl

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A route's modelRefs[].reasoning_description is read by the multi-factor
// candidate estimates, so an unedited DSL round trip must keep it (#8978).
const reasoningDescriptionConfig = `version: v0.5
recipes:
  - name: default
    signals:
      domains:
        - name: test
          labels: [other]
          description: test
    decisions:
      - name: described_route
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: domain
              name: test
        modelRefs:
          - model: test-model
            use_reasoning: false
            reasoning_description: "answering from the short prompt"
          - model: plain-model
providers:
  models:
    - name: test-model
    - name: plain-model
`

func TestModelRefReasoningDescriptionSurvivesDSLRoundTrip(t *testing.T) {
	base := []byte(reasoningDescriptionConfig)
	original, err := config.ParseYAMLBytes(base)
	if err != nil {
		t.Fatalf("ParseYAMLBytes error: %v", err)
	}

	dslText, err := Decompile(original)
	if err != nil {
		t.Fatalf("Decompile error: %v", err)
	}
	if !strings.Contains(dslText, `reasoning_description = "answering from the short prompt"`) {
		t.Fatalf("decompiled DSL drops the reasoning_description:\n%s", dslText)
	}

	compiled, errs := Compile(dslText)
	if len(errs) > 0 {
		t.Fatalf("Compile errors: %v", errs)
	}
	merged, err := MergeRoutingIntoBase(compiled, base)
	if err != nil {
		t.Fatalf("MergeRoutingIntoBase error: %v", err)
	}
	deployed, err := config.ParseYAMLBytes(merged)
	if err != nil {
		t.Fatalf("round-tripped config fails to parse: %v", err)
	}

	got := modelRefDescriptions(deployed)
	want := map[string]string{
		"described_route/test-model":  "answering from the short prompt",
		"described_route/plain-model": "",
	}
	for key, wantValue := range want {
		if got[key] != wantValue {
			t.Fatalf("reasoning_description for %s after the round trip = %q, want %q", key, got[key], wantValue)
		}
	}
}

func modelRefDescriptions(cfg *config.RouterConfig) map[string]string {
	descriptions := make(map[string]string)
	for _, ref := range cfg.RoutingDecisionRefs() {
		key := config.RoutingDecisionKey(ref.Recipe, ref.Decision.Name)
		for _, model := range ref.Decision.ModelRefs {
			descriptions[key+"/"+model.Model] = model.ReasoningDescription
		}
	}
	return descriptions
}

// The shipped config carries three direct model refs with a description; an
// unedited round trip must return them unchanged.
func TestShippedConfigKeepsModelRefReasoningDescriptions(t *testing.T) {
	base, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "config", "config.yaml"))
	if err != nil {
		t.Fatalf("read config/config.yaml: %v", err)
	}
	original, err := config.ParseYAMLBytesDeferringEnv(base)
	if err != nil {
		t.Fatalf("ParseYAMLBytesDeferringEnv error: %v", err)
	}
	dslText, err := Decompile(original)
	if err != nil {
		t.Fatalf("Decompile error: %v", err)
	}
	compiled, errs := Compile(dslText)
	if len(errs) > 0 {
		t.Fatalf("Compile errors: %v", errs)
	}
	merged, err := MergeRoutingIntoBase(compiled, base)
	if err != nil {
		t.Fatalf("MergeRoutingIntoBase error: %v", err)
	}
	deployed, err := config.ParseYAMLBytes(merged)
	if err != nil {
		t.Fatalf("round-tripped config fails to parse: %v", err)
	}

	before := modelRefDescriptions(original)
	after := modelRefDescriptions(deployed)
	described := 0
	for key, want := range before {
		if want == "" {
			continue
		}
		described++
		if after[key] != want {
			t.Fatalf("reasoning_description for %s after the round trip = %q, want %q", key, after[key], want)
		}
	}
	if described == 0 {
		t.Fatal("config/config.yaml has no modelRefs with a reasoning_description; the fixture this test guards is gone")
	}
}
