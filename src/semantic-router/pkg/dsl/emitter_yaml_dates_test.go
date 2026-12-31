package dsl

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestMergeRoutingIntoBasePreservesUnquotedDates(t *testing.T) {
	baseYAML := []byte(`version: v0.5
evaluation:
  records:
    - model: private-reasoner
      benchmark: acme/support-bench@1
      benchmark_profile: production
      reasoning_effort: high
      metrics:
        resolution_rate: 0.82
      source: https://evals.example/runs/42
      measured_at: 2026-09-09
providers:
  models:
    - name: private-reasoner
      api_format: openai
      backend_refs:
        - name: azure
          provider: azure-openai
          endpoint: https://example.openai.azure.com
          api_version: 2024-10-21
recipes:
  - name: default
`)

	cfg, err := config.ParseYAMLBytesWithoutEnvExpansion(baseYAML)
	if err != nil {
		t.Fatalf("ParseYAMLBytesWithoutEnvExpansion(baseYAML) failed: %v", err)
	}

	merged, err := MergeRoutingIntoBase(cfg, baseYAML)
	if err != nil {
		t.Fatalf("MergeRoutingIntoBase failed: %v", err)
	}
	if strings.Contains(string(merged), "T00:00:00Z") {
		t.Fatalf("MergeRoutingIntoBase rewrote unquoted date as RFC3339 timestamp:\n%s", string(merged))
	}
	if _, err := config.ParseYAMLBytesWithoutEnvExpansion(merged); err != nil {
		t.Fatalf("Router refused merged YAML: %v\n%s", err, string(merged))
	}
}
