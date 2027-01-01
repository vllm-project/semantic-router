package apiserver

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestDecodeYAMLDocumentPreservesUnquotedDates(t *testing.T) {
	raw := []byte(`version: v0.5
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

	doc, err := decodeYAMLDocument(raw)
	if err != nil {
		t.Fatalf("decodeYAMLDocument failed: %v", err)
	}

	evalSection, ok := doc["evaluation"].(map[string]any)
	if !ok {
		t.Fatalf("expected evaluation map, got %T", doc["evaluation"])
	}
	records, ok := evalSection["records"].([]any)
	if !ok || len(records) != 1 {
		t.Fatalf("expected 1 evaluation record, got %#v", evalSection["records"])
	}
	rec, ok := records[0].(map[string]any)
	if !ok {
		t.Fatalf("expected record map, got %T", records[0])
	}
	if got, ok := rec["measured_at"].(string); !ok || got != "2026-09-09" {
		t.Fatalf("expected measured_at string %q, got %T (%v)", "2026-09-09", rec["measured_at"], rec["measured_at"])
	}

	normalized, err := normalizeRouterConfigDocumentWithParser(doc, config.ParseYAMLBytesWithoutEnvExpansion)
	if err != nil {
		t.Fatalf("normalizeRouterConfigDocumentWithParser failed: %v", err)
	}
	if strings.Contains(string(normalized), "T00:00:00Z") {
		t.Fatalf("normalized YAML rewrote unquoted date as RFC3339 timestamp:\n%s", string(normalized))
	}

	redacted, err := redactNormalizedConfigYAML(normalized)
	if err != nil {
		t.Fatalf("redactNormalizedConfigYAML failed: %v", err)
	}
	if strings.Contains(string(redacted), "T00:00:00Z") {
		t.Fatalf("redacted YAML rewrote unquoted date as RFC3339 timestamp:\n%s", string(redacted))
	}
}
