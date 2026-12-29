package config

import (
	"strings"
	"testing"
)

const domainModelScoresTestYAML = `
version: v0.5
listeners: []
providers:
  defaults:
    model: small
  models:
    - name: small
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
      loras:
        - name: sql-expert
    - name: large
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
    - name: medium
      backend_refs:
        - endpoint: 127.0.0.1:8002
          provider: vllm
recipes:
  - name: default
    signals:
      domains:
        - name: business
          model_scores:
            - model: small
              score: 0.2
            - model: SCORE_MODEL
              score: 1.0
    decisions:
      - name: business_route
        rules:
          operator: OR
          conditions:
            - type: domain
              name: business
        algorithm:
          type: static
        modelRefs:
          - model: small
            use_reasoning: false
          - model: large
            use_reasoning: false
`

func TestDomainModelScoresRejectUnknownModel(t *testing.T) {
	_, err := ParseYAMLBytes([]byte(strings.Replace(domainModelScoresTestYAML, "SCORE_MODEL", "lareg", 1)))
	if err == nil {
		t.Fatal("expected model_scores naming an undeclared model to be rejected")
	}
	want := `recipes[default].signals.domains[business].model_scores references unknown model "lareg"`
	if !strings.Contains(err.Error(), want) {
		t.Fatalf("error = %v, want %q", err, want)
	}
}

func TestDomainModelScoresAcceptDeclaredModelsAndLoRAs(t *testing.T) {
	for _, model := range []string{"large", "medium", "sql-expert"} {
		t.Run(model, func(t *testing.T) {
			if _, err := ParseYAMLBytes([]byte(strings.Replace(domainModelScoresTestYAML, "SCORE_MODEL", model, 1))); err != nil {
				t.Fatalf("model_scores for declared model %q should be accepted: %v", model, err)
			}
		})
	}
}

func TestRoutingFragmentSkipsDomainModelScoreModelCheck(t *testing.T) {
	fragment := []byte(`recipes:
  - name: default
    signals:
      domains:
        - name: business
          model_scores:
            - model: not-declared-here
              score: 1.0
`)
	if _, err := ParseRoutingYAMLBytes(fragment); err != nil {
		t.Fatalf("a routing-only fragment declares no models and should skip the reference check: %v", err)
	}
}
