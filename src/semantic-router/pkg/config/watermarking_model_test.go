package config

import (
	"testing"

	"gopkg.in/yaml.v3"
)

const watermarkingModelDocument = `
version: v0.5
providers:
  models:
    - name: marked-model
      provider_model_id: marked-model
      api_format: chat_completions
      watermarking: true
      backend_refs:
        - name: marked-backend
          endpoint: 127.0.0.1:18001
          protocol: http
          provider: vllm
    - name: plain-model
      provider_model_id: plain-model
      api_format: chat_completions
      backend_refs:
        - name: plain-backend
          endpoint: 127.0.0.1:18002
          protocol: http
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: chat
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: marked-model
          - model: plain-model
`

// A vLLM model whose backends accept the watermarking request field declares
// it; the declaration reaches the runtime model, survives export, and never
// marks the model's capabilities as declared.
func TestModelWatermarkingDeclarationReachesRuntimeAndExport(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(watermarkingModelDocument))
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.ModelConfig["marked-model"].Watermarking {
		t.Fatal("marked-model must declare watermarking")
	}
	if cfg.ModelConfig["plain-model"].Watermarking {
		t.Fatal("plain-model must not declare watermarking")
	}
	if got := cfg.ModelConfig["marked-model"].Capabilities; len(got) != 0 {
		t.Fatalf("watermarking must not declare capabilities, got %v", got)
	}

	exported := CanonicalConfigFromRouterConfig(cfg)
	seen := 0
	for _, model := range exported.Providers.Models {
		switch model.Name {
		case "marked-model":
			seen++
			if !model.Watermarking {
				t.Fatal("exported marked-model lost watermarking")
			}
		case "plain-model":
			seen++
			if model.Watermarking {
				t.Fatal("exported plain-model gained watermarking")
			}
		}
	}
	if seen != 2 {
		t.Fatalf("exported %d of the 2 models", seen)
	}
	body, err := yaml.Marshal(exported)
	if err != nil {
		t.Fatal(err)
	}
	reparsed, err := ParseYAMLBytes(body)
	if err != nil {
		t.Fatalf("exported config must load again: %v\n%s", err, body)
	}
	if !reparsed.ModelConfig["marked-model"].Watermarking || reparsed.ModelConfig["plain-model"].Watermarking {
		t.Fatal("watermarking must round-trip through export")
	}
}
