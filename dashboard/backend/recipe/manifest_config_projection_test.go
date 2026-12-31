package recipe

import "testing"

func TestProjectConfigWeightedTargetsDefaultAndModels(t *testing.T) {
	yamlDoc := `
entrypoints:
  - model_names: ["vllm-sr/auto"]
    default: true
    targets:
      - recipe: rsi
        weight: 90
      - recipe: rsi~canary
        weight: 10
recipes:
  - name: rsi
    decisions:
      - name: base
  - name: rsi~canary
    decisions:
      - name: cand
`
	proj, err := projectConfig([]byte(yamlDoc))
	if err != nil {
		t.Fatalf("projectConfig weighted targets: %v", err)
	}
	if len(proj.defaultModels) != 1 || proj.defaultModels[0] != "vllm-sr/auto" {
		t.Fatalf("defaultModels = %v, want [vllm-sr/auto]", proj.defaultModels)
	}
	for _, name := range []string{"rsi", "rsi~canary"} {
		model, err := proj.requestModelFor(name)
		if err != nil || model != "vllm-sr/auto" {
			t.Fatalf("requestModelFor(%q) = %q, %v; want vllm-sr/auto", name, model, err)
		}
	}
}
