package dsl

import (
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestParseTopLevelModelCatalog(t *testing.T) {
	input := `
MODEL "math-small" {
  param_size: "3b"
  capabilities: ["math", "chat"]
  tags: ["local", "fast"]
}

ROUTE math_route {
  PRIORITY 10
  MODEL "math-small"
}`

	prog, errs := Parse(input)
	if len(errs) > 0 {
		t.Fatalf("parse errors: %v", errs)
	}
	if len(prog.Models) != 1 {
		t.Fatalf("expected 1 top-level model, got %d", len(prog.Models))
	}
	if prog.Models[0].Name != "math-small" {
		t.Fatalf("unexpected model name %q", prog.Models[0].Name)
	}
}

func TestCompileTopLevelModelCatalog(t *testing.T) {
	input := `
MODEL "math-small" {
  param_size: "3b"
  description: "Math focused local model"
  capabilities: ["math", "chat"]
  loras: [
    { name: "math-adapter", description: "Improves symbolic math responses" },
  ]
  tags: ["local", "fast"]
  modalities: { input: ["text"], output: ["text"] }
}

ROUTE math_route {
  PRIORITY 10
  MODEL "math-small"(lora = "math-adapter")
}`

	cfg, errs := Compile(input)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}

	params, ok := cfg.ModelConfig["math-small"]
	if !ok {
		t.Fatal("expected compiled model catalog entry")
	}
	assertCompiledTopLevelModelCatalog(t, params)
}

func assertCompiledTopLevelModelCatalog(t *testing.T, params config.ModelParams) {
	t.Helper()
	assertStringField(t, "reasoning family", "", params.ReasoningFamily)
	assertStringField(t, "param_size", "3b", params.ParamSize)
	assertStringField(t, "description", "Math focused local model", params.Description)
	assertLeadingStringSlice(t, "modalities.output", params.Modalities.Output, 1, "text")
	assertLeadingStringSlice(t, "capabilities", params.Capabilities, 2, "math")
	assertLeadingStringSlice(t, "tags", params.Tags, 2, "local")
	if len(params.LoRAs) != 1 || params.LoRAs[0].Name != "math-adapter" {
		t.Fatalf("loras = %#v", params.LoRAs)
	}
}

func assertStringField(t *testing.T, name, want, got string) {
	t.Helper()
	if got != want {
		t.Fatalf("%s = %q", name, got)
	}
}

func assertLeadingStringSlice(
	t *testing.T,
	name string,
	values []string,
	wantLen int,
	wantFirst string,
) {
	t.Helper()
	if len(values) != wantLen || values[0] != wantFirst {
		t.Fatalf("%s = %#v", name, values)
	}
}

func TestEmitRoutingYAMLFromConfig(t *testing.T) {
	input := `
SIGNAL domain math { description: "math" }

MODEL "math-small" {
  param_size: "3b"
  capabilities: ["math", "chat"]
  loras: [
    { name: "math-adapter", description: "Improves symbolic math responses" },
  ]
  tags: ["local", "fast"]
}

ROUTE math_route {
  PRIORITY 10
  WHEN domain("math")
  MODEL "math-small"(lora = "math-adapter")
}`

	cfg, errs := Compile(input)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}

	yamlBytes, err := EmitRoutingYAMLFromConfig(cfg)
	if err != nil {
		t.Fatalf("EmitRoutingYAMLFromConfig error: %v", err)
	}

	yamlText := string(yamlBytes)
	if !strings.Contains(yamlText, "recipes:") {
		t.Fatalf("expected routing fragment, got:\n%s", yamlText)
	}
	if strings.Contains(yamlText, "backend_refs:") || strings.Contains(yamlText, "global:") {
		t.Fatalf("routing fragment leaked static config:\n%s", yamlText)
	}

	var doc struct {
		Providers struct {
			Models []config.CanonicalProviderModel `yaml:"models"`
		} `yaml:"providers"`
		Recipes []config.CanonicalRecipe `yaml:"recipes"`
	}
	if err := yaml.Unmarshal(yamlBytes, &doc); err != nil {
		t.Fatalf("unmarshal routing fragment: %v", err)
	}
	if len(doc.Providers.Models) != 1 {
		t.Fatalf("expected 1 model with facts, got %d", len(doc.Providers.Models))
	}
	if doc.Providers.Models[0].Name != "math-small" {
		t.Fatalf("model = %q", doc.Providers.Models[0].Name)
	}
	if len(doc.Providers.Models[0].LoRAs) != 1 || doc.Providers.Models[0].LoRAs[0].Name != "math-adapter" {
		t.Fatalf("model loras = %#v", doc.Providers.Models[0].LoRAs)
	}
	if doc.Recipes[0].Decisions[0].ModelRefs[0].LoRAName != "math-adapter" {
		t.Fatalf("decision lora_name = %q", doc.Recipes[0].Decisions[0].ModelRefs[0].LoRAName)
	}
}

func TestDecompileDigitLeadingModelCard(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
providers:
  models:
    - name: 01-ai/yi-34b
      param_size: 34b
recipes:
  - name: default
    decisions:
      - name: serve
        modelRefs: [{model: 01-ai/yi-34b}]
`))
	if err != nil {
		t.Fatal(err)
	}
	text, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, `MODEL "01-ai/yi-34b" {`) {
		t.Errorf("expected a quoted MODEL declaration:\n%s", text)
	}
	compiled, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	card, ok := compiled.ModelConfig["01-ai/yi-34b"]
	if !ok {
		t.Fatalf("model card missing after round trip: %v", compiled.ModelConfig)
	}
	assertStringField(t, "param_size", "34b", card.ParamSize)
}

func TestDecompileDigitLeadingDecisionName(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
providers:
  models:
    - name: small
recipes:
  - name: default
    decisions:
      - name: 2fa_route
        modelRefs: [{model: small}]
`))
	if err != nil {
		t.Fatal(err)
	}
	text, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, `ROUTE "2fa_route" {`) {
		t.Errorf("expected a quoted ROUTE declaration:\n%s", text)
	}
	compiled, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	if len(compiled.Decisions) != 1 || compiled.Decisions[0].Name != "2fa_route" {
		t.Fatalf("unexpected decisions after round trip: %#v", compiled.Decisions)
	}
}

func TestDecompileRoutingIgnoresStaticCanonicalSections(t *testing.T) {
	configYAML := `
version: v0.5
listeners:
  - name: main
    address: 0.0.0.0
    port: 8080
providers:
  defaults:
    model: math-small
    reasoning_effort: medium
  models:
    - name: math-small
      reasoning:
        family: gpt
      provider_model_id: qwen/qwen3
      backend_refs:
        - name: local
          provider: vllm
          endpoint: http://localhost:8000/v1
          protocol: http
          auth: {api_key_env: OPENAI_API_KEY}
      param_size: 3b
      capabilities: [math, chat]
      loras:
        - name: math-adapter
          description: Improves symbolic math responses
      tags: [local, fast]
recipes:
  - name: default
    signals:
      domains:
        - name: math
          description: math
    decisions:
      - name: math_route
        priority: 10
        rules:
          operator: AND
          conditions:
            - type: domain
              name: math
        modelRefs:
          - model: math-small
            lora_name: math-adapter
global:
  router:
    strategy: priority
`

	cfg, err := config.ParseYAMLBytes([]byte(configYAML))
	if err != nil {
		t.Fatalf("ParseYAMLBytes error: %v", err)
	}

	dslText, err := DecompileRouting(cfg)
	if err != nil {
		t.Fatalf("DecompileRouting error: %v", err)
	}

	if !strings.Contains(dslText, `MODEL math-small`) {
		t.Fatalf("expected routing model catalog in DSL:\n%s", dslText)
	}
	if !strings.Contains(dslText, `lora = "math-adapter"`) {
		t.Fatalf("expected LoRA reference to survive decompile:\n%s", dslText)
	}
	if !strings.Contains(dslText, `name: "math-adapter"`) {
		t.Fatalf("expected LoRA catalog to survive decompile:\n%s", dslText)
	}
	if strings.Contains(dslText, "BACKEND ") || strings.Contains(dslText, "GLOBAL {") {
		t.Fatalf("routing-only decompile leaked static sections:\n%s", dslText)
	}
}

func TestValidateRouteLoRAAgainstModelCatalog(t *testing.T) {
	input := `
MODEL "math-small" {
  loras: [
    { name: "math-adapter" },
  ]
}

ROUTE math_route {
  PRIORITY 10
  MODEL "math-small"(lora = "missing-adapter")
}`

	diags, errs := Validate(input)
	if len(errs) > 0 {
		t.Fatalf("unexpected parse errors: %v", errs)
	}

	for _, diag := range diags {
		if strings.Contains(diag.Message, `LoRA "missing-adapter" is not declared for model "math-small"`) {
			return
		}
	}

	t.Fatalf("expected missing LoRA diagnostic, got %#v", diags)
}

// A catalog-backed provider model's facts stay on its own entry: the merge
// matches MODEL declarations to providers.models[] entries by name.
func TestCatalogBackedModelFactsRoundTripOnTheirEntry(t *testing.T) {
	base := []byte(`version: v0.5
providers:
  models:
    - name: frontier
      catalog: openai/gpt-5.4
      backend_refs:
        - name: primary
          provider: openai
      description: The frontier model.
recipes:
  - name: default
    decisions:
      - name: route
        priority: 1
        modelRefs: [{model: frontier, use_reasoning: false}]
`)
	original, err := config.ParseYAMLBytes(base)
	if err != nil {
		t.Fatal(err)
	}
	text, err := DecompileConfig(original)
	if err != nil {
		t.Fatal(err)
	}
	compiled, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatalf("%v\n%s", errs, text)
	}
	mergedBytes, err := MergeRoutingIntoBase(compiled, base)
	if err != nil {
		t.Fatal(err)
	}
	merged, err := config.ParseYAMLBytes(mergedBytes)
	if err != nil {
		t.Fatalf("the round-tripped config does not load: %v\n%s", err, mergedBytes)
	}
	if !reflect.DeepEqual(config.ModelCardsFromRouterConfig(merged), config.ModelCardsFromRouterConfig(original)) {
		t.Fatalf("model facts changed in the round trip:\n%s", mergedBytes)
	}
}
