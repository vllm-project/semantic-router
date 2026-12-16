package dsl

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// reasoningDescriptionConfig is a canonical config whose default recipe holds
// one decision, "answer", with the given YAML body.
func reasoningDescriptionConfig(decisionBody string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  defaults:
    model: model-a
  models:
    - name: model-a
      backend_refs: [{name: fake-a, endpoint: 127.0.0.1:8000, protocol: http}]
    - name: model-b
      backend_refs: [{name: fake-b, endpoint: 127.0.0.1:8001, protocol: http}]
    - name: model-c
      backend_refs: [{name: fake-c, endpoint: 127.0.0.1:8002, protocol: http}]
    - name: model-d
      backend_refs: [{name: fake-d, endpoint: 127.0.0.1:8003, protocol: http}]
recipes:
  - name: default
    decisions:
      - name: answer
        priority: 1
%s
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`, decisionBody))
}

type canonicalDSLRoundTrip struct {
	original *config.RouterConfig
	dsl      string
	merged   []byte
	deployed *config.RouterConfig
}

// roundTripCanonicalYAML runs an unedited deploy through the DSL: decompile,
// compile, merge into the base, and load the result.
func roundTripCanonicalYAML(t *testing.T, base []byte) canonicalDSLRoundTrip {
	t.Helper()
	original, err := config.ParseYAMLBytes(base)
	if err != nil {
		t.Fatalf("fixture does not load: %v", err)
	}
	source, err := Decompile(original)
	if err != nil {
		t.Fatalf("Decompile: %v", err)
	}
	compiled, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("exported DSL does not compile: %v\n%s", errs, source)
	}
	merged, err := MergeRoutingIntoBase(compiled, base)
	if err != nil {
		t.Fatalf("MergeRoutingIntoBase: %v", err)
	}
	deployed, err := config.ParseYAMLBytes(merged)
	if err != nil {
		t.Fatalf("merged YAML does not load: %v\n%s", err, merged)
	}
	return canonicalDSLRoundTrip{original: original, dsl: source, merged: merged, deployed: deployed}
}

func answerDecision(t *testing.T, cfg *config.RouterConfig) config.Decision {
	t.Helper()
	recipe, ok := cfg.RecipeByName(config.DefaultRecipeName)
	if !ok || len(recipe.Profile.Decisions) != 1 {
		t.Fatalf("default recipe decisions: %+v", recipe)
	}
	return recipe.Profile.Decisions[0]
}

func TestModelRefReasoningDescriptionSurvivesDSLRoundTrip(t *testing.T) {
	const description = "Prefer fast, direct answers."
	rt := roundTripCanonicalYAML(t, reasoningDescriptionConfig(`        modelRefs:
          - model: model-a
            use_reasoning: false
            reasoning_description: Prefer fast, direct answers.`))
	original := answerDecision(t, rt.original).ModelRefs
	if len(original) != 1 || original[0].ReasoningDescription != description {
		t.Fatalf("fixture modelRefs = %+v, want one with reasoning_description %q", original, description)
	}

	if want := `MODEL "model-a" (reasoning = false, reasoning_description = "Prefer fast, direct answers.")`; !strings.Contains(rt.dsl, want) {
		t.Errorf("exported DSL is missing %s:\n%s", want, rt.dsl)
	}
	prog, errs := Parse(rt.dsl)
	if len(errs) > 0 {
		t.Fatalf("parse exported DSL: %v", errs)
	}
	ast, err := json.Marshal(ProgramToJSON(prog).Routes[0].Models[0])
	if err != nil {
		t.Fatal(err)
	}
	if want := `"reasoningDescription":"Prefer fast, direct answers."`; !strings.Contains(string(ast), want) {
		t.Errorf("AST JSON model ref is missing %s: %s", want, ast)
	}
	if diff := cmp.Diff(original, answerDecision(t, rt.deployed).ModelRefs); diff != "" {
		t.Fatalf("modelRefs changed in the round trip (-original +round-tripped):\n%s\nmerged YAML:\n%s", diff, rt.merged)
	}
}

func TestModelRefWithoutReasoningDescriptionStaysOmitted(t *testing.T) {
	for name, modelRefs := range map[string]string{
		"omitted": `        modelRefs:
          - model: model-a
            use_reasoning: false`,
		"empty": `        modelRefs:
          - model: model-a
            use_reasoning: false
            reasoning_description: ""`,
	} {
		t.Run(name, func(t *testing.T) {
			rt := roundTripCanonicalYAML(t, reasoningDescriptionConfig(modelRefs))
			if strings.Contains(rt.dsl, "reasoning_description") {
				t.Fatalf("exported DSL writes a reasoning_description the config does not have:\n%s", rt.dsl)
			}
			if strings.Contains(string(rt.merged), "reasoning_description") {
				t.Fatalf("merged YAML writes a reasoning_description the config does not have:\n%s", rt.merged)
			}
			refs := answerDecision(t, rt.deployed).ModelRefs
			if len(refs) != 1 || refs[0].Model != "model-a" || refs[0].UseReasoning == nil || *refs[0].UseReasoning || refs[0].ReasoningDescription != "" {
				t.Fatalf("modelRefs after the round trip = %+v, want model-a with use_reasoning false and no reasoning_description", refs)
			}
		})
	}
}

// Each modelRef keeps its own description, byte for byte, whatever the DSL
// string literal has to escape.
func TestModelRefReasoningDescriptionKeepsExactText(t *testing.T) {
	rt := roundTripCanonicalYAML(t, reasoningDescriptionConfig(`        modelRefs:
          - model: model-a
            use_reasoning: false
            reasoning_description: "Say \"hi\", then cite C:\\docs\\notes."
          - model: model-b
            use_reasoning: true
            reasoning_effort: high
            weight: 0.5
            reasoning_description: "Line one\nLine two\twith a tab"
          - model: model-c
            reasoning_description: "  日本語の説明 — café ✓  "
          - model: model-d
            use_reasoning: true`))
	original := answerDecision(t, rt.original).ModelRefs
	want := []string{`Say "hi", then cite C:\docs\notes.`, "Line one\nLine two\twith a tab", "  日本語の説明 — café ✓  ", ""}
	if len(original) != len(want) {
		t.Fatalf("fixture modelRefs = %+v", original)
	}
	for i := range want {
		if original[i].ReasoningDescription != want[i] {
			t.Fatalf("fixture modelRefs[%d] reasoning_description = %q, want %q", i, original[i].ReasoningDescription, want[i])
		}
	}
	if diff := cmp.Diff(original, answerDecision(t, rt.deployed).ModelRefs); diff != "" {
		t.Fatalf("modelRefs changed in the round trip (-original +round-tripped):\n%s\nexported DSL:\n%s", diff, rt.dsl)
	}
}

// A candidate iteration over explicit models also writes the decision's
// modelRefs, so its models carry their descriptions too, and a modelRef whose
// description differs from its iteration model's keeps its own.
func TestCandidateIterationReasoningDescriptionSurvivesDSLRoundTrip(t *testing.T) {
	for name, body := range map[string]string{
		"iteration covers modelRefs": `        modelRefs:
          - model: model-a
            reasoning_description: Draft quickly.
          - model: model-b
        candidateIterations:
          - variable: candidate
            source: models
            models:
              - model: model-a
                reasoning_description: Draft quickly.
              - model: model-b
            outputs:
              - type: model
                value: candidate`,
		"modelRef description differs": `        modelRefs:
          - model: model-a
            reasoning_description: Answer directly.
        candidateIterations:
          - variable: candidate
            source: models
            models:
              - model: model-a
                reasoning_description: Explore alternatives.
            outputs:
              - type: model
                value: candidate`,
	} {
		t.Run(name, func(t *testing.T) {
			rt := roundTripCanonicalYAML(t, reasoningDescriptionConfig(body))
			original, deployed := answerDecision(t, rt.original), answerDecision(t, rt.deployed)
			if original.ModelRefs[0].ReasoningDescription == "" {
				t.Fatalf("fixture modelRefs = %+v, want a reasoning_description", original.ModelRefs)
			}
			if diff := cmp.Diff(original.ModelRefs, deployed.ModelRefs); diff != "" {
				t.Fatalf("modelRefs changed in the round trip (-original +round-tripped):\n%s\nexported DSL:\n%s", diff, rt.dsl)
			}
			if diff := cmp.Diff(original.CandidateIterations, deployed.CandidateIterations); diff != "" {
				t.Fatalf("candidateIterations changed in the round trip (-original +round-tripped):\n%s\nexported DSL:\n%s", diff, rt.dsl)
			}
		})
	}
}
