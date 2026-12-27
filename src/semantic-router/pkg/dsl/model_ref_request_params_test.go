package dsl

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestModelRefRequestParamsSurvivesDSLRoundTrip(t *testing.T) {
	rt := roundTripCanonicalYAML(t, reasoningDescriptionConfig(`        modelRefs:
          - model: model-a
            use_reasoning: true
            reasoning_effort: high
            request_params:
              blocked_params: [min_p, logit_bias]
              default_max_tokens: auto
              max_tokens_limit: 8192
              temperature: 1.0
              top_p: 0.95
              top_k: 64
          - model: model-b
            use_reasoning: false
            request_params:
              blocked_params: []
              default_max_tokens: 2048
              temperature: 0.7
              top_p: 0.8
              top_k: 20
              min_p: 0.05
              repetition_penalty: 1.05
              frequency_penalty: 0.1
              presence_penalty: 1.5
        plugins:
          - type: request_params
            configuration:
              blocked_params: [min_p]
              max_n: 1
              temperature: 0.5`))

	if !strings.Contains(rt.dsl, `request_params = {`) {
		t.Fatalf("expected inline request_params in exported DSL:\n%s", rt.dsl)
	}
	if !strings.Contains(rt.dsl, `blocked_params: []`) {
		t.Fatalf("expected explicit empty blocked_params: [] in exported DSL:\n%s", rt.dsl)
	}
	if !strings.Contains(rt.dsl, `default_max_tokens: "auto"`) {
		t.Fatalf("expected default_max_tokens: \"auto\" in exported DSL:\n%s", rt.dsl)
	}

	prog, errs := Parse(rt.dsl)
	if len(errs) > 0 {
		t.Fatalf("parse exported DSL: %v", errs)
	}
	astJSON, err := json.Marshal(ProgramToJSON(prog).Routes[0].Models[0])
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(astJSON), `"requestParams":`) {
		t.Errorf("AST JSON model ref is missing requestParams: %s", astJSON)
	}

	original := answerDecision(t, rt.original)
	deployed := answerDecision(t, rt.deployed)
	if deployed.ModelRefs[1].RequestParams == nil || deployed.ModelRefs[1].RequestParams.BlockedParams == nil || len(deployed.ModelRefs[1].RequestParams.BlockedParams) != 0 {
		t.Fatalf("expected model-b BlockedParams to preserve non-nil empty slice after DSL round trip, got %+v", deployed.ModelRefs[1].RequestParams)
	}
	if eff := deployed.EffectiveRequestParams(&deployed.ModelRefs[1]); len(eff.BlockedParams) != 0 {
		t.Fatalf("expected model-b effective BlockedParams to remain cleared after DSL round trip, got %v", eff.BlockedParams)
	}
	if diff := cmp.Diff(original.ModelRefs, deployed.ModelRefs); diff != "" {
		t.Fatalf("modelRefs changed in DSL round trip (-original +deployed):\n%s\nDSL:\n%s", diff, rt.dsl)
	}
	if diff := cmp.Diff(original.GetRequestParamsConfig(), deployed.GetRequestParamsConfig()); diff != "" {
		t.Fatalf("decision request_params changed in DSL round trip (-original +deployed):\n%s", diff)
	}
}

func TestDSLValidatorChecksRequestParamsBoundsAndIterationScope(t *testing.T) {
	invalidSamplingDSL := `
MODEL "model-a" { param_size: "7b" }

ROUTE bad_sampling {
  PRIORITY 1
  MODEL "model-a" (request_params = { temperature: 3.5 })
}
`
	diags, parseErrs := Validate(invalidSamplingDSL)
	if len(parseErrs) > 0 {
		t.Fatalf("unexpected parse errors: %v", parseErrs)
	}
	foundConstraint := false
	for _, d := range diags {
		if d.Level == DiagConstraint && strings.Contains(d.Message, "temperature") {
			foundConstraint = true
		}
	}
	if !foundConstraint {
		t.Fatalf("expected temperature constraint diagnostic, got: %+v", diags)
	}

	invalidPluginDSL := `
MODEL "model-a" { param_size: "7b" }

PLUGIN bad_rp request_params {
  top_p: 1.5
}

ROUTE r1 {
  PRIORITY 1
  MODEL "model-a"
  PLUGIN bad_rp
}
`
	diags, parseErrs = Validate(invalidPluginDSL)
	if len(parseErrs) > 0 {
		t.Fatalf("unexpected parse errors: %v", parseErrs)
	}
	foundPluginConstraint := false
	for _, d := range diags {
		if d.Level == DiagConstraint && strings.Contains(d.Message, "top_p") {
			foundPluginConstraint = true
		}
	}
	if !foundPluginConstraint {
		t.Fatalf("expected top_p plugin constraint diagnostic, got: %+v", diags)
	}

	invalidForDSL := `
MODEL "model-a" { param_size: "7b" }

ROUTE bad_for {
  PRIORITY 1
  FOR candidate IN ["model-a" (request_params = { temperature: 0.5 })] {
  }
}
`
	diags, parseErrs = Validate(invalidForDSL)
	if len(parseErrs) > 0 {
		t.Fatalf("unexpected parse errors: %v", parseErrs)
	}
	foundForConstraint := false
	for _, d := range diags {
		if d.Level == DiagConstraint && strings.Contains(d.Message, "cannot declare request_params") {
			foundForConstraint = true
		}
	}
	if !foundForConstraint {
		t.Fatalf("expected FOR candidate request_params constraint diagnostic, got: %+v", diags)
	}
}

func TestCandidateIterationPreservesExplicitModelLineWhenRequestParamsPresent(t *testing.T) {
	rt := roundTripCanonicalYAML(t, reasoningDescriptionConfig(`        candidateIterations:
          - variable: candidate
            source: models
            models:
              - model: model-a
              - model: model-b
        modelRefs:
          - model: model-a
            request_params:
              temperature: 1.0
          - model: model-b
            request_params:
              temperature: 0.2`))
	if !strings.Contains(rt.dsl, `FOR candidate IN ["model-a", "model-b"]`) {
		t.Fatalf("expected FOR candidate iteration in DSL:\n%s", rt.dsl)
	}
	if !strings.Contains(rt.dsl, `MODEL "model-a"`) || !strings.Contains(rt.dsl, `request_params = { temperature: 1 }`) {
		t.Fatalf("expected explicit MODEL line preserved for modelRef.request_params:\n%s", rt.dsl)
	}
	if diff := cmp.Diff(answerDecision(t, rt.original).ModelRefs, answerDecision(t, rt.deployed).ModelRefs); diff != "" {
		t.Fatalf("modelRefs changed after round trip:\n%s", diff)
	}
}
