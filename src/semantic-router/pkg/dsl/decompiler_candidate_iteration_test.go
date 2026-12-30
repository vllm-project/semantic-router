package dsl

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// The MODEL line may be left out only when compiling the iteration alone
// rebuilds the same modelRefs.
func TestDecompileKeepsModelRefsOfCandidateIteration(t *testing.T) {
	const body = `        modelRefs: [%s]
        candidateIterations:
          - {variable: candidate, source: models, models: [%s], outputs: [{type: model, value: candidate}]}
%s`
	for name, tc := range map[string]struct {
		refs, iteration, rest string
		omitsModel            bool
	}{
		"same settings": {
			refs:       "{model: model-a, lora_name: adapter-a, use_reasoning: true, reasoning_mode: enabled, reasoning_effort: low, reasoning_description: Think., weight: 0.5}, {model: model-b, use_reasoning: false}",
			iteration:  "{model: model-a, lora_name: adapter-a, use_reasoning: true, reasoning_mode: enabled, reasoning_effort: low, reasoning_description: Think., weight: 0.5}, {model: model-b, use_reasoning: false}",
			omitsModel: true,
		},
		"use_reasoning omitted in both": {
			refs:       "{model: model-a}, {model: model-b}",
			iteration:  "{model: model-a}, {model: model-b}",
			omitsModel: true,
		},
		"use_reasoning false and omitted": {
			refs:       "{model: model-a, use_reasoning: false}",
			iteration:  "{model: model-a}",
			omitsModel: true,
		},
		"weight zero and omitted": {
			refs:       "{model: model-a, weight: 0}",
			iteration:  "{model: model-a}",
			omitsModel: true,
		},
		"weight": {
			refs:      "{model: model-a, use_reasoning: false, weight: 0.5}",
			iteration: "{model: model-a, use_reasoning: false, weight: 2}",
		},
		"weight only in the iteration": {
			refs:      "{model: model-a}",
			iteration: "{model: model-a, weight: 2}",
		},
		"use_reasoning": {
			refs:      "{model: model-a, use_reasoning: false}",
			iteration: "{model: model-a, use_reasoning: true}",
		},
		"use_reasoning only in the modelRef": {
			refs:      "{model: model-a, use_reasoning: true}",
			iteration: "{model: model-a}",
		},
		"use_reasoning only in the iteration": {
			refs:      "{model: model-a}",
			iteration: "{model: model-a, use_reasoning: true}",
		},
		"reasoning_effort": {
			refs:      "{model: model-a, use_reasoning: true, reasoning_effort: low}",
			iteration: "{model: model-a, use_reasoning: true, reasoning_effort: high}",
		},
		"reasoning_mode": {
			refs:      "{model: model-a, use_reasoning: true, reasoning_mode: enabled}",
			iteration: "{model: model-a, use_reasoning: true}",
		},
		"lora_name": {
			refs:      "{model: model-a, lora_name: adapter-a}",
			iteration: "{model: model-a, lora_name: adapter-a, weight: 2}",
		},
		"last of several models": {
			refs:      "{model: model-a, weight: 1}, {model: model-b, weight: 1}, {model: model-c, weight: 1}",
			iteration: "{model: model-a, weight: 1}, {model: model-b, weight: 1}, {model: model-c, weight: 3}",
		},
		"order": {
			refs:      "{model: model-a, weight: 1}, {model: model-b, weight: 2}",
			iteration: "{model: model-b, weight: 2}, {model: model-a, weight: 1}",
		},
		"shorter iteration": {
			refs:      "{model: model-a, weight: 1}, {model: model-b, weight: 2}",
			iteration: "{model: model-a, weight: 3}",
		},
		// The compiler takes a model of the iteration once, so the iteration
		// alone would drop the second reference.
		"one model at two efforts": {
			refs:      "{model: model-a, use_reasoning: true, reasoning_effort: low}, {model: model-a, use_reasoning: true, reasoning_effort: high}",
			iteration: "{model: model-a, use_reasoning: true, reasoning_effort: low}, {model: model-a, use_reasoning: true, reasoning_effort: high}",
		},
		"rung": {
			refs:      "{model: model-a, rung: 1}, {model: model-b, rung: 2}",
			iteration: "{model: model-a}, {model: model-b}",
			rest:      "        retention: {move: up}",
		},
		"rungs of one model": {
			refs:      "{model: model-a, use_reasoning: true, reasoning_effort: low, rung: 1}, {model: model-a, use_reasoning: true, reasoning_effort: high, rung: 2}",
			iteration: "{model: model-a, use_reasoning: true, reasoning_effort: low}, {model: model-a, use_reasoning: true, reasoning_effort: high}",
			rest:      "        retention: {move: up}",
		},
	} {
		t.Run(name, func(t *testing.T) {
			base := strings.ReplaceAll(string(reasoningDescriptionConfig(fmt.Sprintf(body, tc.refs, tc.iteration, tc.rest))),
				"backend_refs:", "reasoning: {family: deepseek}\n      loras: [{name: adapter-a}]\n      backend_refs:")
			first := roundTripCanonicalYAML(t, []byte(base))
			second := roundTripCanonicalYAML(t, first.merged)
			routing := func(cfg *config.RouterConfig) []any {
				decision := answerDecision(t, cfg)
				return []any{decision.ModelRefs, decision.CandidateIterations, decision.Retention}
			}
			for trip, rt := range map[string]canonicalDSLRoundTrip{"first": first, "second": second} {
				if diff := cmp.Diff(routing(first.original), routing(rt.deployed)); diff != "" {
					t.Errorf("route changed in the %s round trip (-original +round-tripped):\n%s\nexported DSL:\n%s", trip, diff, rt.dsl)
				}
			}
			if omits := !strings.Contains(first.dsl, `  MODEL "`); omits != tc.omitsModel {
				t.Errorf("exported DSL omits the MODEL line = %t, want %t:\n%s", omits, tc.omitsModel, first.dsl)
			}
		})
	}
}

// Listing a model in an iteration must not change what a round trip keeps of
// its modelRef's settings. A field added to config.ModelRef is covered without
// a change here, unless its type needs a value below.
func TestCandidateIterationPreservesEveryModelRefSetting(t *testing.T) {
	value := func(t *testing.T, field reflect.StructField) reflect.Value {
		enabled := true
		for _, v := range []any{"value", 2, 0.5, &enabled} {
			if reflect.TypeOf(v) == field.Type {
				return reflect.ValueOf(v)
			}
		}
		t.Fatalf("add a value of type %s for config.ModelRef.%s", field.Type, field.Name)
		return reflect.Value{}
	}
	roundTrip := func(t *testing.T, ref config.ModelRef, iterations ...config.CandidateIterationConfig) []config.ModelRef {
		t.Helper()
		cfg := &config.RouterConfig{}
		cfg.Decisions = []config.Decision{{Name: "answer", ModelRefs: []config.ModelRef{ref}, CandidateIterations: iterations}}
		source, err := Decompile(cfg)
		if err != nil {
			t.Fatalf("Decompile: %v", err)
		}
		compiled, errs := Compile(source)
		if len(errs) > 0 {
			t.Fatalf("exported DSL does not compile: %v\n%s", errs, source)
		}
		return compiled.Decisions[0].ModelRefs
	}

	for _, field := range reflect.VisibleFields(reflect.TypeOf(config.ModelRef{})) {
		// The model and its adapter say which modelRef it is; the others are its settings.
		if field.Anonymous || field.Name == "Model" || field.Name == "LoRAName" {
			continue
		}
		t.Run(field.Name, func(t *testing.T) {
			plain := config.ModelRef{Model: "model-a"}
			set := plain
			reflect.ValueOf(&set).Elem().FieldByIndex(field.Index).Set(value(t, field))
			for name, tc := range map[string]struct{ ref, candidate config.ModelRef }{
				"only in the modelRef":  {ref: set, candidate: plain},
				"only in the iteration": {ref: plain, candidate: set},
				"in both":               {ref: set, candidate: set},
			} {
				iteration := config.CandidateIterationConfig{
					Variable: "candidate",
					Source:   "models",
					Models:   []config.ModelRef{tc.candidate},
					Outputs:  []config.CandidateIterationOutputConfig{{Type: "model", Value: "candidate"}},
				}
				if diff := cmp.Diff(roundTrip(t, tc.ref), roundTrip(t, tc.ref, iteration)); diff != "" {
					t.Errorf("%s: the iteration changed the round trip (-without +with):\n%s", name, diff)
				}
			}
		})
	}
}

// Formatting writes the rungs that a FOR list gives the route's ladder, which
// the iteration itself cannot hold.
func TestFormatKeepsRungsOfCandidateIteration(t *testing.T) {
	source := `ROUTE answer {
  PRIORITY 1
  FOR candidate IN ["model-a" (rung = 1), "model-b" (rung = 2)] {
    MODEL candidate
  }
  RETENTION { move: up }
}`
	formatted, err := Format(source)
	if err != nil {
		t.Fatalf("Format: %v", err)
	}
	refs := func(source string) []config.ModelRef {
		cfg, errs := Compile(source)
		if len(errs) > 0 {
			t.Fatalf("Compile: %v\n%s", errs, source)
		}
		return cfg.Decisions[0].ModelRefs
	}
	if diff := cmp.Diff(refs(source), refs(formatted)); diff != "" {
		t.Fatalf("Format changed the route's modelRefs (-source +formatted):\n%s\nformatted DSL:\n%s", diff, formatted)
	}
}
