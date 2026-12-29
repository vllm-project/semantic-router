package dsl

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// A modelRef that differs from its iteration model in any setting keeps its own.
func TestCandidateIterationKeepsModelRefSettings(t *testing.T) {
	const body = `        modelRefs: [%s]
        candidateIterations:
          - {variable: candidate, source: models, models: [%s], outputs: [{type: model, value: candidate}]}
%s`
	for name, tc := range map[string]struct{ refs, iteration, rest string }{
		"control: same settings": {
			refs:      "{model: model-a, use_reasoning: true, reasoning_mode: enabled, reasoning_effort: low, weight: 2}",
			iteration: "{model: model-a, use_reasoning: true, reasoning_mode: enabled, reasoning_effort: low, weight: 2}",
		},
		"weight": {
			refs:      "{model: model-a, use_reasoning: false, weight: 0.5}",
			iteration: "{model: model-a, use_reasoning: false, weight: 2}",
		},
		"use_reasoning": {
			refs:      "{model: model-a, use_reasoning: false}",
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
		"rung": {
			refs:      "{model: model-a, use_reasoning: false, rung: 1}, {model: model-b, use_reasoning: false, rung: 2}",
			iteration: "{model: model-a, use_reasoning: false}, {model: model-b, use_reasoning: false}",
			rest:      "        retention: {move: up}",
		},
	} {
		t.Run(name, func(t *testing.T) {
			base := string(reasoningDescriptionConfig(fmt.Sprintf(body, tc.refs, tc.iteration, tc.rest)))
			base = strings.ReplaceAll(base, "backend_refs:", "reasoning: {family: deepseek}\n      backend_refs:")
			rt := roundTripCanonicalYAML(t, []byte(base))
			if diff := cmp.Diff(answerDecision(t, rt.original).ModelRefs, answerDecision(t, rt.deployed).ModelRefs); diff != "" {
				t.Fatalf("modelRefs changed in the round trip (-original +round-tripped):\n%s\nexported DSL:\n%s", diff, rt.dsl)
			}
		})
	}
}
