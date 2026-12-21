package config

import (
	"strings"
	"testing"
)

func retentionTestBool(v bool) *bool { return &v }
func retentionTestInt(v int) *int    { return &v }

func TestValidateDecisionRetentionContracts(t *testing.T) {
	decisionWith := func(retention *DecisionRetention) *RouterConfig {
		return &RouterConfig{IntelligentRouting: IntelligentRouting{Decisions: []Decision{{Name: "r", Retention: retention}}}}
	}
	cases := []struct {
		name    string
		cfg     *RouterConfig
		wantErr string
	}{
		{
			name: "every field",
			cfg: decisionWith(&DecisionRetention{
				Drop:                  retentionTestBool(false),
				TTLTurns:              retentionTestInt(2),
				KeepCurrentModel:      retentionTestBool(true),
				PreferPrefixRetention: retentionTestBool(true),
			}),
		},
		{name: "no retention", cfg: decisionWith(nil)},
		{name: "negative ttl", cfg: decisionWith(&DecisionRetention{TTLTurns: retentionTestInt(-1)}), wantErr: "decision 'r' retention: ttl_turns must be >= 0"},
		{
			name:    "drop ttl conflict",
			cfg:     decisionWith(&DecisionRetention{Drop: retentionTestBool(true), TTLTurns: retentionTestInt(3)}),
			wantErr: "drop=true conflicts with ttl_turns",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateDecisionRetentionContracts(tc.cfg)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

// retention.move moves along the rungs of a decision's modelRefs: a known
// move, rungs only where a move reads them, each model once, and two rungs
// or more to move up or down.
func TestValidateDecisionLadders(t *testing.T) {
	ladder := []ModelRef{{Model: "small"}, {Model: "mid-a", Rung: 1}, {Model: "mid-b", Rung: 1}, {Model: "top", Rung: 2}}
	with := func(edit func(*Decision)) *RouterConfig {
		decision := Decision{Name: "r", ModelRefs: append([]ModelRef(nil), ladder...), Retention: &DecisionRetention{Move: RetentionMoveUp}}
		edit(&decision)
		return &RouterConfig{IntelligentRouting: IntelligentRouting{Decisions: []Decision{decision}}}
	}
	cases := []struct {
		name    string
		cfg     *RouterConfig
		wantErr string
	}{
		{name: "a ladder that moves up", cfg: with(func(*Decision) {})},
		{name: "keep on one rung", cfg: with(func(d *Decision) {
			d.ModelRefs, d.Retention.Move = []ModelRef{{Model: "small"}, {Model: "other"}}, RetentionMoveKeep
		})},
		{name: "an unknown move", cfg: with(func(d *Decision) { d.Retention.Move = "sideways" }), wantErr: `move must be up, down, keep or next_model, got "sideways"`},
		{name: "a rung without a move", cfg: with(func(d *Decision) { d.Retention = nil }), wantErr: `modelRefs[1].rung places "mid-a" on the ladder retention.move moves along`},
		{name: "a negative rung", cfg: with(func(d *Decision) { d.ModelRefs[0].Rung = -1 }), wantErr: "modelRefs[0].rung must be >= 0"},
		{name: "move with keep_current_model", cfg: with(func(d *Decision) { d.Retention.KeepCurrentModel = retentionTestBool(true) }), wantErr: "use move: keep"},
		{name: "move without models", cfg: with(func(d *Decision) { d.ModelRefs = nil }), wantErr: "list them with their rungs"},
		{name: "move with an algorithm", cfg: with(func(d *Decision) { d.Algorithm = &AlgorithmConfig{Type: "static"} }), wantErr: "drop algorithm"},
		{name: "move with a route action", cfg: with(func(d *Decision) {
			d.Action = &DecisionAction{Type: DecisionActionRoute, Destination: "small"}
		}), wantErr: "answers without one"},
		{name: "a model twice on the ladder", cfg: with(func(d *Decision) { d.ModelRefs[3].Model = "mid-a" }), wantErr: `"mid-a" is on the ladder already, as modelRefs[1]`},
		{name: "one model at two efforts", cfg: with(func(d *Decision) {
			d.ModelRefs[3] = ModelRef{Model: "mid-a", Rung: 2, ModelReasoningControl: ModelReasoningControl{ReasoningEffort: "high"}}
		})},
		{name: "up along one rung", cfg: with(func(d *Decision) {
			for index := range d.ModelRefs {
				d.ModelRefs[index].Rung = 0
			}
		}), wantErr: "move: up needs a ladder of two rungs or more"},
		{name: "next_model along a ladder", cfg: with(func(d *Decision) { d.Retention.Move = RetentionMoveNextModel })},
		{name: "next_model along one model's efforts loads, and never moves", cfg: with(func(d *Decision) {
			d.Retention.Move = RetentionMoveNextModel
			d.ModelRefs = []ModelRef{
				{Model: "mid-a", ModelReasoningControl: ModelReasoningControl{ReasoningEffort: "medium"}},
				{Model: "mid-a", Rung: 1, ModelReasoningControl: ModelReasoningControl{ReasoningEffort: "high"}},
			}
		})},
		{name: "a rung in a candidate iteration", cfg: with(func(d *Decision) {
			d.CandidateIterations = []CandidateIterationConfig{{Variable: "m", Models: []ModelRef{{Model: "small", Rung: 1}}}}
		}), wantErr: `candidateIterations: rung places a model on the decision's modelRefs ladder; drop it from "small"`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateDecisionRetentionContracts(tc.cfg)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}
