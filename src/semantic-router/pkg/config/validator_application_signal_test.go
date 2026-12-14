package config

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/presets"
)

func TestApplicationRuleOnUnknownAndOnUnscannedTakeTheirValues(t *testing.T) {
	for name, tc := range map[string]struct {
		spec applicationRuleSpec
		want string
	}{
		"match":          {applicationRuleSpec{signalType: SignalTypeJailbreak, preset: presets.Jailbreak, onUnknown: "match"}, ""},
		"no_match":       {applicationRuleSpec{signalType: SignalTypePII, preset: presets.PII, onUnknown: "no_match"}, ""},
		"another value":  {applicationRuleSpec{signalType: SignalTypeJailbreak, preset: presets.Jailbreak, onUnknown: "fail_request"}, "on_unknown must be match or no_match"},
		"response stage": {applicationRuleSpec{signalType: SignalTypeJailbreak, preset: presets.Jailbreak, stage: presets.StageResponse, onUnknown: "match"}, "response_guard plugin's on_unknown"},
		"best effort":    {applicationRuleSpec{signalType: SignalTypePII, preset: presets.PII, onUnscanned: "best_effort"}, ""},
		"v0.4 allow":     {applicationRuleSpec{signalType: SignalTypeJailbreak, preset: presets.Jailbreak, onUnscanned: "allow"}, "on_unscanned must be best_effort, match, no_match or unknown"},
		"min_coverage":   {applicationRuleSpec{signalType: SignalTypeSafety, preset: presets.Harm, onUnscanned: "best_effort", minCoverage: 0.5}, ""},
		"min_coverage 1": {applicationRuleSpec{signalType: SignalTypeJailbreak, preset: presets.Jailbreak, onUnscanned: "best_effort", minCoverage: 1}, ""},
		"min_coverage over one": {
			applicationRuleSpec{signalType: SignalTypePII, preset: presets.PII, onUnscanned: "best_effort", minCoverage: 1.5}, "min_coverage must be between 0 and 1",
		},
		"min_coverage without best_effort": {
			applicationRuleSpec{signalType: SignalTypeJailbreak, preset: presets.Jailbreak, onUnscanned: "match", minCoverage: 0.5}, "min_coverage applies to on_unscanned: best_effort",
		},
	} {
		err := validateApplicationRuleSpec(tc.spec)
		if tc.want == "" && err != nil {
			t.Errorf("%s: %v", name, err)
		}
		if tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
			t.Errorf("%s: error = %v, want %q", name, err, tc.want)
		}
	}
}

func TestRequestStageGuardRulesFailClosedUnlessOnUnknownIsNoMatch(t *testing.T) {
	for name, tc := range map[string]struct {
		spec applicationRuleSpec
		want bool
	}{
		"jailbreak":          {applicationRuleSpec{signalType: SignalTypeJailbreak, stage: presets.StageRequest}, true},
		"jailbreak match":    {applicationRuleSpec{signalType: SignalTypeJailbreak, stage: presets.StageRequest, onUnknown: "match"}, true},
		"jailbreak no_match": {applicationRuleSpec{signalType: SignalTypeJailbreak, stage: presets.StageRequest, onUnknown: "no_match"}, false},
		"pii":                {applicationRuleSpec{signalType: SignalTypePII}, true},
		"response jailbreak": {applicationRuleSpec{signalType: SignalTypeJailbreak, stage: presets.StageResponse, onUnknown: "match"}, false},
		"pii match":          {applicationRuleSpec{signalType: SignalTypePII, onUnknown: "match"}, true},
		"domain":             {applicationRuleSpec{signalType: SignalTypeDomain, onUnknown: "match"}, false},
	} {
		if got := tc.spec.failsClosed(); got != tc.want {
			t.Errorf("%s: fails closed = %v, want %v", name, got, tc.want)
		}
	}
}

// The last instructions load from YAML as a text state for systemone and
// application rules, which validate as the systemone input they compile into.
func TestTextStateKeysLoad(t *testing.T) {
	doc := func(feedbackInput string) []byte {
		return []byte(`version: v0.5
providers:
  defaults: {model: general}
  models:
    - name: general
      backend_refs: [{name: local, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question: {type: choice, instructions: "What does the instruction ask for?", choices: [{key: plan}, {key: implement}]}
          input: {history_turns: 1, render: text}
      user_feedbacks:
        - name: wrong
          labels: [WRONG_ANSWER]
          input: ` + feedbackInput + `
      turn_relation:
        - name: continues
          labels: [continue]
          input: {history_turns: 1, render: text, max_state_bytes: 8000}
    decisions:
      - name: keep
        rules: {operator: OR, conditions: [{type: turn_relation, name: continues}, {type: user_feedback, name: wrong}]}
        modelRefs: [{model: general}]
      - name: plan
        rules: {type: systemone, name: role, label: plan}
        modelRefs: [{model: general}]
`)
	}
	cfg, err := ParseYAMLBytes(doc("{history_turns: 1, render: text, max_state_bytes: 8000}"))
	if err != nil {
		t.Fatalf("the keys load: %v", err)
	}
	if input := cfg.SystemOneRules[0].Input; input.HistoryTurns != 1 || !input.RendersText() {
		t.Fatalf("systemone input = %+v", input)
	}
	feedback, _ := cfg.ApplicationRuleByName(SignalTypeUserFeedback, "wrong")
	if input := feedback.Rule.Input; input.HistoryTurns != 1 || !input.RendersText() || !input.PreviousAnswer || input.MaxStateBytes != 8000 {
		t.Fatalf("user_feedback compiles to %+v", input)
	}
	if relation, _ := cfg.ApplicationRuleByName(SignalTypeTurnRelation, "continues"); relation.Rule.Input.MaxStateBytes != 8000 {
		t.Fatalf("turn_relation compiles to %+v", relation.Rule.Input)
	}
	for input, want := range map[string]string{
		"{history_turns: 33}":                    "signals.user_feedbacks[wrong]: input.history_turns must be within [0, 32]",
		"{history_turns: 1, render: transcript}": "signals.user_feedbacks[wrong]: input.render must be parts or text",
		"{max_state_bytes: -1}":                  "signals.user_feedbacks[wrong]: input.max_state_bytes must be >= 0",
	} {
		if _, err := ParseYAMLBytes(doc(input)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("input %s: error = %v, want %q", input, err, want)
		}
	}
}

// A condition on a set or span rule with labels names one of them: the rule
// matches no other label, so such a condition is refused at load.
func TestALabelConditionOutsideASetOrSpanRulesLabelsIsRefused(t *testing.T) {
	for name, tc := range map[string]struct{ signals, counted, outside, want string }{
		"safety": {
			signals: "safety: [{name: violent, labels: [S1]}]",
			counted: "{type: safety, name: violent, label: S1}",
			outside: "{type: safety, name: violent, label: S9}",
			want:    `decision 'route': safety condition "violent" names label "S9", which is not one of the rule's labels (S1)`,
		},
		"systemone set": {
			signals: `systemone: [{name: topics, labels: [billing], question: {type: set, instructions: "Which topics?", labels: [{key: billing}, {key: shipping}]}}]`,
			counted: "{type: systemone, name: topics, label: billing}",
			outside: "{type: systemone, name: topics, label: shipping}",
			want:    `decision 'route': systemone condition "topics" names label "shipping", which is not one of the rule's labels (billing)`,
		},
	} {
		doc := func(condition string) []byte {
			return []byte(`version: v0.5
providers:
  defaults: {model: general}
  models:
    - name: general
      backend_refs: [{name: local, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
recipes:
  - name: default
    signals:
      ` + tc.signals + `
    decisions:
      - name: route
        rules: ` + condition + `
        modelRefs: [{model: general}]
`)
		}
		if _, err := ParseYAMLBytes(doc(tc.counted)); err != nil {
			t.Fatalf("%s: a condition on a counted label loads: %v", name, err)
		}
		if _, err := ParseYAMLBytes(doc(tc.outside)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: error = %v, want %q", name, err, tc.want)
		}
	}
}
