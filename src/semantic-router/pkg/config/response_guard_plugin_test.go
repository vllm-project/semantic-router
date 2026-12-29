package config

import (
	"strings"
	"testing"
)

// A request that matches no decision runs the guard of global.plugins, so its
// rules name signals of the recipe even when every decision replaces them.
func TestTheDefaultGuardNamesSignalsOfTheRecipe(t *testing.T) {
	doc := `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs: [{endpoint: "127.0.0.1:8000", provider: vllm}]
recipes:
  - name: default
    signals:
      keywords: [{name: declared, operator: OR, keywords: [secret]}]
    decisions:
      - name: open
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: model-a}]
        plugins:
          - type: response_guard
            configuration: {rules: [{when: {type: keyword, name: declared}, action: none}]}
global:
  plugins:
    - type: response_guard
      configuration: {rules: [{when: {type: keyword, name: missing}, action: block}]}
`
	_, err := ParseYAMLBytes([]byte(doc))
	if err == nil || !strings.Contains(err.Error(), `"recipes[default].plugins" response_guard rules[0]: signal keyword("missing") is not declared in this recipe`) {
		t.Fatalf("err = %v, want the default guard's undeclared signal refused", err)
	}
}

// An annotate-only guard opts into holding a streamed answer with hold_stream,
// without changing the default or an unrelated guard's behavior. Holding a
// stream and being able to refuse an answer are separate: the opt-in only
// changes the former.
func TestResponseGuardHoldStreamOptIn(t *testing.T) {
	jailbreak := RuleNode{Type: SignalTypeJailbreak, Name: "jailbreak"}
	annotate := ResponseGuardPluginConfig{
		Rules: []ResponseGuardRule{{When: jailbreak, Action: ResponseGuardAnnotate}},
	}
	if annotate.Enforces() || annotate.HoldsStream() {
		t.Fatal("an annotate-only guard holds a stream by default")
	}
	annotate.HoldStream = true
	if annotate.Enforces() {
		t.Fatal("hold_stream must not turn an annotate-only guard into a refusing guard")
	}
	if !annotate.HoldsStream() {
		t.Fatal("hold_stream did not make an annotate-only guard hold its stream")
	}
	// A guard that already holds needs no opt-in, and the opt-in leaves other
	// rules' actions unchanged.
	blocking := ResponseGuardPluginConfig{
		Rules:      []ResponseGuardRule{{When: jailbreak, Action: ResponseGuardBlock}},
		HoldStream: true,
	}
	if !blocking.Enforces() || !blocking.HoldsStream() {
		t.Fatal("a blocking guard must enforce and hold a stream")
	}
	none := ResponseGuardPluginConfig{
		Rules:      []ResponseGuardRule{{When: jailbreak, Action: ResponseGuardNone}},
		HoldStream: true,
	}
	if none.Enforces() {
		t.Fatal("hold_stream must not turn a record-only guard into a refusing guard")
	}
	if !none.HoldsStream() {
		t.Fatal("hold_stream must hold even when the rule only records")
	}
}

// An escalate rule names one of its decision's models, and no other rule names
// one. A guard outside a decision has none to go on with.
func TestAnEscalateRuleNamesAModelOfItsDecision(t *testing.T) {
	const document = `version: v0.5
providers:
  models:
    - {name: small, backend_refs: [{endpoint: "127.0.0.1:8000", provider: vllm}]}
    - {name: strong, backend_refs: [{endpoint: "127.0.0.1:8000", provider: vllm}]}
    - {name: other, backend_refs: [{endpoint: "127.0.0.1:8000", provider: vllm}]}
recipes:
  - name: default
    signals:
      keywords: [{name: open, operator: OR, keywords: [todo]}]
    plugins: [RECIPE]
    decisions:
      - name: build
        modelRefs: [{model: small}, {model: strong}]
        plugins: [DECISION]
global:
  plugins: [GLOBAL]
`
	guard := func(rule string) string {
		return "{type: response_guard, configuration: {rules: [{when: {type: keyword, name: open}, " + rule + "}]}}"
	}
	const outside = "rules[0]: action: escalate goes on with one of a decision's modelRefs, and there are none here"
	for name, tc := range map[string]struct{ at, guard, want string }{
		"a model of the decision":         {"DECISION", guard("action: escalate, to: strong"), ""},
		"no model":                        {"DECISION", guard("action: escalate"), "rules[0].to is required with action: escalate"},
		"a model the decision lacks":      {"DECISION", guard("action: escalate, to: other"), `rules[0]: to is "other", which is not one of the decision's modelRefs`},
		"a model with another action":     {"DECISION", guard("action: block, to: strong"), "rules[0].to applies only to action: escalate"},
		"details":                         {"DECISION", guard("action: escalate, to: strong, details: true"), "rules[0].details applies only to action: annotate"},
		"on_unknown":                      {"DECISION", strings.Replace(guard("action: none"), "}]}}", "}], on_unknown: escalate}}", 1), "on_unknown must be block, annotate, none"},
		"an action it does not know":      {"DECISION", guard("action: retry"), "rules[0].action must be block, annotate, none, escalate"},
		"the guard of global.plugins":     {"GLOBAL", guard("action: escalate, to: strong"), outside},
		"the guard of a recipe's plugins": {"RECIPE", guard("action: escalate, to: strong"), outside},
	} {
		t.Run(name, func(t *testing.T) {
			doc := strings.Replace(document, "["+tc.at+"]", "["+tc.guard+"]", 1)
			doc = strings.NewReplacer("[RECIPE]", "[]", "[DECISION]", "[]", "[GLOBAL]", "[]").Replace(doc)
			cfg, err := ParseYAMLBytes([]byte(doc))
			if tc.want != "" {
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("err = %v, want one that says %q", err, tc.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got := cfg.Decisions[0].GetResponseGuardConfig(); !got.Escalates() || got.Enforces() || got.HoldsStream() {
				t.Fatalf("guard = %+v, want one that escalates and has the gateway buffer nothing", got)
			}
		})
	}
}
