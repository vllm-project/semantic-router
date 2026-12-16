package dsl

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestPolicySignalsAndSystemOneLeafRoundTrip(t *testing.T) {
	input := `
SIGNAL metadata "canary" {
  key: "cohort"
  predicate: { equals: "canary" }
}

SIGNAL systemone "risk" {
  question: { type: "choice", instructions: "Is the request risky?", choices: [{ key: "SAFE" }, { key: "RISKY" }] }
}

ROUTE "policy-route" (on_unknown = "fail_request") {
  PRIORITY 100
  WHEN metadata("canary") AND systemone(
    "risk",
    label: "RISKY",
    predicate: { gte: 0.8 }
  )
  MODEL "model-a"
}`
	cfg := mustCompilePolicyDSL(t, input)
	assertPolicySignals(t, cfg)
	if cfg.Decisions[0].Rules.OnUnknown != "fail_request" {
		t.Fatalf("on_unknown = %q", cfg.Decisions[0].Rules.OnUnknown)
	}
	assertPolicySystemOneLeaf(t, cfg.Decisions[0].Rules.Conditions[1])

	source, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("decompile error: %v", err)
	}
	assertPolicyDSLSource(t, source)
	roundTrip := mustCompilePolicyDSL(t, source)
	if roundTrip.Decisions[0].Rules.OnUnknown != "fail_request" {
		t.Fatalf("round-trip on_unknown = %q", roundTrip.Decisions[0].Rules.OnUnknown)
	}
	assertPolicySystemOneLeaf(
		t,
		roundTrip.Decisions[0].Rules.Conditions[1],
	)
}

func TestSystemOnePairedToolInputRoundTrip(t *testing.T) {
	const input = `SIGNAL systemone "work" {
  input: { request: false, recent_tool_calls: 2, active_tool_failures: true, task_tool_calls: 12 }
  question: { type: "choice", instructions: "What work remains?", choices: [{ key: "run" }, { key: "decide" }] }
}
ROUTE work { PRIORITY 10 WHEN systemone("work", label: "run") MODEL "model-a" }`
	cfg := mustCompilePolicyDSL(t, input)
	source, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again := mustCompilePolicyDSL(t, source)
	if got := again.SystemOneRules[0].Input; got.ReadsRequest() || got.RecentToolCalls != 2 || !got.ActiveToolFailures || got.TaskToolCalls != 12 {
		t.Fatalf("round-trip input: %+v", got)
	}
	for _, bad := range []string{"-1", "33"} {
		if _, errs := Compile(strings.Replace(input, "recent_tool_calls: 2", "recent_tool_calls: "+bad, 1)); len(errs) == 0 {
			t.Fatalf("accepted count %s", bad)
		}
	}
}

func TestLocalToolReviewInputSurvivesDSLRoundTrip(t *testing.T) {
	const input = `SIGNAL systemone "local_failure" {
  input: { request: false, tool_failure_review: true }
  question: { type: "noul", instructions: "Does this result report an actual failure?" }
}
ROUTE recovery { PRIORITY 10 WHEN systemone("local_failure") MODEL "model-a" }`
	cfg := mustCompilePolicyDSL(t, input)
	source, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again := mustCompilePolicyDSL(t, source)
	if got := again.SystemOneRules[0].Input; got.ReadsRequest() || !got.ToolFailureReview || got.ReadsHistory() || got.TaskToolCalls != 0 {
		t.Fatalf("exclusive local input changed in round-trip: %+v", got)
	}
}

func TestPolicySignalsRoundTripInsideIsolatedRecipes(t *testing.T) {
	input := `
MODEL "model-a" {}

RECIPE alpha {
  SIGNAL metadata "cohort" {
    key: "tenant"
    predicate: { equals: "alpha" }
  }
  SIGNAL systemone "risk" {
    question: { type: "choice", instructions: "Is the request risky?", choices: [{ key: "SAFE" }, { key: "RISKY" }] }
  }
  ROUTE "policy-route" {
    PRIORITY 100
    WHEN metadata("cohort") AND systemone(
      "risk",
      label: "RISKY",
      predicate: { gte: 0.8 },
      on_error: "no_match"
    )
    MODEL "model-a"
  }
}

RECIPE beta {
  SIGNAL metadata "cohort" {
    key: "tenant"
    predicate: { equals: "beta" }
  }
  SIGNAL systemone "risk" {
    question: { type: "choice", instructions: "Is the request risky?", choices: [{ key: "SAFE" }, { key: "RISKY" }] }
  }
  ROUTE "policy-route" {
    PRIORITY 100
    WHEN metadata("cohort")
    MODEL "model-a"
  }
}`
	cfg := mustCompilePolicyDSL(t, input)
	alpha, alphaOK := cfg.RecipeByName("alpha")
	beta, betaOK := cfg.RecipeByName("beta")
	if !alphaOK || !betaOK {
		t.Fatalf("recipe scopes were not compiled: %#v", cfg.Recipes)
	}
	if got := *alpha.Profile.Signals.MetadataRules[0].Predicate.Equals; got != "alpha" {
		t.Fatalf("alpha metadata predicate = %q", got)
	}
	if got := *beta.Profile.Signals.MetadataRules[0].Predicate.Equals; got != "beta" {
		t.Fatalf("beta metadata predicate = %q", got)
	}

	source, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("decompile error: %v", err)
	}
	roundTrip := mustCompilePolicyDSL(t, source)
	if !reflect.DeepEqual(cfg.Recipes, roundTrip.Recipes) {
		t.Fatalf(
			"recipe policy changed after round trip:\n%#v\n%#v\n%s",
			cfg.Recipes,
			roundTrip.Recipes,
			source,
		)
	}
}

func mustCompilePolicyDSL(
	t *testing.T,
	source string,
) *config.RouterConfig {
	t.Helper()
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	return cfg
}

func assertPolicySignals(t *testing.T, cfg *config.RouterConfig) {
	t.Helper()
	if len(cfg.MetadataRules) != 1 ||
		cfg.MetadataRules[0].Key != "cohort" {
		t.Fatalf("metadata rules = %#v", cfg.MetadataRules)
	}
	if len(cfg.SystemOneRules) != 1 ||
		cfg.SystemOneRules[0].Question.Choices[1].Key != "RISKY" {
		t.Fatalf("systemone rules = %#v", cfg.SystemOneRules)
	}
}

func assertPolicySystemOneLeaf(
	t *testing.T,
	leaf config.RuleNode,
) {
	t.Helper()
	if leaf.Label != "RISKY" ||
		leaf.Predicate == nil ||
		leaf.Predicate.GTE == nil ||
		*leaf.Predicate.GTE != 0.8 ||
		leaf.OnError != "" {
		t.Fatalf("systemone leaf = %#v", leaf)
	}
}

func TestValidateFlagsInvalidRouteOnUnknown(t *testing.T) {
	input := `
SIGNAL keyword "hack" {
  operator: "contains"
  values: ["hack"]
}

ROUTE "x" (on_unknown = "allow") {
  PRIORITY 100
  WHEN keyword("hack")
  MODEL "m"
}`
	diagnostics, errs := Validate(input)
	if len(errs) != 0 {
		t.Fatalf("parse errors: %v", errs)
	}
	for _, diagnostic := range diagnostics {
		if strings.Contains(diagnostic.Message, "on_unknown") {
			return
		}
	}
	t.Fatalf("no diagnostic mentions on_unknown: %#v", diagnostics)
}

func TestValidateOnUnknownOnErrorConflict(t *testing.T) {
	const signals = `
SIGNAL systemone "risk" {
  question: { type: "choice", instructions: "Is the request risky?", choices: [{ key: "SAFE" }, { key: "RISKY" }] }
}
SIGNAL keyword "hack" {
  operator: "contains"
  values: ["hack"]
}
`
	cases := map[string]struct {
		route string
		want  bool
	}{
		"flat":             {`ROUTE "r" (on_unknown = "no_match") { PRIORITY 1 WHEN systemone("risk", label: "RISKY", on_error: "no_match") MODEL "m" }`, true},
		"nested and":       {`ROUTE "r" (on_unknown = "no_match") { PRIORITY 1 WHEN keyword("hack") AND systemone("risk", label: "RISKY", on_error: "no_match") MODEL "m" }`, true},
		"nested or not":    {`ROUTE "r" (on_unknown = "match") { PRIORITY 1 WHEN keyword("hack") OR NOT systemone("risk", label: "RISKY", on_error: "match") MODEL "m" }`, true},
		"empty on_error":   {`ROUTE "r" (on_unknown = "no_match") { PRIORITY 1 WHEN systemone("risk", label: "RISKY", on_error: "") MODEL "m" }`, false},
		"on_error alone":   {`ROUTE "r" { PRIORITY 1 WHEN systemone("risk", label: "RISKY", on_error: "no_match") MODEL "m" }`, false},
		"on_unknown alone": {`ROUTE "r" (on_unknown = "no_match") { PRIORITY 1 WHEN keyword("hack") AND systemone("risk", label: "RISKY") MODEL "m" }`, false},
		"match all":        {`ROUTE "r" (on_unknown = "no_match") { PRIORITY 1 MODEL "m" }`, false},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			diagnostics, errs := Validate(signals + tc.route)
			if len(errs) != 0 {
				t.Fatalf("parse errors: %v", errs)
			}
			got := false
			for _, diagnostic := range diagnostics {
				if strings.Contains(diagnostic.Message, "on_error has no effect") {
					if diagnostic.Level != DiagConstraint {
						t.Fatalf("level = %v, want DiagConstraint", diagnostic.Level)
					}
					got = true
				}
			}
			if got != tc.want {
				t.Fatalf("conflict flagged = %v, want %v: %#v", got, tc.want, diagnostics)
			}
		})
	}
}

func assertPolicyDSLSource(t *testing.T, source string) {
	t.Helper()
	for _, expected := range []string{
		`SIGNAL metadata canary`,
		`SIGNAL systemone risk`,
		`label: "RISKY"`,
		`predicate: { gte: 0.8 }`,
		`on_unknown = "fail_request"`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("decompiled source missing %q:\n%s", expected, source)
		}
	}
}

func TestRouteOptionsAcceptCanonicalCommaAndLegacyWhitespace(t *testing.T) {
	for _, separator := range []string{", ", " "} {
		t.Run(fmt.Sprintf("separator_%q", separator), func(t *testing.T) {
			source := fmt.Sprintf(`
SIGNAL metadata cohort { key: "cohort" predicate: { equals: "test" } }
ROUTE route (description = "Inspect cohort"%son_unknown = "fail_request") {
 PRIORITY 100
 WHEN metadata("cohort")
 MODEL "model-a"
}`, separator)
			cfg := mustCompilePolicyDSL(t, source)
			canonical, err := Decompile(cfg)
			if err != nil {
				t.Fatal(err)
			}
			roundTrip := mustCompilePolicyDSL(t, canonical)
			if roundTrip.Decisions[0].Description != "Inspect cohort" ||
				roundTrip.Decisions[0].Rules.OnUnknown != "fail_request" {
				t.Fatalf("header options changed: %#v", roundTrip.Decisions[0])
			}
		})
	}
}

// A keyword rule's input and on_unscanned survive compiling, decompiling and
// compiling again, with request false kept apart from unset.
func TestKeywordInputRoundTrip(t *testing.T) {
	input := `
SIGNAL keyword "credentials" {
  operator: "OR"
  method: "regex"
  case_sensitive: true
  keywords: ["AKIA[0-9A-Z]{16}"]
  input: {tool_results: true, request: false}
  on_unscanned: "match"
}

ROUTE "credential-route" {
  PRIORITY 100
  WHEN keyword("credentials")
  MODEL "model-a"
}`

	check := func(t *testing.T, cfg *config.RouterConfig, stage string) {
		t.Helper()
		if len(cfg.KeywordRules) != 1 {
			t.Fatalf("%s: keyword rules = %#v, want one", stage, cfg.KeywordRules)
		}
		rule := cfg.KeywordRules[0]
		if !rule.Input.ToolResults || rule.Input.ReadsRequest() || rule.OnUnscanned != config.KeywordUnscannedMatch {
			t.Fatalf("%s: rule = %#v, want input.tool_results, input.request false and on_unscanned match", stage, rule)
		}
	}
	cfg := mustCompilePolicyDSL(t, input)
	check(t, cfg, "compiled")

	source, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("decompile error: %v", err)
	}
	for _, want := range []string{`tool_results: true`, `request: false`, `on_unscanned: "match"`} {
		if !strings.Contains(source, want) {
			t.Fatalf("decompiled DSL missing %s:\n%s", want, source)
		}
	}
	check(t, mustCompilePolicyDSL(t, source), "round trip")

	if _, errs := Compile(strings.Replace(input, `method: "regex"`, `method: "bm25"`, 1)); len(errs) == 0 {
		t.Fatal("a bm25 rule that reads the tool results compiled; want the contract error")
	}
}

func TestToolFailureProbeRoundTrip(t *testing.T) {
	for _, mode := range []string{"initial", "retry", "follow_up"} {
		input := `SIGNAL systemone "local" {
  input: { request: false, tool_failure_probe: "` + mode + `" }
  question: { type: "noul", instructions: "Reported failure?" }
}
ROUTE recovery { PRIORITY 10 WHEN systemone("local") MODEL "model-a" }`
		source, err := Decompile(mustCompilePolicyDSL(t, input))
		if err != nil {
			t.Fatal(err)
		}
		got := mustCompilePolicyDSL(t, source).SystemOneRules[0].Input
		if got.ReadsRequest() || got.ToolFailureProbe != mode {
			t.Fatalf("lost probe input: %+v", got)
		}
	}
}
