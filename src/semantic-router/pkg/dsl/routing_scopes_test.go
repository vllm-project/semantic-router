package dsl

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const scopedRoutingDSL = `
ROUTING { strategy: priority }

MODEL shared_model { context_window_size: 32768 }

ENTRYPOINT {
  model_names: ["router/alpha"]
  recipe: "alpha"
}

ENTRYPOINT {
  model_names: ["router/beta", "router/beta-v2"]
  recipe: "beta"
}

RECIPE alpha (description = "Alpha objective") {
  ROUTING { strategy: confidence }
  SIGNAL keyword shared_name { keywords: ["alpha"] }
  ROUTE alpha_route {
    PRIORITY 10
    WHEN keyword("shared_name")
    MODEL shared_model
  }
}

RECIPE beta (description = "Beta objective") {
  ROUTING { strategy: priority }
  SIGNAL keyword shared_name { keywords: ["beta"] }
  ROUTE beta_route {
    PRIORITY 20
    WHEN keyword("shared_name")
    MODEL shared_model
  }
}
`

func TestCompileAndDecompileRoutingScopes(t *testing.T) {
	cfg, errs := Compile(scopedRoutingDSL)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	if len(cfg.Recipes) != 3 {
		t.Fatalf("recipe count = %d, want default plus two named recipes", len(cfg.Recipes))
	}
	if len(cfg.Entrypoints) != 3 || !cfg.Entrypoints[0].Default || cfg.Entrypoints[0].Recipe != config.DefaultRecipeName {
		t.Fatalf("entrypoints = %+v, want the default one first, then 2", cfg.Entrypoints)
	}
	alpha, ok := cfg.RecipeByName("alpha")
	if !ok || alpha.Profile.Strategy != config.RoutingStrategyConfidence {
		t.Fatalf("alpha recipe was not isolated or strategy was lost: %+v", alpha)
	}

	text, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("decompile: %v", err)
	}
	recompiled, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatalf("recompile errors: %v\n%s", errs, text)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, recompiled.Entrypoints) {
		t.Fatalf("entrypoints changed after round trip:\n%+v\n%+v", cfg.Entrypoints, recompiled.Entrypoints)
	}
	if !reflect.DeepEqual(cfg.Recipes, recompiled.Recipes) {
		t.Fatalf("recipes changed after round trip:\n%+v\n%+v", cfg.Recipes, recompiled.Recipes)
	}
}

func TestEntrypointAPISurvivesRoundTrip(t *testing.T) {
	source := `
MODEL shared_model {}
ENTRYPOINT { model_names: ["router/auto"] recipe: "alpha" default: true }
ENTRYPOINT { api: "systemone" model_names: ["router/auto"] recipe: "native" }
RECIPE alpha { ROUTE alpha_route { MODEL shared_model } }
RECIPE native { ROUTE native_route { MODEL shared_model } }
`
	diagnostics, parseErrs := Validate(source)
	if len(parseErrs) > 0 {
		t.Fatalf("parse errors: %v", parseErrs)
	}
	for _, diagnostic := range diagnostics {
		if strings.Contains(diagnostic.Message, "is already mapped") {
			t.Fatalf("Chat and System One names were checked as one namespace: %s", diagnostic.Message)
		}
	}
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	if len(cfg.Entrypoints) != 2 || cfg.Entrypoints[0].API != "" || cfg.Entrypoints[1].API != config.SystemOneAPI {
		t.Fatalf("entrypoint APIs = %+v, want an omitted Chat api and systemone", cfg.Entrypoints)
	}

	text, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("decompile: %v", err)
	}
	if strings.Count(text, "api:") != 1 || !strings.Contains(text, `api: "systemone"`) {
		t.Fatalf("decompiled DSL should write only the explicit systemone api:\n%s", text)
	}
	recompiled, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatalf("recompile errors: %v\n%s", errs, text)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, recompiled.Entrypoints) {
		t.Fatalf("entrypoints changed after round trip:\n%+v\n%+v", cfg.Entrypoints, recompiled.Entrypoints)
	}
}

func TestCompileRejectsUnknownEntrypointAPI(t *testing.T) {
	_, errs := Compile(`
MODEL shared_model {}
ENTRYPOINT { api: "batch" model_names: ["router/auto"] recipe: "alpha" }
RECIPE alpha { ROUTE alpha_route { MODEL shared_model } }
`)
	for _, err := range errs {
		if strings.Contains(err.Error(), `ENTRYPOINT api must be chat or systemone, got "batch"`) {
			return
		}
	}
	t.Fatalf("compile errors = %v, want an unknown api error", errs)
}

func TestValidateRoutingScopesDoesNotLeakSignals(t *testing.T) {
	input := `
MODEL shared_model {}
RECIPE alpha {
  SIGNAL keyword alpha_only { keywords: ["alpha"] }
  ROUTE alpha_route { WHEN keyword("alpha_only") MODEL shared_model }
}
RECIPE beta {
  ROUTE beta_route { WHEN keyword("alpha_only") MODEL shared_model }
}`
	diagnostics, parseErrs := Validate(input)
	if len(parseErrs) > 0 {
		t.Fatalf("parse errors: %v", parseErrs)
	}
	for _, diagnostic := range diagnostics {
		if strings.Contains(diagnostic.Message, `RECIPE "beta"`) &&
			strings.Contains(diagnostic.Message, `alpha_only`) {
			return
		}
	}
	t.Fatalf("expected a beta-scoped undefined signal diagnostic, got %+v", diagnostics)
}

func TestCompilePreservesUnifiedPluginFields(t *testing.T) {
	input := `
SIGNAL keyword factual { keywords: ["verify"] }
ROUTE factual_route {
  WHEN keyword("factual")
  MODEL model
  PLUGIN response_cache { enabled: true, ttl_seconds: 900, semantic: { match: { recall: { top_k: 3, min_similarity: 0.9 } } } }
  PLUGIN response_guard {
    rules: [{ when: { type: "keyword", name: "factual" }, action: "annotate", details: true }]
    on_unknown: "none"
  }
}`
	cfg, errs := Compile(input)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	text, err := DecompileRouting(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, expected := range []string{"ttl_seconds: 900", "min_similarity: 0.9", `on_unknown: "none"`, "details: true"} {
		if !strings.Contains(text, expected) {
			t.Fatalf("decompiled DSL is missing %q:\n%s", expected, text)
		}
	}
}

func TestDelegateModelRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		field string
		ast   func(*EntrypointDeclJSON) string
	}{
		{"review_model", func(e *EntrypointDeclJSON) string { return e.ReviewModel }},
		{"memory_model", func(e *EntrypointDeclJSON) string { return e.MemoryModel }},
	} {
		t.Run(tc.field, func(t *testing.T) {
			binding := tc.field + `: "router/beta-v2"`
			source := strings.Replace(scopedRoutingDSL, "recipe: \"alpha\"", "recipe: \"alpha\"\n  "+binding, 1)
			cfg, errs := Compile(source)
			if len(errs) > 0 {
				t.Fatalf("compile: %v", errs)
			}
			text, err := Decompile(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(text, binding) {
				t.Fatalf("%s lost: %s", tc.field, text)
			}
			next, errs := Compile(text)
			if len(errs) > 0 {
				t.Fatalf("recompile: %v", errs)
			}
			if !reflect.DeepEqual(cfg.Entrypoints, next.Entrypoints) {
				t.Fatalf("entrypoints changed: %+v => %+v", cfg.Entrypoints, next.Entrypoints)
			}
			prog, parseErrs := Parse(source)
			if len(parseErrs) > 0 {
				t.Fatalf("parse: %v", parseErrs)
			}
			if got := tc.ast(ProgramToJSON(prog).Entrypoints[0]); got != "router/beta-v2" {
				t.Fatalf("AST %s = %q", tc.field, got)
			}
			_, errs = Compile(strings.Replace(source, binding, tc.field+`: "missing"`, 1))
			if len(errs) == 0 || !strings.Contains(errs[0].Error(), tc.field) {
				t.Fatalf("invalid target accepted: %v", errs)
			}
		})
	}
}

func TestEntrypointAllowLossyTranslationRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		name, line string
		want       []string
	}{
		{"list", `allow_lossy_translation: ["tools.defer_loading", "store"]`, []string{"tools.defer_loading", "store"}},
		{"accepts nothing", `allow_lossy_translation: []`, []string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			source := strings.Replace(scopedRoutingDSL, "recipe: \"alpha\"", "recipe: \"alpha\"\n  "+tc.line, 1)
			cfg, errs := Compile(source)
			if len(errs) > 0 {
				t.Fatalf("compile: %v", errs)
			}
			alpha, _ := cfg.ResolveEntrypoint(config.ChatAPI, "router/alpha")
			if got := alpha.AllowLossyTranslation; got == nil || !reflect.DeepEqual(*got, tc.want) {
				t.Fatalf("compiled allow_lossy_translation = %v, want %v", got, tc.want)
			}
			if beta, _ := cfg.ResolveEntrypoint(config.ChatAPI, "router/beta"); beta.AllowLossyTranslation != nil {
				t.Fatalf("an entrypoint without the field got %v", *beta.AllowLossyTranslation)
			}
			text, err := Decompile(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(text, tc.line) {
				t.Fatalf("allow_lossy_translation lost: %s", text)
			}
			next, errs := Compile(text)
			if len(errs) > 0 {
				t.Fatalf("recompile: %v", errs)
			}
			if !reflect.DeepEqual(cfg.Entrypoints, next.Entrypoints) {
				t.Fatalf("entrypoints changed: %+v => %+v", cfg.Entrypoints, next.Entrypoints)
			}
			prog, parseErrs := Parse(source)
			if len(parseErrs) > 0 {
				t.Fatalf("parse: %v", parseErrs)
			}
			if ast := ProgramToJSON(prog).Entrypoints[0].AllowLossyTranslation; ast == nil || !reflect.DeepEqual(*ast, tc.want) {
				t.Fatalf("AST allowLossyTranslation = %v", ast)
			}
		})
	}
}

func TestEntrypointReasoningEffortPolicyRoundTrip(t *testing.T) {
	line := `reasoning_effort_policy: "when_client_unset"`
	source := strings.Replace(scopedRoutingDSL, "recipe: \"alpha\"", "recipe: \"alpha\"\n  "+line, 1)
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("compile: %v", errs)
	}
	alpha, _ := cfg.ResolveEntrypoint(config.ChatAPI, "router/alpha")
	beta, _ := cfg.ResolveEntrypoint(config.ChatAPI, "router/beta")
	if alpha.ReasoningEffortPolicy != config.ReasoningEffortWhenClientUnset || beta.ReasoningEffortPolicy != "" {
		t.Fatalf("compiled reasoning_effort_policy = %q and %q", alpha.ReasoningEffortPolicy, beta.ReasoningEffortPolicy)
	}
	text, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text, line) {
		t.Fatalf("reasoning_effort_policy lost: %s", text)
	}
	next, errs := Compile(text)
	if len(errs) > 0 {
		t.Fatalf("recompile: %v", errs)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, next.Entrypoints) {
		t.Fatalf("entrypoints changed: %+v => %+v", cfg.Entrypoints, next.Entrypoints)
	}
	prog, parseErrs := Parse(source)
	if len(parseErrs) > 0 {
		t.Fatalf("parse: %v", parseErrs)
	}
	if ast := ProgramToJSON(prog).Entrypoints[0].ReasoningEffortPolicy; ast != config.ReasoningEffortWhenClientUnset {
		t.Fatalf("AST reasoningEffortPolicy = %q", ast)
	}
	decompiled := ""
	for _, entrypoint := range DecompileToAST(cfg).Entrypoints {
		decompiled += entrypoint.ReasoningEffortPolicy
	}
	if decompiled != config.ReasoningEffortWhenClientUnset {
		t.Fatalf("decompiled AST reasoning_effort_policy = %q", decompiled)
	}
	_, errs = Compile(strings.Replace(source, line, `reasoning_effort_policy: "sometimes"`, 1))
	if len(errs) == 0 || !strings.Contains(errs[0].Error(), "reasoning_effort_policy") {
		t.Fatalf("invalid policy accepted: %v", errs)
	}
}

func TestEntrypointProtectionRoundTrip(t *testing.T) {
	gw := "x-gw-session"
	for _, tc := range []struct {
		name, line string
		want       *config.EntrypointIdentityConfig
	}{
		{"harness defaults", `protection: { identity: {} }`, &config.EntrypointIdentityConfig{}},
		{
			"headers", `protection: { identity: { headers: { session: "x-gw-session" } } }`,
			&config.EntrypointIdentityConfig{Headers: config.RouterLearningIdentityHeadersConfig{Session: &gw}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			source := strings.Replace(scopedRoutingDSL, "recipe: \"alpha\"", "recipe: \"alpha\"\n  "+tc.line, 1)
			cfg, errs := Compile(source)
			if len(errs) > 0 {
				t.Fatalf("compile: %v", errs)
			}
			alpha, _ := cfg.ResolveEntrypoint(config.ChatAPI, "router/alpha")
			if alpha.Protection == nil || !reflect.DeepEqual(alpha.Protection.Identity, tc.want) {
				t.Fatalf("compiled protection = %+v, want identity %+v", alpha.Protection, tc.want)
			}
			if beta, _ := cfg.ResolveEntrypoint(config.ChatAPI, "router/beta"); beta.Protection != nil {
				t.Fatalf("an entrypoint without the field got %+v", beta.Protection)
			}
			text, err := Decompile(cfg)
			if err != nil {
				t.Fatal(err)
			}
			next, errs := Compile(text)
			if len(errs) > 0 {
				t.Fatalf("recompile: %v\n%s", errs, text)
			}
			if !reflect.DeepEqual(cfg.Entrypoints, next.Entrypoints) {
				t.Fatalf("entrypoints changed: %+v => %+v\n%s", cfg.Entrypoints, next.Entrypoints, text)
			}
			prog, parseErrs := Parse(source)
			if len(parseErrs) > 0 {
				t.Fatalf("parse: %v", parseErrs)
			}
			if ast := ProgramToJSON(prog).Entrypoints[0].Protection; ast == nil || ast.Identity == nil {
				t.Fatalf("AST protection = %+v", ast)
			}
		})
	}
}

func TestEntrypointProtectionRejectsUnknownFields(t *testing.T) {
	for line, want := range map[string]string{
		`protection: { scope: "session" }`:                      `unknown field "scope"`,
		`protection: { identity: { headers: { user: "x" } } }`:  `identity.headers: unknown field "user"`,
		`protection: { identity: { headers: { session: 1 } } }`: `identity.headers.session must be a string`,
		`protection: { identity: { headers: { agent: " " } } }`: `identity.headers.agent cannot be empty`,
	} {
		source := strings.Replace(scopedRoutingDSL, "recipe: \"alpha\"", "recipe: \"alpha\"\n  "+line, 1)
		if _, errs := Compile(source); len(errs) == 0 || !strings.Contains(fmt.Sprint(errs), want) {
			t.Errorf("%s: errors %v, want %q", line, errs, want)
		}
	}
}

func TestWeightedEntrypointTargetsRoundTripAndErrors(t *testing.T) {
	source := `
MODEL model_a { backend_refs: [{ provider: "vllm", endpoint: "127.0.0.1:8000" }] }
MODEL model_b { backend_refs: [{ provider: "vllm", endpoint: "127.0.0.1:8001" }] }

ROUTE fallback (description = "default") {
  PRIORITY 1
  MODEL model_a
}

RECIPE "alpha" {
  ROUTE r1 (description = "alpha") {
    PRIORITY 1
    MODEL model_a
  }
}

RECIPE "beta" {
  ROUTE r2 (description = "beta") {
    PRIORITY 1
    MODEL model_b
  }
}

ENTRYPOINT {
  model_names: ["router/canary"]
  targets: [
    { recipe: "alpha", weight: 85 },
    { recipe: "beta", weight: 15 }
  ]
  default: true
}
`
	cfg, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("Compile weighted entrypoint failed: %v", errs)
	}
	ep, ok := cfg.ResolveEntrypoint(config.ChatAPI, "router/canary")
	if !ok || len(ep.Targets) != 2 || ep.Targets[0].Recipe != "alpha" || ep.Targets[0].Weight != 85 {
		t.Fatalf("unexpected compiled weighted entrypoint: %+v (ok=%v)", ep, ok)
	}
	dslText, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("Decompile weighted entrypoint failed: %v", err)
	}
	recompiled, errs := Compile(dslText)
	if len(errs) > 0 {
		t.Fatalf("Recompile weighted entrypoint failed: %v\n%s", errs, dslText)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, recompiled.Entrypoints) {
		t.Fatalf("weighted entrypoints changed after round trip:\n%+v\n%+v", cfg.Entrypoints, recompiled.Entrypoints)
	}
	prog, parseErrs := Parse(source)
	if len(parseErrs) > 0 {
		t.Fatalf("Parse weighted entrypoint failed: %v", parseErrs)
	}
	epJSON := ProgramToJSON(prog).Entrypoints[0]
	if !epJSON.Default || len(epJSON.Targets) != 2 {
		t.Fatalf("ProgramToJSON lost Default or Targets: %+v", epJSON)
	}
	progAPI, parseErrs := Parse(strings.Replace(source, `model_names: ["router/canary"]`, "api: \"chat\"\n  model_names: [\"router/canary\"]", 1))
	if len(parseErrs) > 0 {
		t.Fatalf("Parse explicit chat api failed: %v", parseErrs)
	}
	if got := ProgramToJSON(progAPI).Entrypoints[0].API; got != "chat" {
		t.Fatalf("ProgramToJSON Entrypoint.API = %q, want chat", got)
	}
	// Reject targets on systemone.
	_, errList := Compile(strings.Replace(source, `model_names: ["router/canary"]`, "api: \"systemone\"\n  model_names: [\"router/canary\"]", 1))
	if len(errList) == 0 || !strings.Contains(errList[0].Error(), "only supported on chat") {
		t.Fatalf("expected systemone targets rejection, got %v", errList)
	}
}
