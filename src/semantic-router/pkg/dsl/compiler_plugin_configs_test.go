package dsl

import (
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const guardedContextDSL = `
SIGNAL domain test { description: "test" }
SIGNAL hallucination ungrounded { description: "Claims the context does not support." }
ROUTE guarded {
  PRIORITY 1
  WHEN domain("test")
  MODEL "m:1b"
  PLUGIN response_guard {
    rules: [{ when: { type: "hallucination", name: "ungrounded", predicate: { gte: 0.9 } }, action: "block" }]
    on_unknown: "block"
  }
  PLUGIN context {
    enabled: true
    sources: [{ type: "memory", match: { judge: { question: { type: "choice", instructions: "Which memory answers the request?" } } } }]
  }
}
`

// Plugin payloads reach the emitted YAML under their YAML keys, nested types
// included, and without the fields they leave unset.
func TestPluginPayloadsKeepTheirYAMLKeysInEmittedYAML(t *testing.T) {
	emitted, err := EmitRoutingYAMLFromConfig(mustCompile(t, guardedContextDSL))
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"gte: 0.9", "instructions: Which memory answers the request?"} {
		if !strings.Contains(string(emitted), want) {
			t.Errorf("emitted YAML lacks %q:\n%s", want, emitted)
		}
	}
	for _, wrong := range []string{"GTE", "LT:", "Instructions", "Choices"} {
		if strings.Contains(string(emitted), wrong) {
			t.Errorf("emitted YAML carries %q:\n%s", wrong, emitted)
		}
	}
}

// A field the Router would refuse at load fails the compile, so a typo cannot
// drop a fail-closed setting such as the guard's on_unknown.
func TestPluginFieldTyposFailToCompile(t *testing.T) {
	for _, typo := range []struct{ field, misspelled, key string }{
		{`on_unknown: "block"`, `onunknown: "block"`, "onunknown"},
		{`enabled: true`, `enable: true`, "enable"},
		{`PLUGIN context {`, `PLUGIN masking { enabled: true, signal: "contact", entity_type: ["EMAIL"] }
  PLUGIN context {`, "entity_type"},
	} {
		source := strings.Replace(guardedContextDSL, typo.field, typo.misspelled, 1)
		if _, errs := Compile(source); !strings.Contains(fmt.Sprint(errs), `unknown field "`+typo.key+`"`) {
			t.Errorf("%s compiled with errors %v", typo.misspelled, errs)
		}
	}
}

// A masking plugin's rules, typed references to rules that find text, keep
// their type and name through compile and decompile, as do its index mode
// and identity namespace.
func TestMaskingRulesRoundTrip(t *testing.T) {
	const source = `
SIGNAL keyword employee_id { operator: "OR" method: "regex" keywords: ["\\bE-\\d{6}\\b"] }
ROUTE masked {
  PRIORITY 1
  WHEN keyword("employee_id")
  MODEL "m:1b"
  PLUGIN masking {
    enabled: true
    rules: [{ type: "keyword", name: "employee_id" }]
    placeholders: { employee_id: "[EMPLOYEE_{index}]" }
    index: "registry"
    identity_namespace: "local"
  }
}
`
	for round, cfg := 0, mustCompile(t, source); round < 2; round++ {
		masking := cfg.Decisions[0].GetMaskingConfig()
		if masking == nil || len(masking.Rules) != 1 || masking.Rules[0].Type != "keyword" || masking.Rules[0].Name != "employee_id" ||
			masking.Placeholders["employee_id"] != "[EMPLOYEE_{index}]" || masking.Index != "registry" || masking.IdentityNamespace != "local" {
			t.Fatalf("round %d: masking = %+v, want the keyword rule employee_id, its placeholder and the registry namespace", round, masking)
		}
		decompiled, err := Decompile(cfg)
		if err != nil {
			t.Fatal(err)
		}
		cfg = mustCompile(t, decompiled)
	}
}

// Builder ASTs can carry null even though the text DSL has no null literal.
func TestReplayShadowRejectsNullASTFields(t *testing.T) {
	for _, field := range []string{"execution", "budget", "capture", "capture.enabled"} {
		t.Run(field, func(t *testing.T) {
			shadow := map[string]Value{
				"models": ArrayValue{Items: []Value{StringValue{V: "candidate"}}},
			}
			fields := map[string]Value{
				"enabled": BoolValue{V: false},
				"shadow":  ObjectValue{Fields: shadow},
			}
			switch field {
			case "capture.enabled":
				shadow["capture"] = ObjectValue{Fields: map[string]Value{"enabled": nil}}
			default:
				shadow[field] = nil
			}
			compiler := &Compiler{}
			if _, ok := compiler.compileRouterReplayPluginConfig(fields); ok {
				t.Fatalf("accepted null %s", field)
			}
		})
	}
}

func TestReplayNullShadowClearsInheritedConfig(t *testing.T) {
	compiler := &Compiler{}
	payload, ok := compiler.compileRouterReplayPluginConfig(map[string]Value{"shadow": nil})
	if !ok {
		t.Fatal("null shadow must remain an explicit inheritance override")
	}
	fields, ok := payload.(map[string]interface{})
	if !ok {
		t.Fatalf("unexpected replay payload: %T", payload)
	}
	if value, present := fields["shadow"]; !present || value != nil {
		t.Fatalf("null shadow override was lost: %#v", fields)
	}
}

// A guard's escalate rule keeps the model it names through compile and
// decompile.
func TestAnEscalateRuleRoundTrips(t *testing.T) {
	source := strings.NewReplacer(`MODEL "m:1b"`, `MODEL "m:1b", "m:32b"`, `action: "block"`, `action: "escalate", to: "m:32b"`).Replace(guardedContextDSL)
	for round, cfg := 0, mustCompile(t, source); round < 2; round++ {
		guard := cfg.Decisions[0].GetResponseGuardConfig()
		if guard == nil || len(guard.Rules) != 1 || guard.Rules[0].Action != config.ResponseGuardEscalate || guard.Rules[0].To != "m:32b" {
			t.Fatalf("round %d: guard = %+v, want its rule to escalate to m:32b", round, guard)
		}
		decompiled, err := Decompile(cfg)
		if err != nil {
			t.Fatal(err)
		}
		cfg = mustCompile(t, decompiled)
	}
}
