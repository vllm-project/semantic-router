package dsl

import (
	"strings"
	"testing"
)

const modelSystemPromptDSL = `SIGNAL domain coding { description: "code" }

ROUTE coding {
  PRIORITY 100
  WHEN domain("coding")
  MODEL "qwen3-coder" (system_prompt = "Answer with a unified diff only.", system_prompt_mode = "insert"), "general-llm", "quiet-llm" (system_prompt_enabled = false)
  PLUGIN system_prompt {
    system_prompt: "You are a coding assistant. Explain the fix briefly."
  }
}
`

// A ROUTE model's system_prompt options compile to its model ref's
// system_prompt, and decompile back to them.
func TestCompileModelSystemPromptRoundTrip(t *testing.T) {
	cfg, errs := Compile(modelSystemPromptDSL)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	refs := cfg.Decisions[0].ModelRefs
	if len(refs) != 3 {
		t.Fatalf("model refs %+v", refs)
	}
	coder, general, quiet := refs[0].SystemPrompt, refs[1].SystemPrompt, refs[2].SystemPrompt
	if coder == nil || coder.SystemPrompt != "Answer with a unified diff only." || coder.Mode != "insert" || coder.Enabled != nil {
		t.Fatalf("qwen3-coder system_prompt %+v", coder)
	}
	if general != nil {
		t.Fatalf("general-llm sets no system_prompt, got %+v", general)
	}
	if quiet == nil || quiet.Enabled == nil || *quiet.Enabled || quiet.SystemPrompt != "" {
		t.Fatalf("quiet-llm system_prompt %+v", quiet)
	}
	out, err := Decompile(cfg)
	if err != nil {
		t.Fatalf("decompile: %v", err)
	}
	for _, want := range []string{
		`system_prompt = "Answer with a unified diff only."`,
		`system_prompt_mode = "insert"`,
		`system_prompt_enabled = false`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("decompiled DSL misses %s:\n%s", want, out)
		}
	}
	again, errs := Compile(out)
	if len(errs) > 0 {
		t.Fatalf("round trip: %v", errs)
	}
	if got := again.Decisions[0].ModelRefs[0].SystemPrompt; got == nil || got.SystemPrompt != coder.SystemPrompt || got.Mode != "insert" {
		t.Fatalf("round trip system_prompt %+v", got)
	}
	yamlBytes, errs := EmitRoutingYAML(modelSystemPromptDSL)
	if len(errs) > 0 || !strings.Contains(string(yamlBytes), "system_prompt: Answer with a unified diff only.") {
		t.Fatalf("routing YAML %v:\n%s", errs, yamlBytes)
	}
}

func TestCompileModelSystemPromptOptionErrors(t *testing.T) {
	for _, tc := range []struct{ name, model, want string }{
		{name: "wrong type", model: `MODEL "coder" (system_prompt_enabled = "false")`, want: "system_prompt_enabled a boolean"},
		{
			name:  "FOR model",
			model: "FOR candidate IN [\"coder\" (system_prompt = \"x\")] {\n    MODEL candidate\n  }",
			want:  "system_prompt options set the prompt of a ROUTE's MODEL",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, errs := Compile("ROUTE coding {\n  " + tc.model + "\n}\n")
			if len(errs) == 0 || !strings.Contains(errs[0].Error(), tc.want) {
				t.Fatalf("errors %v, want %q", errs, tc.want)
			}
		})
	}
}
