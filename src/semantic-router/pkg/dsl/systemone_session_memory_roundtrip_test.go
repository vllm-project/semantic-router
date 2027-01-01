package dsl

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A systemone rule's input.session_memory selects the session's tasks as part
// of the state the rule reads. Compile reads the field, so Decompile and
// Format must write it back.
func TestSystemOneSessionMemoryInputRoundTrip(t *testing.T) {
	const input = `SIGNAL systemone "continuity" {
  input: { history_turns: 1, render: "text", session_memory: "segment" }
  question: { type: "choice", instructions: "Does the instruction continue the open task?", choices: [{ key: "continues" }, { key: "new_task" }] }
}
ROUTE continue_task { PRIORITY 10 WHEN systemone("continuity", label: "continues") MODEL "model-a" }`
	cfg := mustCompilePolicyDSL(t, input)
	if !cfg.SystemOneRules[0].Input.ReadsSessionMemory() {
		t.Fatalf("compiled input: %+v", cfg.SystemOneRules[0].Input)
	}

	source, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(source, `session_memory: "segment"`) {
		t.Errorf("decompiled DSL lost input.session_memory:\n%s", source)
	}
	again := mustCompilePolicyDSL(t, source)
	if got := again.SystemOneRules[0].Input; !got.ReadsSessionMemory() || got.HistoryTurns != 1 || got.Render != "text" {
		t.Errorf("round-trip input: %+v", got)
	}

	formatted, err := Format(input)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(formatted, `session_memory: "segment"`) {
		t.Errorf("formatted DSL lost input.session_memory:\n%s", formatted)
	}
}

// The shipped config has rules that read the session memory. An unedited
// deploy through the DSL (decompile, compile, merge) must leave them reading it.
func TestReferenceConfigKeepsSessionMemoryThroughDSL(t *testing.T) {
	base, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "config", "config.yaml"))
	if err != nil {
		t.Fatalf("read config/config.yaml: %v", err)
	}
	original, err := config.ParseYAMLBytesDeferringEnv(base)
	if err != nil {
		t.Fatal(err)
	}
	source, err := Decompile(original)
	if err != nil {
		t.Fatal(err)
	}
	compiled, errs := Compile(source)
	if len(errs) > 0 {
		t.Fatalf("compile errors: %v", errs)
	}
	merged, err := MergeRoutingIntoBase(compiled, base)
	if err != nil {
		t.Fatal(err)
	}
	deployed, err := config.ParseYAMLBytes(merged)
	if err != nil {
		t.Fatal(err)
	}
	want := sessionMemoryRules(original)
	if len(want) == 0 {
		t.Fatal("config/config.yaml has no rule that reads the session memory")
	}
	if got := sessionMemoryRules(deployed); !reflect.DeepEqual(got, want) {
		t.Fatalf("rules reading the session memory after the round trip = %v, want %v", got, want)
	}
}

func sessionMemoryRules(cfg *config.RouterConfig) []string {
	var names []string
	for i := range cfg.Recipes {
		for _, rule := range cfg.Recipes[i].Profile.Signals.SystemOneRules {
			if rule.Input.ReadsSessionMemory() {
				names = append(names, string(cfg.Recipes[i].Name)+"/"+rule.Name)
			}
		}
	}
	return names
}
