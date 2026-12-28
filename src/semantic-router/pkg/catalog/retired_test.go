package catalog

import (
	"strings"
	"testing"
)

func TestRetiredBuiltInModelNamesWhatReplacedIt(t *testing.T) {
	registry, err := BuiltIn()
	if err != nil {
		t.Fatal(err)
	}
	builtIn := true
	_, err = registry.Compile(CompileInput{ModelCards: []ModelCardOverlay{{Name: "vllm-sr/mom-v1-blend", BuiltIn: &builtIn}}})
	if err == nil {
		t.Fatal("a retired MoM model compiled")
	}
	for _, want := range []string{"vllm-sr/mom-v1-blend was a MoM built-in model", "vllm-sr/software-engineering", RetiredModelsMigration} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not mention %q", err, want)
		}
	}
	if RetiredBuiltInModel("vllm-sr/software-engineering") {
		t.Error("a routing recipe is reported retired")
	}
}
