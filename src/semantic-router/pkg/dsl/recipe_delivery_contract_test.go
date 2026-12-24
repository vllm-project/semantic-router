package dsl

import (
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestBuiltinRecipeDSLMergePreservesLearningDefaults(t *testing.T) {
	directory := filepath.Join("..", "config", "testdata", "recipes", "mom-v1")
	yamlPath, dslPath := filepath.Join(directory, "config.yaml"), filepath.Join(directory, "recipe.dsl")
	runtimeConfig, err := config.Parse(yamlPath)
	if err != nil {
		t.Fatal(err)
	}
	dslBytes, err := os.ReadFile(dslPath)
	if err != nil {
		t.Fatal(err)
	}
	dsl := string(dslBytes)
	diagnostics, parseErrors := Validate(dsl)
	if len(parseErrors) > 0 {
		t.Fatal(parseErrors)
	}
	// Portable bundles intentionally leave models unassigned and can report
	// overlap advisories. Unlike deployed recipes, they need not be warning-free.
	for _, diagnostic := range diagnostics {
		if diagnostic.Level != DiagWarning {
			t.Fatal(diagnostic.String())
		}
	}
	assertCanonicalRuntimeDSL(t, yamlPath, dslPath, dsl, runtimeConfig)
	compiled := compileStableRecipeDSL(t, dslPath, dsl)
	assertMergedRecipeDSL(t, yamlPath, dslPath, dsl, runtimeConfig, compiled)
}

func assertCanonicalRuntimeDSL(
	t *testing.T,
	yamlPath string,
	dslPath string,
	dsl string,
	runtimeConfig *config.RouterConfig,
) {
	t.Helper()
	canonicalDSL, err := Decompile(runtimeConfig)
	if err != nil {
		t.Fatalf("decompile %s: %v", yamlPath, err)
	}
	if canonicalDSL != dsl {
		t.Fatalf("%s is not the canonical DSL generated from %s (-file +generated):\n%s", dslPath, yamlPath, cmp.Diff(dsl, canonicalDSL))
	}
}

func compileStableRecipeDSL(t *testing.T, dslPath, dsl string) *config.RouterConfig {
	t.Helper()
	compiled, compileErrs := Compile(dsl)
	if len(compileErrs) > 0 {
		t.Fatalf("compile %s: %v", dslPath, compileErrs)
	}

	stableDSL, err := Decompile(compiled)
	if err != nil {
		t.Fatalf("decompile compiled %s: %v", dslPath, err)
	}
	if stableDSL != dsl {
		t.Fatalf("%s is not byte-stable after compile/decompile", dslPath)
	}
	return compiled
}

func assertMergedRecipeDSL(
	t *testing.T,
	yamlPath string,
	dslPath string,
	dsl string,
	baseConfig *config.RouterConfig,
	compiled *config.RouterConfig,
) {
	t.Helper()
	baseYAML, err := os.ReadFile(yamlPath)
	if err != nil {
		t.Fatalf("read base config %s: %v", yamlPath, err)
	}
	merged, err := MergeRoutingIntoBase(compiled, baseYAML)
	if err != nil {
		t.Fatalf("merge %s over %s: %v", dslPath, yamlPath, err)
	}
	mergedConfig, err := config.ParseYAMLBytes(merged)
	if err != nil {
		t.Fatalf("runtime parse of DSL-generated %s: %v", dslPath, err)
	}
	mergedDSL, err := Decompile(mergedConfig)
	if err != nil {
		t.Fatalf("decompile DSL-generated %s: %v", dslPath, err)
	}
	if mergedDSL != dsl {
		t.Fatalf("%s changes after compile, base merge, and runtime parse", dslPath)
	}
	if !reflect.DeepEqual(mergedConfig.RouterLearning, baseConfig.RouterLearning) {
		t.Fatalf("%s changed global learning settings after DSL merge", yamlPath)
	}
	assertDecisionAdaptationsPreserved(t, yamlPath, baseConfig.Decisions, mergedConfig.Decisions)
	for _, recipe := range baseConfig.Recipes {
		mergedRecipe, ok := mergedConfig.RecipeByName(recipe.Name)
		if !ok {
			t.Fatalf("%s lost recipe %q", yamlPath, recipe.Name)
		}
		assertDecisionAdaptationsPreserved(t, yamlPath+" recipe "+string(recipe.Name), recipe.Profile.Decisions, mergedRecipe.Profile.Decisions)
	}
}

func assertDecisionAdaptationsPreserved(
	t *testing.T,
	yamlPath string,
	baseDecisions []config.Decision,
	mergedDecisions []config.Decision,
) {
	t.Helper()
	mergedByName := make(map[string]config.Decision, len(mergedDecisions))
	for _, decision := range mergedDecisions {
		mergedByName[decision.Name] = decision
	}
	for _, decision := range baseDecisions {
		merged, ok := mergedByName[decision.Name]
		if !ok {
			t.Fatalf("%s lost decision %q while merging DSL", yamlPath, decision.Name)
		}
		if !reflect.DeepEqual(merged.Adaptations, decision.Adaptations) {
			t.Fatalf(
				"%s decision %q adaptations changed after DSL merge: got %#v want %#v",
				yamlPath,
				decision.Name,
				merged.Adaptations,
				decision.Adaptations,
			)
		}
	}
}
