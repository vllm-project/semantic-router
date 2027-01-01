package dsl

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const fusionGroundingDSL = `SIGNAL keyword "research" {
  operator: "OR"
  keywords: ["compare"]
}
ROUTE panel {
  PRIORITY 10
  WHEN keyword("research")
  MODEL "model-a", "model-b"
  ALGORITHM fusion {
    model: "model-a"
    analysis_models: ["model-a", "model-b"]
    analysis_overrides: [{ model: "model-b", temperature: 0.2, max_completion_tokens: 512 }]
    grounding: { enabled: true, reference: "panel", policy: "filter", min_score: 0.6, min_keep: 1, on_error: "skip" }
  }
}`

func wantFusionGrounding() *config.FusionAlgorithmConfig {
	temperature := 0.2
	return &config.FusionAlgorithmConfig{
		Model:          "model-a",
		AnalysisModels: []string{"model-a", "model-b"},
		AnalysisOverrides: []config.FusionModelOverride{
			{Model: "model-b", Temperature: &temperature, MaxCompletionTokens: 512},
		},
		Grounding: &config.FusionGroundingConfig{
			Enabled: true, Reference: "panel", Policy: "filter", MinScore: 0.6, MinKeep: 1, OnError: "skip",
		},
	}
}

// Canonical YAML configures a fusion panel's grounding stage and its per-model
// sampling overrides. The DSL must read both, or a policy written in it runs
// an ungrounded panel without a diagnostic.
func TestFusionGroundingAndAnalysisOverridesCompile(t *testing.T) {
	cfg := mustCompilePolicyDSL(t, fusionGroundingDSL)
	if got, want := cfg.Decisions[0].Algorithm.Fusion, wantFusionGrounding(); !reflect.DeepEqual(got, want) {
		t.Fatalf("compiled fusion = %+v, want %+v", got, want)
	}
}

// A configuration loaded from YAML must keep both fields through Decompile.
func TestFusionGroundingAndAnalysisOverridesDecompile(t *testing.T) {
	cfg := mustCompilePolicyDSL(t, fusionGroundingDSL)
	cfg.Decisions[0].Algorithm.Fusion = wantFusionGrounding()

	source, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"analysis_overrides:", "grounding:"} {
		if !strings.Contains(source, field) {
			t.Errorf("decompiled DSL lost %s\n%s", field, source)
		}
	}
	again := mustCompilePolicyDSL(t, source)
	if got, want := again.Decisions[0].Algorithm.Fusion, wantFusionGrounding(); !reflect.DeepEqual(got, want) {
		t.Fatalf("round-trip fusion = %+v, want %+v", got, want)
	}
}

// The shipped config grounds a fusion panel and overrides its panel models'
// sampling. An unedited deploy through the DSL (decompile, compile, merge)
// must leave both as they were.
func TestReferenceConfigKeepsFusionGroundingThroughDSL(t *testing.T) {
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
	want := fusionStructuredFields(original)
	if len(want) == 0 {
		t.Fatal("config/config.yaml has no fusion decision with grounding or analysis_overrides")
	}
	if got := fusionStructuredFields(deployed); !reflect.DeepEqual(got, want) {
		t.Fatalf("fusion grounding and overrides after the round trip = %+v, want %+v", got, want)
	}
}

type fusionStructured struct {
	Overrides []config.FusionModelOverride
	Grounding config.FusionGroundingConfig
}

func fusionStructuredFields(cfg *config.RouterConfig) map[string]fusionStructured {
	fields := make(map[string]fusionStructured)
	for _, ref := range cfg.RoutingDecisionRefs() {
		algorithm := ref.Decision.Algorithm
		if algorithm == nil || algorithm.Fusion == nil {
			continue
		}
		fusion := algorithm.Fusion
		if len(fusion.AnalysisOverrides) == 0 && fusion.Grounding == nil {
			continue
		}
		entry := fusionStructured{Overrides: fusion.AnalysisOverrides}
		if fusion.Grounding != nil {
			entry.Grounding = *fusion.Grounding
		}
		fields[config.RoutingDecisionKey(ref.Recipe, ref.Decision.Name)] = entry
	}
	return fields
}

// An unknown key inside either block is reported, as it is in canonical YAML.
func TestFusionGroundingAndAnalysisOverridesRejectUnknownKeys(t *testing.T) {
	for name, replace := range map[string][2]string{
		"grounding":          {`min_keep: 1,`, `min_keep: 1, threshold: 0.5,`},
		"analysis_overrides": {`max_completion_tokens: 512 }`, `max_completion_tokens: 512, top_p: 0.9 }`},
	} {
		t.Run(name, func(t *testing.T) {
			source := strings.Replace(fusionGroundingDSL, replace[0], replace[1], 1)
			if source == fusionGroundingDSL {
				t.Fatal("test DSL was not modified")
			}
			_, errs := Compile(source)
			if len(errs) == 0 {
				t.Fatalf("expected a compile error for an unknown %s key", name)
			}
			if !strings.Contains(fmt.Sprint(errs), name) {
				t.Fatalf("compile errors %v do not mention %s", errs, name)
			}
		})
	}
}
