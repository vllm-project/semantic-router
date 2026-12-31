package handlers

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl"
)

// shippedConfigs are the configs the repository keeps: the exhaustive reference
// config and the recipe fixtures of the router and the Dashboard.
func shippedConfigs(t *testing.T, repoRoot string) []string {
	t.Helper()
	files := []string{filepath.Join(repoRoot, "config", "config.yaml")}
	for _, directory := range []string{
		filepath.Join(repoRoot, "src", "semantic-router", "pkg", "config", "testdata", "recipes"),
		filepath.Join(repoRoot, "dashboard", "backend", "recipe", "testdata", "recipes"),
	} {
		matches, err := filepath.Glob(filepath.Join(directory, "*", "config.yaml"))
		if err != nil {
			t.Fatalf("glob %s: %v", directory, err)
		}
		if len(matches) == 0 {
			t.Fatalf("no recipe configs in %s", directory)
		}
		files = append(files, matches...)
	}
	return files
}

// topLevelKeys lists "<where>.<key>" for every key of every recipe, decision,
// provider model and entrypoint of a config document.
func topLevelKeys(t *testing.T, raw []byte) map[string]bool {
	t.Helper()
	var doc map[string]interface{}
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode config: %v", err)
	}
	keys := map[string]bool{}
	add := func(where string, item interface{}) {
		fields, _ := item.(map[string]interface{})
		for key := range fields {
			keys[where+"."+key] = true
		}
	}
	items := func(value interface{}) []interface{} {
		list, _ := value.([]interface{})
		return list
	}
	name := func(item interface{}) string {
		fields, _ := item.(map[string]interface{})
		return fmt.Sprint(fields["name"])
	}
	for _, recipe := range items(doc["recipes"]) {
		add("recipes["+name(recipe)+"]", recipe)
		for _, decision := range items(recipe.(map[string]interface{})["decisions"]) {
			add("recipes["+name(recipe)+"].decisions["+name(decision)+"]", decision)
		}
	}
	if providers, ok := doc["providers"].(map[string]interface{}); ok {
		for _, model := range items(providers["models"]) {
			add("providers.models["+name(model)+"]", model)
		}
	}
	for _, entrypoint := range items(doc["entrypoints"]) {
		fields, _ := entrypoint.(map[string]interface{})
		names := items(fields["model_names"])
		label := fmt.Sprint(fields["api"])
		if len(names) > 0 {
			label += ":" + fmt.Sprint(names[0])
		}
		add("entrypoints["+label+"]", entrypoint)
	}
	return keys
}

// A Builder deploy decompiles the active config to DSL, compiles it and
// replaces the routing scopes with the result. Every field of a recipe,
// decision, provider model or entrypoint that the shipped configs set must
// still be present afterwards: the DSL either states it or the merge keeps the
// base value. A field a feature adds to the reference config and the DSL does
// not learn fails here instead of disappearing from operators' configs.
func TestBuilderReplaceDeployKeepsEveryFieldOfTheShippedConfigs(t *testing.T) {
	repoRoot, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	for _, path := range shippedConfigs(t, repoRoot) {
		relative, _ := filepath.Rel(repoRoot, path)
		t.Run(filepath.ToSlash(relative), func(t *testing.T) {
			original, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("read config: %v", err)
			}
			cfg, err := routerconfig.ParseYAMLBytes(original)
			if err != nil {
				t.Fatalf("ParseYAMLBytes: %v", err)
			}
			text, err := dsl.Decompile(cfg)
			if err != nil {
				t.Fatalf("Decompile: %v", err)
			}
			compiled, errs := dsl.Compile(text)
			if len(errs) > 0 {
				t.Fatalf("Compile: %v", errs)
			}
			fragment, err := dsl.EmitRoutingYAMLFromConfig(compiled)
			if err != nil {
				t.Fatalf("EmitRoutingYAMLFromConfig: %v", err)
			}
			merged, err := mergeDeployPayload(original, DeployRequest{
				YAML:     string(fragment),
				BaseYAML: string(original),
				Mode:     DeployModeReplace,
			})
			if err != nil {
				t.Fatalf("mergeDeployPayload: %v", err)
			}
			if _, err := routerconfig.ParseYAMLBytes(merged); err != nil {
				t.Fatalf("merged config does not parse: %v", err)
			}
			after := topLevelKeys(t, merged)
			var lost []string
			for key := range topLevelKeys(t, original) {
				if !after[key] {
					lost = append(lost, key)
				}
			}
			if len(lost) > 0 {
				sort.Strings(lost)
				t.Fatalf("a Builder replace deploy dropped %d field(s):\n  %s", len(lost), strings.Join(lost, "\n  "))
			}
		})
	}
}
