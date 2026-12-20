package handlers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl"
)

// decisionAdaptations maps each decision to its adaptations: a decision of the
// default recipe by its name, any other as recipe/name.
func decisionAdaptations(t *testing.T, raw []byte) map[string]routerconfig.DecisionAdaptationsConfig {
	t.Helper()
	var doc struct {
		Recipes []struct {
			Name      string `yaml:"name"`
			Decisions []struct {
				Name        string                                 `yaml:"name"`
				Adaptations routerconfig.DecisionAdaptationsConfig `yaml:"adaptations"`
			} `yaml:"decisions"`
		} `yaml:"recipes"`
	}
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode decisions: %v", err)
	}
	found := map[string]routerconfig.DecisionAdaptationsConfig{}
	for _, recipe := range doc.Recipes {
		for _, decision := range recipe.Decisions {
			key := recipe.Name + "/" + decision.Name
			if recipe.Name == string(routerconfig.DefaultRecipeName) {
				key = decision.Name
			}
			found[key] = decision.Adaptations
		}
	}
	return found
}

func assertDecisionAdaptations(t *testing.T, merged []byte, want map[string]routerconfig.DecisionAdaptationsConfig) {
	t.Helper()
	got := decisionAdaptations(t, merged)
	var changed []string
	for name := range got {
		if _, known := want[name]; !known {
			changed = append(changed, name)
		}
	}
	for name, value := range want {
		if actual, ok := got[name]; !ok || !reflect.DeepEqual(actual, value) {
			changed = append(changed, name)
		}
	}
	if len(changed) > 0 {
		sort.Strings(changed)
		t.Fatalf("adaptations differ after deploy for decisions %v", changed)
	}
}

func TestMergeDeployPayloadKeepsBaseDecisionAdaptations(t *testing.T) {
	base := `recipes:
  - name: default
    decisions:
      - name: hard_policy
        priority: 10
        adaptations:
          mode: bypass
      - name: plain
        priority: 5
  - name: alpha
    decisions:
      - name: shared
        priority: 1
        adaptations: {mode: observe}
  - name: beta
    decisions:
      - name: shared
        priority: 1
        adaptations:
          adaptation: {candidate_set: decision}
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`
	// A compiled DSL fragment never carries adaptations.
	fragment := `recipes:
  - name: default
    decisions:
      - name: hard_policy
        priority: 20
      - name: plain
        priority: 5
      - name: added
        priority: 1
  - name: alpha
    decisions:
      - name: shared
        priority: 2
  - name: beta
    decisions:
      - name: shared
        priority: 1
        adaptations: {mode: apply}
  - name: gamma
    decisions:
      - name: shared
        priority: 1
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`
	want := map[string]routerconfig.DecisionAdaptationsConfig{
		"hard_policy":  {Mode: routerconfig.DecisionAdaptationModeBypass},
		"plain":        {},
		"added":        {},
		"alpha/shared": {Mode: routerconfig.DecisionAdaptationModeObserve},
		"beta/shared":  {Mode: routerconfig.DecisionAdaptationModeApply},
		"gamma/shared": {},
	}

	for _, mode := range []DeployMode{DeployModeReplace, DeployModeMerge} {
		t.Run(string(mode), func(t *testing.T) {
			merged, err := mergeDeployPayload([]byte(base), DeployRequest{YAML: fragment, Mode: mode})
			if err != nil {
				t.Fatalf("mergeDeployPayload error: %v", err)
			}
			assertDecisionAdaptations(t, merged, want)
		})
	}
}

// decisionBaseFields maps each decision, as recipe/name, to its fields the
// DSL cannot express, as written.
func decisionBaseFields(t *testing.T, raw []byte) map[string]map[string]interface{} {
	t.Helper()
	var doc struct {
		Recipes []struct {
			Name      string                   `yaml:"name"`
			Decisions []map[string]interface{} `yaml:"decisions"`
		} `yaml:"recipes"`
	}
	if err := yaml.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("decode decisions: %v", err)
	}
	found := map[string]map[string]interface{}{}
	for _, recipe := range doc.Recipes {
		for _, decision := range recipe.Decisions {
			fields := map[string]interface{}{}
			for _, field := range dsl.BaseDecisionFields() {
				if value, ok := decision[field]; ok {
					fields[field] = value
				}
			}
			found[fmt.Sprintf("%s/%v", recipe.Name, decision["name"])] = fields
		}
	}
	return found
}

// The Builder imports a config, decompiles it to DSL, compiles it back, and
// deploys the compiled fragment in replace mode.
func TestMergeDeployPayloadReplaceKeepsMaintainedBaseDecisionFields(t *testing.T) {
	repoRoot, err := filepath.Abs(filepath.Join("..", "..", ".."))
	if err != nil {
		t.Fatalf("resolve repo root: %v", err)
	}
	// Immutable release snapshots such as built-in/v0.4 may not parse with the current schema.
	for _, relative := range []string{
		"config/config.yaml",
		"config/recipes/agent/config.yaml",
		"src/semantic-router/pkg/config/testdata/recipes/mom-v1/config.yaml",
	} {
		t.Run(relative, func(t *testing.T) {
			original, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(relative)))
			if err != nil {
				t.Fatalf("read config: %v", err)
			}
			want := decisionAdaptations(t, original)
			if !hasDecisionAdaptations(want) {
				t.Fatalf("%s has no decision adaptations to check", relative)
			}

			cfg, err := routerconfig.ParseYAMLBytes(original)
			if err != nil {
				t.Fatalf("ParseYAMLBytes error: %v", err)
			}
			text, err := dsl.Decompile(cfg)
			if err != nil {
				t.Fatalf("Decompile error: %v", err)
			}
			compiled, errs := dsl.Compile(text)
			if len(errs) > 0 {
				t.Fatalf("Compile errors: %v", errs)
			}
			fragment, err := dsl.EmitRoutingYAMLFromConfig(compiled)
			if err != nil {
				t.Fatalf("EmitRoutingYAMLFromConfig error: %v", err)
			}

			merged, err := mergeDeployPayload(original, DeployRequest{
				YAML:     string(fragment),
				BaseYAML: string(original),
				Mode:     DeployModeReplace,
			})
			if err != nil {
				t.Fatalf("mergeDeployPayload error: %v", err)
			}
			wantFields, gotFields := decisionBaseFields(t, original), decisionBaseFields(t, merged)
			var changed []string
			for name, fields := range wantFields {
				if !reflect.DeepEqual(gotFields[name], fields) {
					changed = append(changed, name)
				}
			}
			if len(changed) > 0 {
				sort.Strings(changed)
				t.Fatalf("base-only fields differ after deploy for decisions %v", changed)
			}
		})
	}
}

func hasDecisionAdaptations(adaptations map[string]routerconfig.DecisionAdaptationsConfig) bool {
	for _, value := range adaptations {
		if !reflect.DeepEqual(value, routerconfig.DecisionAdaptationsConfig{}) {
			return true
		}
	}
	return false
}

// The Builder sends no base for a draft loaded from the Router, so a deploy
// keeps a Global Config change saved after the Builder loaded.
func TestBuilderDeployKeepsGlobalChangeSavedAfterLoad(t *testing.T) {
	dir := t.TempDir()
	configPath := createValidTestConfig(t, dir)
	w := httptest.NewRecorder()
	UpdateGlobalConfigYAMLHandler(configPath, false, dir)(w, httptest.NewRequest(http.MethodPost, "/api/router/config/global/raw",
		strings.NewReader("services:\n  response_api:\n    enabled: false\n")))
	if w.Code != http.StatusOK {
		t.Fatalf("global save = %d %s", w.Code, w.Body.String())
	}

	fragment := "recipes:\n  - name: default\n    decisions:\n      - name: deployed-route\n        priority: 2\n        rules: {operator: AND, conditions: []}\n        modelRefs: [{model: test-model}]\n"
	body, _ := json.Marshal(DeployRequest{YAML: fragment, Mode: DeployModeReplace})
	w = httptest.NewRecorder()
	DeployHandler(configPath, false, dir)(w, httptest.NewRequest(http.MethodPost, "/api/router/config/deploy", bytes.NewReader(body)))
	if w.Code != http.StatusOK {
		t.Fatalf("deploy = %d %s", w.Code, w.Body.String())
	}

	deployed, err := routerconfig.ParseYAMLBytes(mustReadFile(t, configPath))
	if err != nil {
		t.Fatalf("parse deployed config: %v", err)
	}
	if deployed.ResponseAPI.Enabled {
		t.Fatal("deploy reverted global.services.response_api.enabled to true")
	}
	if len(deployed.Decisions) != 1 || deployed.Decisions[0].Name != "deployed-route" || deployed.Decisions[0].Priority != 2 {
		t.Fatalf("decisions = %+v, want only deployed-route at priority 2", deployed.Decisions)
	}
}
