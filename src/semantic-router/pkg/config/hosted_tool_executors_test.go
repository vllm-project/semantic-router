package config

import (
	"slices"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

const hostedToolExecutorsDocument = `version: v0.5
providers:
  defaults: {model: chat}
  models:
    - name: chat
      backend_refs: [{name: chat, endpoint: 127.0.0.1:8000, protocol: http, provider: vllm}]
    - name: searcher
      api_format: messages
      backend_refs: [{name: searcher, endpoint: 127.0.0.1:8001, protocol: http, provider: anthropic-compatible}]
global:
  router:
    hosted_tool_executors: [searcher, chat]
recipes:
  - name: agent
    hosted_tool_executors: [chat]
    decisions:
      - name: inherits
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: chat}]
      - name: private
        hosted_tool_executors: []
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: chat}]
  - name: plain
    decisions:
      - name: plain
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: chat}]
entrypoints:
  - {model_names: [auto], recipe: agent, default: true}
  - {model_names: [plain], recipe: plain}
`

func recipeDecision(t *testing.T, cfg *RouterConfig, recipe RecipeName, decision string) (*RoutingRecipe, *Decision) {
	t.Helper()
	for i := range cfg.Recipes {
		if cfg.Recipes[i].Name != recipe {
			continue
		}
		for j := range cfg.Recipes[i].Profile.Decisions {
			if cfg.Recipes[i].Profile.Decisions[j].Name == decision {
				return &cfg.Recipes[i], &cfg.Recipes[i].Profile.Decisions[j]
			}
		}
	}
	t.Fatalf("no decision %s in recipe %s", decision, recipe)
	return nil, nil
}

// A decision's executors replace its recipe's, a recipe's replace
// global.router's, and an empty list names none; each list keeps its order,
// and the document exports as written.
func TestHostedToolExecutorsFor(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(hostedToolExecutorsDocument))
	if err != nil {
		t.Fatal(err)
	}
	exported, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	reparsed, err := ParseYAMLBytes(exported)
	if err != nil {
		t.Fatalf("the export does not load: %v\n%s", err, exported)
	}
	for name, loaded := range map[string]*RouterConfig{"document": cfg, "export": reparsed} {
		for _, tc := range []struct {
			recipe   RecipeName
			decision string
			want     []string
		}{
			{"agent", "inherits", []string{"chat"}},
			{"agent", "private", []string{}},
			{"plain", "plain", []string{"searcher", "chat"}},
		} {
			recipe, decision := recipeDecision(t, loaded, tc.recipe, tc.decision)
			if got := loaded.HostedToolExecutorsFor(recipe, decision); !slices.Equal(got, tc.want) || got == nil {
				t.Errorf("%s %s/%s: executors = %#v, want %#v", name, tc.recipe, tc.decision, got, tc.want)
			}
		}
	}
}

// An executor must name a model the document declares, at each level.
func TestHostedToolExecutorsNameDeclaredModels(t *testing.T) {
	for _, tc := range []struct{ from, to, want string }{
		{"hosted_tool_executors: [searcher, chat]", "hosted_tool_executors: [searcher, nope]", `global.router.hosted_tool_executors[1] references unknown model "nope"`},
		{"    hosted_tool_executors: [chat]", "    hosted_tool_executors: [nope]", `recipes[agent].hosted_tool_executors[0] references unknown model "nope"`},
		{"        hosted_tool_executors: []", "        hosted_tool_executors: [nope]", `recipes[agent].decisions[private].hosted_tool_executors[0] references unknown model "nope"`},
	} {
		_, err := ParseYAMLBytes([]byte(strings.Replace(hostedToolExecutorsDocument, tc.from, tc.to, 1)))
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("err = %v, want %s", err, tc.want)
		}
	}
}
