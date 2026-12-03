package config

import (
	"strings"
	"testing"
)

// withholdTestConfig is a recipe whose keyword rules and withhold plugin the
// test fills in; the plugin sits under the recipe unless decisionPlugin is set.
func withholdTestConfig(rules, recipePlugin, decisionPlugin string) string {
	return `version: v0.5
providers:
  defaults: {model: model-a}
  models:
    - name: model-a
      backend_refs: [{name: model-a, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
recipes:
  - name: default
` + recipePlugin + `    signals:
      keywords:
        - name: greeting
          operator: OR
          keywords: ["hello"]
` + rules + `    decisions:
      - name: general
        priority: 10
        rules: {type: keyword, name: greeting}
        modelRefs: [{model: model-a, use_reasoning: false}]
` + decisionPlugin
}

const withholdTestRule = `        - name: credentials
          operator: OR
          method: regex
          case_sensitive: true
          keywords: ['\bAKIA[0-9A-Z]{16}\b']
          input: {tool_results: true, request: false}
`

func withholdRecipePlugin(configuration string) string {
	return "    plugins:\n      - type: withhold\n        configuration: " + configuration + "\n"
}

func TestWithholdPluginLayersFromTheRecipeOntoEveryDecision(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(withholdTestConfig(withholdTestRule,
		withholdRecipePlugin(`{enabled: true, rules: [{type: keyword, name: credentials}]}`), "")))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	for _, withhold := range []*WithholdPluginConfig{WithholdPluginOf(cfg.DefaultPlugins), cfg.Decisions[0].GetWithholdConfig()} {
		if withhold == nil || !withhold.Enabled || len(withhold.Rules) != 1 || withhold.Rules[0].Name != "credentials" {
			t.Fatalf("withhold = %+v, want the recipe's plugin", withhold)
		}
		if withhold.EffectiveNotice() != WithholdDefaultNotice {
			t.Fatalf("notice = %q, want the default", withhold.EffectiveNotice())
		}
	}
}

// A decision that routes to models the operator hosts turns the recipe's
// plugin off for itself and keeps the rest of it.
func TestWithholdPluginIsTurnedOffByADecision(t *testing.T) {
	cfg, err := ParseYAMLBytes([]byte(withholdTestConfig(withholdTestRule,
		withholdRecipePlugin(`{enabled: true, rules: [{type: keyword, name: credentials}], notice: "Withheld."}`),
		"        plugins:\n          - type: withhold\n            configuration: {enabled: false}\n")))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	withhold := cfg.Decisions[0].GetWithholdConfig()
	if withhold == nil || withhold.Enabled || withhold.EffectiveNotice() != "Withheld." {
		t.Fatalf("decision withhold = %+v, want the recipe's plugin, disabled", withhold)
	}
	if !WithholdPluginOf(cfg.DefaultPlugins).Enabled {
		t.Fatal("the decision's override reached the recipe's default plugins")
	}
}

func TestWithholdPluginRefusesRulesItCannotWithholdOn(t *testing.T) {
	rule := func(name, body string) string {
		return "        - name: " + name + "\n" + body
	}
	for name, tc := range map[string]struct{ rules, configuration, want string }{
		"no rules": {
			withholdTestRule, `{enabled: true}`, "rules must name at least one keyword rule",
		},
		"unknown rule": {
			withholdTestRule, `{enabled: true, rules: [{type: keyword, name: missing}]}`, `"missing" names no keyword rule of this recipe`,
		},
		"a rule named twice": {
			withholdTestRule, `{enabled: true, rules: [{type: keyword, name: credentials}, {type: keyword, name: credentials}]}`, `"credentials" is named twice`,
		},
		"not a keyword rule": {
			withholdTestRule, `{enabled: true, rules: [{type: systemone, name: credentials}]}`, `type "systemone" cannot be withheld on`,
		},
		"a rule that does not read tool results": {
			withholdTestRule, `{enabled: true, rules: [{type: keyword, name: greeting}]}`, `keyword rule "greeting" does not read tool results`,
		},
		// A NOR rule matches when nothing was found, which would withhold
		// every clean tool result.
		"a rule that matches on an absence": {
			rule("clean", "          operator: NOR\n          method: regex\n          keywords: ['secret']\n          input: {tool_results: true, request: false}\n"),
			`{enabled: true, rules: [{type: keyword, name: clean}]}`, `keyword rule "clean" does not find text`,
		},
		"a blank notice": {
			withholdTestRule, `{enabled: true, rules: [{type: keyword, name: credentials}], notice: "  "}`, "notice cannot be only whitespace",
		},
		"an unknown field": {
			withholdTestRule, `{enabled: true, rules: [{type: keyword, name: credentials}], placeholder: "x"}`, "placeholder",
		},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := ParseYAMLBytes([]byte(withholdTestConfig(tc.rules, withholdRecipePlugin(tc.configuration), "")))
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseYAMLBytes() error = %v, want it to contain %q", err, tc.want)
			}
		})
	}
}
