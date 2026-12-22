package classification

import (
	"maps"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestVerifiedReplayCaptureLeavesThePIISignalsOutOfRouting(t *testing.T) {
	cfg := &config.RouterConfig{
		GlobalPlugins: []config.DecisionPlugin{{
			Type:          config.DecisionPluginRouterReplay,
			Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": true, "prompt_capture": config.PromptCaptureVerified}),
		}},
		IntelligentRouting: config.IntelligentRouting{
			Signals:   config.Signals{PIIRules: []config.PIIRule{{Name: "personal_data"}}},
			Decisions: []config.Decision{{Name: "everything", Rules: config.RuleCombination{Operator: "AND"}}},
		},
	}
	if err := cfg.LayerPlugins(); err != nil {
		t.Fatal(err)
	}
	classifier := &Classifier{Config: cfg}
	if !classifier.Config.ReplayNeedsPIIEvidence() {
		t.Fatal("verified replay capture reads the PII rules")
	}
	if classifier.getUsedSignals()["pii:personal_data"] {
		t.Fatal("Replay checks the prompt after routing; routing must not evaluate an unreferenced PII signal for it")
	}
}

// A request that matches no decision runs the guard of global.plugins, so
// routing evaluates the signals that guard reads even when every decision
// replaces its rules.
func TestTheDefaultGuardsSignalsAreEvaluatedForRouting(t *testing.T) {
	cfg := &config.RouterConfig{
		GlobalPlugins: []config.DecisionPlugin{{
			Type: config.DecisionPluginResponseGuard,
			Configuration: config.MustStructuredPayload(map[string]interface{}{"rules": []interface{}{
				map[string]interface{}{"when": map[string]interface{}{"type": "pii", "name": "personal_data"}, "action": "block"},
			}}),
		}},
		IntelligentRouting: config.IntelligentRouting{
			Signals: config.Signals{PIIRules: []config.PIIRule{{Name: "personal_data"}}},
			Decisions: []config.Decision{{Name: "open", Rules: config.RuleCombination{Operator: "AND"}, Plugins: []config.DecisionPlugin{{
				Type: config.DecisionPluginResponseGuard, Configuration: config.MustStructuredPayload(map[string]interface{}{"rules": []interface{}{
					map[string]interface{}{"when": map[string]interface{}{"type": "keyword", "name": "open"}, "action": "none"},
				}}),
			}}}},
		},
	}
	if err := cfg.LayerPlugins(); err != nil {
		t.Fatal(err)
	}
	if !(&Classifier{Config: cfg}).getUsedSignals()["pii:personal_data"] {
		t.Fatal("the default guard reads pii(personal_data), and routing does not evaluate it")
	}
}

// A response guard's request conditions can be read alone, whatever case
// their rules' names have, unless one takes the profile's other signals or the
// request's identity to read. Its conditions on the answer are not among them.
func TestResponseGuardSignalsAreItsConditionsOnTheRequest(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.JailbreakRules = []config.JailbreakRule{{Name: "attack"}, {Name: "unsafe_completion", Stage: config.SystemOneStageResponse}}
	cfg.Projections = config.Projections{
		Partitions: []config.ProjectionPartition{{Name: "subject", Members: []string{"law", "other"}}},
		Scores:     []config.ProjectionScore{{Name: "risk", Inputs: []config.ProjectionScoreInput{{Type: "jailbreak", Name: "attack", Weight: 1}}}},
		Mappings:   []config.ProjectionMapping{{Name: "band", Source: "risk", Outputs: []config.ProjectionMappingOutput{{Name: "Risky"}}}},
	}
	classifier := &Classifier{Config: cfg}
	for _, test := range []struct {
		conditions []config.RuleNode
		want       []string
		alone      bool
	}{
		{nil, nil, true},
		{[]config.RuleNode{{Type: "jailbreak", Name: "unsafe_completion"}}, nil, true},
		{[]config.RuleNode{{Type: "keyword", Name: "Regulated"}, {Type: "hallucination", Name: "ungrounded"}}, []string{"keyword:regulated"}, true},
		{[]config.RuleNode{{Type: "projection", Name: "Risky"}}, []string{"projection:risky", "jailbreak:attack"}, false},
		{[]config.RuleNode{{Type: "projection", Name: "Risky"}, {Type: "jailbreak", Name: "attack"}}, []string{"projection:risky", "jailbreak:attack"}, false},
		{[]config.RuleNode{{Type: "domain", Name: "law"}}, []string{"domain:law", "domain:other"}, false},
		{[]config.RuleNode{{Type: "authz", Name: "premium"}}, []string{"authz:premium"}, false},
	} {
		var plugins []config.DecisionPlugin
		if len(test.conditions) > 0 {
			plugins = []config.DecisionPlugin{{Type: config.DecisionPluginResponseGuard, Configuration: config.MustStructuredPayload(config.ResponseGuardPluginConfig{
				Rules: []config.ResponseGuardRule{{When: config.RuleNode{Operator: "AND", Conditions: test.conditions}, Action: config.ResponseGuardBlock}},
			})}}
		}
		want := map[string]bool{}
		for _, key := range test.want {
			want[key] = true
		}
		if got, alone := classifier.ResponseGuardSignals(plugins); !maps.Equal(got, want) || alone != test.alone {
			t.Errorf("ResponseGuardSignals(%+v) = %v, %v; want %v, %v", test.conditions, got, alone, want, test.alone)
		}
	}
}

// A guard over tool results that decisions read only by whether it matches
// does not route by the tool results; one read by value, by label or by a
// projection does, as a systemone rule over them does.
func TestToolResultGuardsAreTheRulesReadOnlyByTheirMatch(t *testing.T) {
	document := func(signals, conditions, projections string) string {
		return `version: v0.5
recipes:
  - name: default
    signals:
` + signals + projections + `    decisions:
      - name: guarded
        priority: 100
        rules: {operator: OR, conditions: [` + conditions + `]}
        modelRefs: [{model: local}]
      - name: fallback
        priority: 1
        rules: {operator: AND}
        modelRefs: [{model: local}]
providers:
  models:
    - name: local
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
`
	}
	const (
		jailbreak = "      jailbreak:\n        - {name: injected, input: {tool_results: true}}\n"
		score     = "    projections:\n      scores:\n        - name: risk\n          method: weighted_sum\n          inputs:\n            - {type: jailbreak, name: injected, weight: 1}\n      mappings:\n        - name: risk_band\n          source: risk\n          outputs:\n            - {name: risky, gte: 0.5}\n"
	)
	for _, test := range []struct {
		name, signals, conditions, projections string
		reads                                  bool
		guards                                 []string
	}{
		{"jailbreak match", jailbreak, "{type: jailbreak, name: injected}", "", false, []string{"jailbreak:injected"}},
		{"pii match", "      pii:\n        - {name: private, input: {tool_results: true}}\n", "{type: pii, name: private}", "", false, []string{"pii:private"}},
		{"jailbreak without tool results", "      jailbreak:\n        - {name: injected}\n", "{type: jailbreak, name: injected}", "", false, nil},
		{"jailbreak by value", jailbreak, "{type: jailbreak, name: injected, predicate: {gte: 0.3}}", "", true, nil},
		{"jailbreak by label", jailbreak, "{type: jailbreak, name: injected, label: benign}", "", true, nil},
		{"jailbreak in a projection", jailbreak, "{type: jailbreak, name: injected}, {type: projection, name: risky}", score, true, nil},
		{"keyword match", "      keywords:\n        - {name: creds, operator: OR, keywords: [\"AKIA\"], input: {tool_results: true}}\n", "{type: keyword, name: creds}", "", false, []string{"keyword:creds"}},
		{"keyword in a projection", "      keywords:\n        - {name: creds, operator: OR, keywords: [\"AKIA\"], input: {tool_results: true}}\n", "{type: projection, name: risky}", strings.ReplaceAll(score, "type: jailbreak, name: injected", "type: keyword, name: creds"), true, nil},
		{"keyword under NOT", jailbreak + "      keywords:\n        - {name: attested, operator: OR, keywords: [\"ATTESTED\"], input: {tool_results: true}}\n", "{type: jailbreak, name: injected}, {operator: NOT, conditions: [{type: keyword, name: attested}]}", "", true, []string{"jailbreak:injected"}},
		{"keyword with a colon in a projection", "      keywords:\n        - {name: \"trust:approved\", operator: OR, keywords: [\"APPROVED\"], input: {tool_results: true}}\n", "{type: projection, name: risky}", strings.ReplaceAll(score, "type: jailbreak, name: injected", "type: keyword, name: \"trust:approved\""), true, nil},
		{"systemone", "      systemone:\n        - name: task\n          question: {type: noul, instructions: \"Is the task done?\"}\n          input: {tool_results: true}\n", "{type: systemone, name: task}", "", true, nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			classifier := recipeClassifier(t, document(test.signals, test.conditions, test.projections), nil)
			if got := classifier.ReadsToolResults(); got != test.reads {
				t.Fatalf("ReadsToolResults() = %v, want %v", got, test.reads)
			}
			guards := classifier.ToolResultGuards()
			if len(guards) != len(test.guards) {
				t.Fatalf("ToolResultGuards() = %v, want %v", guards, test.guards)
			}
			for _, key := range test.guards {
				if !guards[key] {
					t.Fatalf("ToolResultGuards() = %v, want %v", guards, test.guards)
				}
			}
		})
	}
}
