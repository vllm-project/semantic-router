package config

import (
	"strings"
	"testing"
)

func systemPromptDecision(mode string, refs ...ModelRef) *Decision {
	return &Decision{
		Name: "coding",
		Plugins: []DecisionPlugin{{
			Type: DecisionPluginSystemPrompt,
			Configuration: MustStructuredPayload(map[string]interface{}{
				"system_prompt": "You are a coding assistant.",
				"mode":          mode,
			}),
		}},
		ModelRefs: refs,
	}
}

func TestValidateModelRefSystemPrompts(t *testing.T) {
	off := false
	for _, tc := range []struct {
		name     string
		decision *Decision
		wantErr  string
	}{
		{
			name:     "no model ref sets a prompt",
			decision: systemPromptDecision(SystemPromptModeReplace, ModelRef{Model: "a"}, ModelRef{Model: "b"}),
		},
		{
			name: "insert prompts per model",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "Answer with a diff."}},
				ModelRef{Model: "general"},
				ModelRef{Model: "quiet", SystemPrompt: &SystemPromptPluginConfig{Enabled: &off}},
			),
		},
		{
			name: "every candidate replaces",
			decision: systemPromptDecision(SystemPromptModeReplace,
				ModelRef{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "Answer with a diff."}},
				ModelRef{Model: "general"},
			),
		},
		{
			name: "one replaces, one keeps the client's instructions",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{Mode: SystemPromptModeReplace}},
				ModelRef{Model: "general"},
			),
			wantErr: `the system_prompt of "coder" replaces the client's instructions, and the one of "general" keeps them`,
		},
		{
			name: "a disabled prompt after a replace",
			decision: systemPromptDecision(SystemPromptModeReplace,
				ModelRef{Model: "coder"},
				ModelRef{Model: "quiet", SystemPrompt: &SystemPromptPluginConfig{Enabled: &off}},
			),
			wantErr: "every model's must",
		},
		{
			name: "unknown mode",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{Mode: "append"}},
			),
			wantErr: "modelRefs[0].system_prompt.mode must be insert or replace",
		},
		{
			name: "one candidate, two prompts",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "coder", ModelReasoningControl: ModelReasoningControl{ReasoningEffort: "low"}, SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "one"}},
				ModelRef{Model: "coder", ModelReasoningControl: ModelReasoningControl{ReasoningEffort: "high"}, SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "two"}},
			),
			wantErr: `dispatches as "coder" must give it the same system_prompt`,
		},
		{
			name: "two models, one adapter, two prompts",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "a", LoRAName: "x", SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "one"}},
				ModelRef{Model: "b", LoRAName: "x", SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "two"}},
			),
			wantErr: `dispatches as "x"`,
		},
		{
			name: "every model ref replaces, the plugin inserts",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{Mode: SystemPromptModeReplace}},
			),
			wantErr: "and the decision's system_prompt plugin keeps them",
		},
		{
			name: "an empty block",
			decision: systemPromptDecision(SystemPromptModeInsert,
				ModelRef{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{}},
			),
			wantErr: "modelRefs[0].system_prompt sets no field",
		},
		{
			name: "candidate iteration models take none",
			decision: &Decision{
				Name: "coding",
				CandidateIterations: []CandidateIterationConfig{{
					Models: []ModelRef{{Model: "coder", SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "x"}}},
				}},
			},
			wantErr: "candidateIterations: system_prompt",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateModelRefSystemPrompts(tc.decision)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %v, want %q", err, tc.wantErr)
			}
		})
	}
}

// The model ref is the last layer: global.plugins, the recipe's and the
// decision's system_prompt merge first, and the ref's fields over them.
func TestModelRefSystemPromptIsTheLastPluginLayer(t *testing.T) {
	global := []DecisionPlugin{{Type: DecisionPluginSystemPrompt, Configuration: MustStructuredPayload(map[string]interface{}{
		"system_prompt": "global", "mode": SystemPromptModeReplace, "enabled": true,
	})}}
	recipe := []DecisionPlugin{{Type: DecisionPluginSystemPrompt, Configuration: MustStructuredPayload(map[string]interface{}{
		"system_prompt": "recipe",
	})}}
	declared := []DecisionPlugin{{Type: DecisionPluginSystemPrompt, Configuration: MustStructuredPayload(map[string]interface{}{
		"system_prompt": "decision",
	})}}
	defaults, err := layerPlugins(global, recipe)
	if err != nil {
		t.Fatal(err)
	}
	effective, err := layerPlugins(defaults, declared)
	if err != nil {
		t.Fatal(err)
	}
	plugin := SystemPromptPluginOf(effective)
	off := false
	for _, tc := range []struct {
		ref      *SystemPromptPluginConfig
		text     string
		mode     string
		disabled bool
	}{
		{ref: nil, text: "decision", mode: SystemPromptModeReplace},
		{ref: &SystemPromptPluginConfig{SystemPrompt: "model"}, text: "model", mode: SystemPromptModeReplace},
		{ref: &SystemPromptPluginConfig{Mode: SystemPromptModeInsert}, text: "decision", mode: SystemPromptModeInsert},
		{ref: &SystemPromptPluginConfig{Enabled: &off}, text: "decision", mode: SystemPromptModeReplace, disabled: true},
	} {
		got := CandidateSystemPrompt(plugin, &ModelRef{Model: "m", SystemPrompt: tc.ref})
		if got.SystemPrompt != tc.text || got.EffectiveMode() != tc.mode || got.Applies() == tc.disabled {
			t.Fatalf("ref %+v: got %+v", tc.ref, got)
		}
	}
}

func TestCallerDecisionRefusesAModelRefSystemPrompt(t *testing.T) {
	decision := Decision{ModelRefs: []ModelRef{
		{Model: "a"},
		{Model: "b", SystemPrompt: &SystemPromptPluginConfig{SystemPrompt: "x"}},
	}}
	if prompt := decisionCallerPrompt(decision); !prompt.IsEnabled() || prompt.SystemPrompt != "x" {
		t.Fatalf("caller prompt %+v", prompt)
	}
	if prompt := decisionCallerPrompt(Decision{ModelRefs: []ModelRef{{Model: "a"}}}); prompt.IsEnabled() {
		t.Fatalf("caller prompt %+v", prompt)
	}
	off := false
	everyRefOff := *systemPromptDecision(SystemPromptModeInsert,
		ModelRef{Model: "a", SystemPrompt: &SystemPromptPluginConfig{Enabled: &off}})
	if prompt := decisionCallerPrompt(everyRefOff); prompt.IsEnabled() {
		t.Fatalf("no model receives a prompt, got %+v", prompt)
	}
}
