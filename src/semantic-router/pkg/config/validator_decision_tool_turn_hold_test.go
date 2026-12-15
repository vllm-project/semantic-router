package config

import (
	"strings"
	"testing"
)

// A tool_turn_hold needs a bound within [1, 32], models to hold, and a
// decision that answers with one.
func TestValidateDecisionToolTurnHolds(t *testing.T) {
	configWith := func(decisionYAML string) string {
		return `
version: v0.5
providers:
  defaults:
    model: worker
  models:
    - name: worker
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
    - name: premium
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
recipes:
  - name: default
    signals:
      conversation:
        - name: repeated_reads
          feature:
            type: count
            source:
              type: repeated_tool_result
          predicate:
            gte: 2
    decisions:
      - name: escalate
        priority: 200
` + decisionYAML
	}
	for _, tc := range []struct {
		name     string
		decision string
		want     string
	}{
		{
			name: "a hold within its bound is accepted",
			decision: `        rules: {type: conversation, name: repeated_reads}
        modelRefs:
          - model: premium
        tool_turn_hold:
          steps: 6
`,
		},
		{
			name: "a hold without steps is rejected",
			decision: `        rules: {type: conversation, name: repeated_reads}
        modelRefs:
          - model: premium
        tool_turn_hold: {}
`,
			want: "steps must be within [1, 32]",
		},
		{
			name: "a hold above its bound is rejected",
			decision: `        rules: {type: conversation, name: repeated_reads}
        modelRefs:
          - model: premium
        tool_turn_hold:
          steps: 33
`,
			want: "steps must be within [1, 32]",
		},
		{
			name: "a hold with no model is rejected",
			decision: `        rules: {type: conversation, name: repeated_reads}
        tool_turn_hold:
          steps: 6
`,
			want: "lists no modelRefs to hold",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseYAMLBytes([]byte(configWith(tc.decision)))
			if tc.want == "" {
				if err != nil {
					t.Fatalf("ParseYAMLBytes() error = %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseYAMLBytes() error = %v, want %q", err, tc.want)
			}
		})
	}
}
