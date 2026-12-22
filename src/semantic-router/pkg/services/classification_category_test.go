package services

import "testing"

func TestEvalDecisionCategory(t *testing.T) {
	tests := []struct {
		name  string
		rules []string
		want  string
	}{
		{name: "plain domain", rules: []string{"domain:stem"}, want: "stem"},
		{name: "labelled domain", rules: []string{"domain:stem:physics"}, want: "stem"},
		{name: "mixed-case type", rules: []string{"Domain:math"}, want: "math"},
		{name: "mixed-case type with label", rules: []string{"DOMAIN:math:algebra"}, want: "math"},
		{name: "no domain rule", rules: []string{"keyword:urgent"}, want: ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := evalDecisionCategory(tt.rules); got != tt.want {
				t.Fatalf("evalDecisionCategory(%q) = %q, want %q", tt.rules, got, tt.want)
			}
		})
	}
}
