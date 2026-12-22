package extproc

import "testing"

func TestExtractDecisionCategory(t *testing.T) {
	tests := []struct {
		name  string
		rules []string
		want  string
	}{
		{name: "plain domain", rules: []string{"domain:stem"}, want: "stem"},
		{name: "labelled domain", rules: []string{"domain:stem:physics"}, want: "stem"},
		{name: "mixed-case type", rules: []string{"Domain:math"}, want: "math"},
		{name: "mixed-case type with label", rules: []string{"DOMAIN:math:algebra"}, want: "math"},
		{name: "non-domain first", rules: []string{"keyword:urgent", "domain:stem:physics"}, want: "stem"},
		{name: "no domain rule", rules: []string{"keyword:urgent"}, want: ""},
		{name: "no rules", rules: nil, want: ""},
		{name: "empty domain name skipped", rules: []string{"domain::physics", "domain:stem"}, want: "stem"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := extractDecisionCategory(tt.rules); got != tt.want {
				t.Fatalf("extractDecisionCategory(%q) = %q, want %q", tt.rules, got, tt.want)
			}
		})
	}
}
