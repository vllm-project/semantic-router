package decision

import "testing"

func TestMatchedDomainName(t *testing.T) {
	cases := []struct {
		rules []string
		want  string
	}{
		{[]string{"domain:math"}, "math"},
		{[]string{"domain:stem:physics"}, "stem"},
		{[]string{"Domain:math"}, "math"},
		{[]string{"DOMAIN:stem:physics"}, "stem"},
		{[]string{" domain :math"}, "math"},
		{[]string{"keyword:urgent", "domain:law"}, "law"},
		{[]string{"keyword:domain", "systemone:domainish:x"}, ""},
		{nil, ""},
	}
	for _, tc := range cases {
		if got := MatchedDomainName(tc.rules); got != tc.want {
			t.Errorf("MatchedDomainName(%q) = %q, want %q", tc.rules, got, tc.want)
		}
	}
}
