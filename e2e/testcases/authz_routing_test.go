package testcases

import (
	"net/http"
	"testing"
)

func TestAuthzRoutingCorpusResolvesEveryToken(t *testing.T) {
	cases, err := loadSignalRoutingCases("testdata/authz_routing_cases.json")
	if err != nil {
		t.Fatal(err)
	}
	tokens := map[string][]byte{
		"admin":   []byte("admin-token"),
		"premium": []byte("premium-token"),
		"free":    []byte("free-token"),
		"unbound": []byte("unbound-token"),
	}
	resolved, err := resolveAuthzTokens(cases, tokens)
	if err != nil {
		t.Fatal(err)
	}
	positives, negatives := 0, 0
	for _, c := range resolved {
		if c.Headers["Authorization"] == "" || c.Headers["Authorization"] == "Bearer " {
			t.Fatalf("case %q sends no token", c.Name)
		}
		if c.ShouldMatch {
			positives++
		} else {
			negatives++
		}
	}
	if positives == 0 || negatives == 0 {
		t.Fatalf("corpus has %d positive and %d negative cases, want both", positives, negatives)
	}
	if cases[0].Headers["Authorization"] != "Bearer {{token:admin}}" {
		t.Fatal("resolving tokens changed the loaded cases")
	}

	delete(tokens, "unbound")
	if _, err := resolveAuthzTokens(cases, tokens); err == nil {
		t.Fatal("resolved a case whose token the secret lacks")
	}
}

func TestNoRuleMatchedRequiresTraceWhenAsked(t *testing.T) {
	withTrace := http.Header{}
	withTrace.Set(traceHeader, "algorithm=static")
	tests := []struct {
		name         string
		header       http.Header
		matched      string
		requireTrace bool
		want         bool
	}{
		{name: "trace without match", header: withTrace, requireTrace: true, want: true},
		{name: "trace with match", header: withTrace, matched: "admin", requireTrace: true},
		{name: "missing trace required", header: http.Header{}, requireTrace: true},
		{name: "missing trace not required", header: http.Header{}, want: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, reason := noRuleMatched(tc.header, tc.matched, tc.requireTrace)
			if got != tc.want {
				t.Fatalf("noRuleMatched = %v (%s), want %v", got, reason, tc.want)
			}
		})
	}
}
