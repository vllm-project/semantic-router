package dsl

import (
	"strings"
	"testing"
)

// Find: two signals of one type, or two decisions, sharing a name inside one
// recipe pass Validate while the config loader refuses the compiled document
// with "duplicate local name" / "duplicate decision name".
func TestFindDuplicateLocalNamesAreReported(t *testing.T) {
	signals := `RECIPE alpha {
  SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "a" } }
  SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "b" } }
  ROUTE "r" { PRIORITY 10 MODEL "m" }
}
`
	diags, _ := Validate(signals)
	if !reportsDuplicate(t, diags, "dup") {
		t.Fatalf("no diagnostic for the second SIGNAL dup: %v", diags)
	}

	decisions := `RECIPE alpha {
  ROUTE "r" { PRIORITY 10 MODEL "m" }
  ROUTE "r" { PRIORITY 20 MODEL "m" }
}
`
	diags, _ = Validate(decisions)
	if !reportsDuplicate(t, diags, `"r"`) {
		t.Fatalf("no diagnostic for the second ROUTE r: %v", diags)
	}
}

func reportsDuplicate(t *testing.T, diags []Diagnostic, name string) bool {
	t.Helper()
	for _, d := range diags {
		if d.Level == DiagError && strings.Contains(d.Message, name) && strings.Contains(d.Message, "more than once") {
			return true
		}
	}
	return false
}
