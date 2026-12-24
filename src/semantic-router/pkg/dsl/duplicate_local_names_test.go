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

func TestDuplicateTopLevelNamesAreReported(t *testing.T) {
	for _, tc := range []struct {
		name      string
		input     string
		localName string
	}{
		{"signal", `SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "a" } }
SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "b" } }
ROUTE "r" { PRIORITY 10 MODEL "m" }`, "dup"},
		{"route", `ROUTE "r" { PRIORITY 10 MODEL "m" }
ROUTE "r" { PRIORITY 20 MODEL "m" }`, `"r"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			diags, parseErrs := Validate(tc.input)
			if len(parseErrs) != 0 {
				t.Fatalf("unexpected parse errors: %v", parseErrs)
			}
			if !reportsDuplicate(t, diags, tc.localName) {
				t.Fatalf("no duplicate diagnostic: %v", diags)
			}
		})
	}
}

func TestDuplicateLocalNamesAreIndependentAcrossScopes(t *testing.T) {
	input := `SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "a" } }
ROUTE "r" { PRIORITY 10 MODEL "m" }
RECIPE alpha {
  SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "b" } }
  ROUTE "r" { PRIORITY 10 MODEL "m" }
}
RECIPE beta {
  SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "c" } }
  ROUTE "r" { PRIORITY 10 MODEL "m" }
}`
	diags, parseErrs := Validate(input)
	if len(parseErrs) != 0 {
		t.Fatalf("unexpected parse errors: %v", parseErrs)
	}
	if reportsDuplicate(t, diags, "dup") || reportsDuplicate(t, diags, `"r"`) {
		t.Fatalf("different recipe scopes must not conflict: %v", diags)
	}
}
