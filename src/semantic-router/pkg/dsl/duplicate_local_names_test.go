package dsl

import (
	"fmt"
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

func TestDuplicateLocalNamesTrimWhitespace(t *testing.T) {
	for _, scope := range []struct {
		name   string
		wrap   string
		second Position
		first  Position
	}{
		{"root", "%s\n%s", Position{Line: 2, Column: 1}, Position{Line: 1, Column: 1}},
		{"recipe", "RECIPE alpha {\n  %s\n  %s\n}", Position{Line: 3, Column: 3}, Position{Line: 2, Column: 3}},
	} {
		for _, kind := range []struct {
			name   string
			first  string
			second string
		}{
			{"signal", `SIGNAL metadata "%s" { key: "tenant" predicate: { equals: "a" } }`, `SIGNAL metadata "%s" { key: "tenant" predicate: { equals: "b" } }`},
			{"route", `ROUTE "%s" { PRIORITY 10 MODEL "m" }`, `ROUTE "%s" { PRIORITY 20 MODEL "m" }`},
		} {
			for _, whitespace := range []struct {
				name  string
				value string
			}{
				{"trailing", "dup "},
				{"leading_unicode", "\u2003dup"},
			} {
				t.Run(scope.name+"/"+kind.name+"/"+whitespace.name, func(t *testing.T) {
					input := fmt.Sprintf(scope.wrap, fmt.Sprintf(kind.first, "dup"), fmt.Sprintf(kind.second, whitespace.value))
					diags, errs := Validate(input)
					if len(errs) != 0 {
						t.Fatalf("unexpected parse errors: %v", errs)
					}
					for _, d := range diags {
						if d.Level == DiagError &&
							strings.Contains(d.Message, fmt.Sprintf("%q is declared more than once", whitespace.value)) &&
							strings.Contains(d.Message, "first declaration at "+scope.first.String()) &&
							d.Pos == scope.second {
							return
						}
					}
					t.Fatalf("expected duplicate diagnostic preserving second declaration name and position: %v", diags)
				})
			}
		}
	}
}

func TestTrimmedLocalNamesAreIndependentAcrossScopesAndSignalTypes(t *testing.T) {
	input := `SIGNAL metadata "dup" { key: "tenant" predicate: { equals: "a" } }
SIGNAL keyword "dup " { operator: "any" keywords: ["secret"] }
ROUTE "r" { PRIORITY 10 MODEL "m" }
RECIPE alpha {
  SIGNAL metadata "dup " { key: "tenant" predicate: { equals: "b" } }
  ROUTE "r " { PRIORITY 10 MODEL "m" }
}
RECIPE beta {
  SIGNAL metadata " dup" { key: "tenant" predicate: { equals: "c" } }
  ROUTE " r" { PRIORITY 10 MODEL "m" }
}`
	diags, errs := Validate(input)
	if len(errs) != 0 {
		t.Fatalf("unexpected parse errors: %v", errs)
	}
	if reportsDuplicate(t, diags, "dup") || reportsDuplicate(t, diags, "r") {
		t.Fatalf("independent scopes and signal types must not conflict: %v", diags)
	}
}
