package dsl

import (
	"fmt"
	"strings"
	"testing"
)

// The parser must report the actual file position both when recovery has a
// valid declaration to retain and when the only declaration fails to parse.
func TestFindParseErrorNamesTheFileLine(t *testing.T) {
	for _, tc := range []struct {
		name   string
		prefix string
		line   int
	}{
		{"mixed blocks", "SIGNAL domain first {}\n" + strings.Repeat("# filler\n", 10), 15},
		{"broken route only", "\n\n", 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			source := tc.prefix +
				"ROUTE r {\n  PRIORITY 1\n  MODEL \"m\"\n  ALGORITHM ??\n}\n"
			diags, _ := Validate(source)
			for _, d := range diags {
				if !strings.Contains(d.Message, "invalid input") {
					continue
				}
				if !strings.HasPrefix(d.Message, fmt.Sprintf("%d:13:", tc.line)) {
					t.Fatalf("error reported as %q, want %d:13", d.Message, tc.line)
				}
				if d.Pos.Line != tc.line || d.Pos.Column != 13 {
					t.Fatalf("diagnostic position = %d:%d, want %d:13", d.Pos.Line, d.Pos.Column, tc.line)
				}
				return
			}
			t.Fatalf("no lexer diagnostic in %v", diags)
		})
	}
}
