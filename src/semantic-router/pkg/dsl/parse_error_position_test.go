package dsl

import (
	"strings"
	"testing"
)

// Find: an error in a block below the first is reported at the line the block
// was parsed from, not at its line inside that block, and the diagnostic
// carries no position.
func TestFindParseErrorNamesTheFileLine(t *testing.T) {
	source := "SIGNAL domain first {}\n" + strings.Repeat("# filler\n", 10) +
		"ROUTE r {\n  PRIORITY 1\n  MODEL \"m\"\n  ALGORITHM ??\n}\n"
	// The lexer error sits on line 15; as the only block it is line 4.

	diags, _ := Validate(source)
	for _, d := range diags {
		if !strings.Contains(d.Message, "invalid input") {
			continue
		}
		if !strings.HasPrefix(d.Message, "15:") {
			t.Fatalf("error reported as %q, want it at the file's line 15", d.Message)
		}
		if d.Pos.Line != 15 {
			t.Fatalf("diagnostic position = %d:%d, want line 15", d.Pos.Line, d.Pos.Column)
		}
		return
	}
	t.Fatalf("no lexer diagnostic in %v", diags)
}
