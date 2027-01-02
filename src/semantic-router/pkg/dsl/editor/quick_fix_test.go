package editor

import (
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf16"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/dsl"
)

// An editor slices the source as JavaScript does, in UTF-16 code units, and
// every operation that reports diagnostics has to give it the same offsets.
func TestQuickFixTargetsCountUTF16CodeUnits(t *testing.T) {
	source := "# é 全角 😀 e\u0301\r\nROUTE \"😀\" {\tPRIORITY -5 TIER -1 MODEL \"m\" ALGORITHM statc {} }\r\n" +
		"SIGNAL domain 全 {\n}\n" + // not an identifier: the parser recovers behind it
		"SIGNAL domain math {\n  labels: [\"😀\nmaths\", \"maths\"]\n}\n"
	units := utf16.Encode([]rune(source))
	results := map[string][]DiagnosticJSON{
		"validate": Validate(source).Diagnostics,
		"parse":    Parse(source).Diagnostics,
		"compile":  Compile(source).Diagnostics,
	}
	for operation, diagnostics := range results {
		want := map[string]string{"Set priority to 0": "-5", "Set tier to 0": "-1", `Change to "static"`: "statc", `Change to "math"`: "maths"}
		for _, d := range diagnostics {
			for _, fix := range d.Fixes {
				text, expected := want[fix.Description]
				if !expected {
					continue
				}
				if fix.Target == nil || fix.Target.Text != text {
					continue
				}
				got := string(utf16.Decode(units[fix.Target.Start:fix.Target.End]))
				if got != text {
					t.Errorf("%s: %s: the range holds %q, want %q", operation, fix.Description, got, text)
				}
				delete(want, fix.Description)
			}
		}
		if len(want) != 0 {
			t.Errorf("%s: no target for %v in %+v", operation, want, diagnostics)
		}
	}
}

func TestQuickFixJSON(t *testing.T) {
	encode := func(fix dsl.QuickFix) string {
		diagnostics := convertDiagnostics("ab", []dsl.Diagnostic{{Fix: &fix}})
		encoded, err := json.Marshal(diagnostics[0].Fixes[0])
		if err != nil {
			t.Fatal(err)
		}
		return string(encoded)
	}
	insert := encode(dsl.QuickFix{Description: "d", NewText: "x", Target: &dsl.SourceSpan{}})
	if insert != `{"description":"d","newText":"x","target":{"start":0,"end":0,"text":""}}` {
		t.Errorf("insertion: %s", insert)
	}
	for name, target := range map[string]*dsl.SourceSpan{
		"advice": nil, "behind the source": {Start: 1, End: 3}, "reversed": {Start: 2, End: 1}, "negative": {Start: -1, End: 1},
	} {
		if got := encode(dsl.QuickFix{Description: "d", Target: target}); strings.Contains(got, "target") {
			t.Errorf("%s: %s", name, got)
		}
	}
}
