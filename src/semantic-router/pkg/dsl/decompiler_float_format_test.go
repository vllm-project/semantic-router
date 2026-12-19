package dsl

import (
	"strings"
	"testing"
)

// Decompiled numbers must stay inside the DSL's number grammar: a float such
// as 0.00001 written with %g or %v becomes 1e-05, which the lexer cannot read.
func TestFormatKeepsSmallFloatsParseable(t *testing.T) {
	const signals = `
SIGNAL keyword reasoning_request_markers { operator: "any" keywords: ["prove"] }
SIGNAL domain math { labels: ["math"] }
SIGNAL domain general { labels: ["other"] }
`
	const scoreAndBands = `
PROJECTION score difficulty_score {
  method: "weighted_sum"
  inputs: [%s]
}

PROJECTION mapping difficulty_band {
  source: "difficulty_score"
  method: "threshold_bands"
  %s
}
`
	for _, tc := range []struct {
		name  string
		input string
		want  []string
	}{
		{
			name:  "language threshold",
			input: `SIGNAL language en { description: "English" threshold: 0.00001 }`,
			want:  []string{"threshold: 0.00001"},
		},
		{
			name:  "keyword bm25 threshold",
			input: `SIGNAL keyword k { operator: "any" keywords: ["a"] method: "bm25" bm25_threshold: 0.00001 }`,
			want:  []string{"bm25_threshold: 0.00001"},
		},
		{
			name:  "keyword ngram threshold",
			input: `SIGNAL keyword k { operator: "any" keywords: ["a"] method: "ngram" ngram_threshold: 0.00001 }`,
			want:  []string{"ngram_threshold: 0.00001"},
		},
		{
			name: "projection weight, match, miss and bands",
			input: signals + strings.Replace(strings.Replace(scoreAndBands,
				"%s", `{ type: "keyword", name: "reasoning_request_markers", weight: 0.00005, match: 0.00003, miss: 0.00004 }`, 1),
				"%s", `outputs: [{ name: "low", lt: 0.00002 }, { name: "mid", gte: 0.00002, lte: 0.00006 }, { name: "high", gt: 0.00006 }]`, 1),
			want: []string{"weight: 0.00005", "match: 0.00003", "miss: 0.00004", "lt: 0.00002", "gte: 0.00002", "lte: 0.00006", "gt: 0.00006"},
		},
		{
			name: "projection calibration slope",
			input: signals + strings.Replace(strings.Replace(scoreAndBands,
				"%s", `{ type: "keyword", name: "reasoning_request_markers", weight: 0.5 }`, 1),
				"%s", `calibration: { method: "sigmoid_distance", slope: 0.00007 }
  outputs: [{ name: "low", lt: 0.5 }, { name: "high", gte: 0.5 }]`, 1),
			want: []string{"slope: 0.00007"},
		},
		{
			name: "partition temperature",
			input: signals + `
PROJECTION partition domain_taxonomy {
  semantics: "softmax_exclusive"
  temperature: 0.00001
  members: ["math", "general"]
  default: "general"
}`,
			want: []string{"temperature: 0.00001"},
		},
		{
			name:  "route model weight",
			input: signals + `ROUTE r { PRIORITY 100 WHEN domain("math") MODEL "m:1b" (weight = 0.00001), "m:7b" (weight = 0.99999) }`,
			want:  []string{"weight = 0.00001", "weight = 0.99999"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			formatted, err := Format(tc.input)
			if err != nil {
				t.Fatalf("Format: %v", err)
			}
			if _, errs := Parse(formatted); len(errs) > 0 {
				t.Fatalf("Parse(Format(input)) failed: %v\n%s", errs, formatted)
			}
			for _, want := range tc.want {
				if !strings.Contains(formatted, want) {
					t.Errorf("Format output lacks %q:\n%s", want, formatted)
				}
			}
		})
	}
}
