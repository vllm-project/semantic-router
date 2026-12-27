package duckduckgo

import "testing"

// Issue #9654: DuckDuckGo bolds every query term, so text usually sits
// between bold runs; the snippet must keep its whole text.
func TestParseResultsSnippetWithBoldRuns(t *testing.T) {
	tests := []struct {
		name    string
		snippet string
		want    string
	}{
		{
			name:    "text between bold runs",
			snippet: `In <b>Go</b>, the &quot;<b>regexp</b>&quot; package`,
			want:    `In Go, the "regexp" package`,
		},
		{
			name:    "bold next to punctuation",
			snippet: `Use <b>regexp</b>.Compile or (<b>regexp</b>) directly`,
			want:    `Use regexp.Compile or (regexp) directly`,
		},
		{
			name:    "adjacent bold runs",
			snippet: `<b>Go</b><b>lang</b> router`,
			want:    `Golang router`,
		},
		{
			name:    "plain snippet",
			snippet: `No bold here`,
			want:    `No bold here`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			page := `<a class="result__a" href="https://a.example">A</a>` +
				`<a class="result__snippet">` + tt.snippet + `</a>`
			got := parseResults(page, 10, t.Logf)
			if len(got) != 1 {
				t.Fatalf("results = %+v, want 1 result", got)
			}
			if got[0].Snippet != tt.want {
				t.Fatalf("Snippet = %q, want %q", got[0].Snippet, tt.want)
			}
		})
	}
}
