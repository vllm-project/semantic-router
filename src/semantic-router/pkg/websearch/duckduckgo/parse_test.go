package duckduckgo

import (
	"net/url"
	"testing"
)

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

// Issue #10452: result links are read from raw HTML attributes, so a direct
// URL that contains &amp; must be unescaped before it is returned.
func TestParseResultsUnescapesDirectLinkEntities(t *testing.T) {
	tests := []struct {
		name string
		href string
		want string
	}{
		{
			name: "escaped direct URL",
			href: `https://example.org/search?q=router&amp;page=2`,
			want: `https://example.org/search?q=router&page=2`,
		},
		{
			name: "unescaped direct URL",
			href: `https://example.org/search?q=router&page=2`,
			want: `https://example.org/search?q=router&page=2`,
		},
		{
			name: "encoded DuckDuckGo redirect",
			href: `//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fsearch%3Fq%3Drouter%26page%3D2`,
			want: `https://example.org/search?q=router&page=2`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			page := `<a class="result__a" href="` + tt.href + `">Example</a>`
			got := parseResults(page, 1, t.Logf)
			if len(got) != 1 {
				t.Fatalf("results = %+v, want 1 result", got)
			}
			if got[0].URL != tt.want {
				t.Fatalf("URL = %q, want %q", got[0].URL, tt.want)
			}
			parsed, err := url.Parse(got[0].URL)
			if err != nil {
				t.Fatalf("url.Parse(%q): %v", got[0].URL, err)
			}
			if page := parsed.Query().Get("page"); page != "2" {
				t.Fatalf("Query().Get(\"page\") = %q, want %q", page, "2")
			}
		})
	}
}
