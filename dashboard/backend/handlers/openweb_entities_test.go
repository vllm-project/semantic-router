package handlers

import "testing"

// Issue #9449: directly fetched pages must return decoded text, like the Jina Reader path.
func TestCleanHTMLContentDecodesCharacterReferences(t *testing.T) {
	page := `<html><head><title>Tom &amp; Jerry&#39;s &quot;Guide&quot;</title></head><body><p>Use&nbsp;x &lt; 10 &amp;&amp; y &gt; 2 &mdash; caf&eacute; &#x4E2D;&#25991;</p></body></html>`
	title, content := cleanHTMLContent(page)
	if want := `Tom & Jerry's "Guide"`; title != want {
		t.Errorf("title = %q, want %q", title, want)
	}
	if want := "Tom & Jerry's \"Guide\" Use x < 10 && y > 2 — café 中文"; content != want {
		t.Errorf("content = %q, want %q", content, want)
	}
}

func TestCleanHTMLContentKeepsEscapedTagsAsText(t *testing.T) {
	_, content := cleanHTMLContent(`<body><p>Use &lt;b&gt; for bold</p></body>`)
	if want := "Use <b> for bold"; content != want {
		t.Errorf("content = %q, want %q", content, want)
	}
}
