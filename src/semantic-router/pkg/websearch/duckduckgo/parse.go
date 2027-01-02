package duckduckgo

import (
	"html"
	"net/url"
	"regexp"
	"strings"

	xhtml "golang.org/x/net/html"
)

// The HTML page has no stable API. These patterns match the result markup
// DuckDuckGo serves today; parseSimpleResults is the fallback when the
// primary patterns stop matching.
var (
	linkPattern = regexp.MustCompile(`<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>([^<]*)</a>`)
	// The snippet body is text interleaved with inline tags (DuckDuckGo
	// bolds every query term, so text usually sits between <b> runs). The
	// tag alternative excludes the closing </a> so the body cannot run
	// past the end of the snippet into the following results.
	snippetPattern         = regexp.MustCompile(`<a[^>]*class="result__snippet"[^>]*>([^<]*(?:<(?:[^>/][^>]*|/(?:[^a>]|a[^>])[^>]*)>[^<]*)*)</a>`)
	snippetAltPattern      = regexp.MustCompile(`class="result__snippet"[^>]*>([^<]+)`)
	uddgPattern            = regexp.MustCompile(`uddg=([^&"]+)`)
	titlePattern           = regexp.MustCompile(`result__a[^>]*>([^<]+)`)
	snippetFallbackPattern = regexp.MustCompile(`result__snippet[^>]*>([^<]+)`)
	resultAnchorPattern    = regexp.MustCompile(`class="[^"]*\bresult__a\b`)
	htmlTagPattern         = regexp.MustCompile(`<[^>]*>`)
	whitespacePattern      = regexp.MustCompile(`\s+`)
)

// parseResults extracts up to maxResults hits from a DuckDuckGo HTML page.
// Hits whose URL is not plain http(s), or that point back at DuckDuckGo, are
// dropped. logf receives content-free diagnostics only.
func parseResults(page string, maxResults int, logf func(string, ...any)) []Result {
	var results []Result

	linkMatches := linkPattern.FindAllStringSubmatchIndex(page, -1)

	for i := 0; i < len(linkMatches) && len(results) < maxResults; i++ {
		match := linkMatches[i]
		title := cleanExtraWhitespace(html.UnescapeString(strings.TrimSpace(page[match[4]:match[5]])))

		actualURL := extractActualURL(page[match[2]:match[3]])
		if actualURL == "" {
			continue
		}
		if !isValidURL(actualURL) {
			logf("Skipping invalid search-result URL (url_bytes=%d)", len(actualURL))
			continue
		}
		if isDuckDuckGoURL(actualURL) {
			continue
		}

		// A result's snippet sits between its link and the next result__a
		// anchor, so a result without one gets "" rather than its neighbour's,
		// even when that neighbour's link does not match linkPattern.
		end := len(page)
		if next := resultAnchorPattern.FindStringIndex(page[match[1]:]); next != nil {
			end = match[1] + next[0]
		}
		snippet := extractSnippet(page[match[1]:end])

		results = append(results, Result{
			Title:   title,
			URL:     actualURL,
			Snippet: snippet,
			Domain:  extractDomain(actualURL),
		})
	}

	if len(results) == 0 {
		results = parseSimpleResults(page, maxResults)
	}
	return results
}

// parseSimpleResults splits the page into result blocks and reads each with
// looser patterns. It is used only when the primary patterns found nothing.
func parseSimpleResults(page string, maxResults int) []Result {
	var results []Result

	blocks := strings.Split(page, "result__body")
	for i, block := range blocks {
		if i == 0 {
			continue
		}
		if len(results) >= maxResults {
			break
		}

		urlMatch := uddgPattern.FindStringSubmatch(block)
		if len(urlMatch) < 2 {
			continue
		}
		actualURL, _ := url.QueryUnescape(urlMatch[1])
		if actualURL == "" || isDuckDuckGoURL(actualURL) || !isValidURL(actualURL) {
			continue
		}

		title := ""
		if titleMatch := titlePattern.FindStringSubmatch(block); len(titleMatch) > 1 {
			title = html.UnescapeString(strings.TrimSpace(titleMatch[1]))
		}
		// Read the snippet the same way the primary parser does: DuckDuckGo
		// bolds every query term, so the plain-text fallback pattern would
		// stop at the first <b>. Keep that pattern only as a last resort for
		// markup the primary patterns do not recognize.
		snippet := extractSnippet(block)
		if snippet == "" {
			if snippetMatch := snippetFallbackPattern.FindStringSubmatch(block); len(snippetMatch) > 1 {
				snippet = html.UnescapeString(strings.TrimSpace(snippetMatch[1]))
			}
		}

		if title != "" {
			results = append(results, Result{
				Title:   title,
				URL:     actualURL,
				Snippet: snippet,
				Domain:  extractDomain(actualURL),
			})
		}
	}
	return results
}

// extractSnippet reads the first snippet in one result's part of the page,
// trying the primary pattern before the looser alternate one.
func extractSnippet(segment string) string {
	snippetMatch := snippetPattern.FindStringSubmatch(segment)
	if snippetMatch == nil {
		snippetMatch = snippetAltPattern.FindStringSubmatch(segment)
	}
	if len(snippetMatch) < 2 {
		return ""
	}
	return cleanExtraWhitespace(html.UnescapeString(cleanHTMLTags(snippetMatch[1])))
}

// extractActualURL unwraps DuckDuckGo's redirect form
// (//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com) or returns a direct
// http(s) link unchanged. Anything else yields "".
func extractActualURL(ddgURL string) string {
	// The href is captured from raw HTML, so it is decoded with the rules for
	// an HTML attribute value. html.UnescapeString is not enough: it decodes
	// legacy entity prefixes without a semicolon, turning a raw query such as
	// "?q=router&region=us" into "?q=router®ion=us".
	ddgURL = unescapeHref(ddgURL)
	if strings.Contains(ddgURL, "uddg=") {
		if parsed, err := url.Parse(ddgURL); err == nil {
			if uddg := parsed.Query().Get("uddg"); uddg != "" {
				return uddg
			}
		}
		if matches := uddgPattern.FindStringSubmatch(ddgURL); len(matches) > 1 {
			if decoded, err := url.QueryUnescape(matches[1]); err == nil {
				return decoded
			}
			return matches[1]
		}
	}
	if strings.HasPrefix(ddgURL, "http://") || strings.HasPrefix(ddgURL, "https://") {
		return ddgURL
	}
	return ""
}

// unescapeHref decodes character references in a raw HTML href attribute value
// the way an HTML parser does for attributes: an entity is only decoded when
// it is terminated by a semicolon or is a known legacy name that is not
// followed by an alphanumeric character or "=". The attribute is fed through
// x/net/html's tokenizer, so the library's attribute rules decide every case.
func unescapeHref(href string) string {
	z := xhtml.NewTokenizer(strings.NewReader(`<a href="` + href + `">`))
	if z.Next() != xhtml.StartTagToken {
		return href
	}
	for _, attr := range z.Token().Attr {
		if attr.Key == "href" {
			return attr.Val
		}
	}
	return href
}

// isValidURL accepts only http and https links with a host, which keeps
// javascript:, data: and similar schemes out of results shown to users.
func isValidURL(raw string) bool {
	if raw == "" {
		return false
	}
	parsed, err := url.Parse(raw)
	if err != nil {
		return false
	}
	scheme := strings.ToLower(parsed.Scheme)
	return (scheme == "http" || scheme == "https") && parsed.Host != ""
}

// isDuckDuckGoURL reports whether raw points at duckduckgo.com or one of its
// subdomains. Only the host counts: a path or query that mentions DuckDuckGo
// does not make an external result internal.
func isDuckDuckGoURL(raw string) bool {
	parsed, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := strings.TrimSuffix(strings.ToLower(parsed.Hostname()), ".")
	return host == "duckduckgo.com" || strings.HasSuffix(host, ".duckduckgo.com")
}

func extractDomain(raw string) string {
	parsed, err := url.Parse(raw)
	if err != nil {
		return ""
	}
	return parsed.Host
}

// cleanHTMLTags removes inline tags without inserting spaces, so a bold
// run inside a word or next to punctuation stays joined to its neighbours
// ("<b>regexp</b>.Compile" -> "regexp.Compile"). Surrounding whitespace in
// the source already separates words; cleanExtraWhitespace collapses it.
func cleanHTMLTags(s string) string {
	return strings.TrimSpace(htmlTagPattern.ReplaceAllString(s, ""))
}

func cleanExtraWhitespace(s string) string {
	return strings.TrimSpace(whitespacePattern.ReplaceAllString(s, " "))
}
