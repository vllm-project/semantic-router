package duckduckgo

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/websearch"
)

func fixture(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return body
}

// newTestClient points a client at a fake DuckDuckGo endpoint with no
// inter-request delay and no retry backoff, so tests run in milliseconds.
func newTestClient(endpoint string, opts ...Option) *Client {
	base := []Option{
		WithEndpoint(endpoint),
		WithRequestDelay(0, 0),
		WithRetryBaseDelay(0),
	}
	return NewClient(append(base, opts...)...)
}

func TestSearchParsesResultsFromHTMLEndpoint(t *testing.T) {
	var gotQuery atomic.Value
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery.Store(r.URL.Query().Get("q"))
		w.Header().Set("Content-Type", "text/html")
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	results, err := newTestClient(server.URL).Search(context.Background(), "vllm semantic router", 10)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if gotQuery.Load() != "vllm semantic router" {
		t.Fatalf("query sent upstream = %q, want the caller's query", gotQuery.Load())
	}

	want := []Result{
		{Title: "vLLM Semantic Router", URL: "https://vllm-sr.ai/docs/", Snippet: "An Envoy ExtProc router for LLM inference.", Domain: "vllm-sr.ai"},
		{Title: "GitHub - vllm-project/semantic-router", URL: "https://github.com/vllm-project/semantic-router", Snippet: "Signals & decisions for MoM routing", Domain: "github.com"},
		{Title: "Direct link result", URL: "https://example.org/direct", Snippet: "", Domain: "example.org"},
	}
	if len(results) != len(want) {
		t.Fatalf("results = %+v, want %d entries", results, len(want))
	}
	for i := range want {
		if results[i] != want[i] {
			t.Fatalf("result %d = %+v, want %+v", i, results[i], want[i])
		}
	}
}

// Issue #9499: a result without a snippet must not take the next result's
// snippet.
func TestParseResultsKeepsEachSnippetWithItsOwnResult(t *testing.T) {
	link := func(href, title string) string {
		return `<h2 class="result__title"><a rel="nofollow" class="result__a" href="` + href + `">` + title + `</a></h2>`
	}
	tests := []struct {
		name string
		page string
		want []Result
	}{
		{
			name: "first result has no snippet",
			page: `<div class="result__body">` + link("https://a.example", "A") + `</div>` +
				`<div class="result__body">` + link("https://b.example", "B") + `<a class="result__snippet">B only</a></div>`,
			want: []Result{
				{Title: "A", URL: "https://a.example", Snippet: "", Domain: "a.example"},
				{Title: "B", URL: "https://b.example", Snippet: "B only", Domain: "b.example"},
			},
		},
		{
			name: "middle result has no snippet behind redirect links",
			page: `<div class="result__body">` + link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F&amp;rut=1", "A") +
				`<a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2F&amp;rut=1">About <b>A</b></a></div>` +
				`<div class="result__body">` + link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fb.example%2F&amp;rut=2", "B") + `</div>` +
				`<div class="result__body">` + link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fc.example%2F&amp;rut=3", "C") +
				`<a class="result__snippet" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fc.example%2F&amp;rut=3">About C</a></div>`,
			want: []Result{
				{Title: "A", URL: "https://a.example/", Snippet: "About A", Domain: "a.example"},
				{Title: "B", URL: "https://b.example/", Snippet: "", Domain: "b.example"},
				{Title: "C", URL: "https://c.example/", Snippet: "About C", Domain: "c.example"},
			},
		},
		{
			name: "dropped link without a snippet",
			page: `<div class="result__body">` + link("javascript:alert(1)", "Script") + `</div>` +
				`<div class="result__body">` + link("https://a.example", "A") + `</div>` +
				`<div class="result__body">` + link("https://b.example", "B") + `<a class="result__snippet">B only</a></div>`,
			want: []Result{
				{Title: "A", URL: "https://a.example", Snippet: "", Domain: "a.example"},
				{Title: "B", URL: "https://b.example", Snippet: "B only", Domain: "b.example"},
			},
		},
		{
			name: "dropped ad with its own snippet",
			page: `<div class="result__body">` + link("//duckduckgo.com/l/?uddg=https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad&amp;rut=1", "Ad") +
				`<a class="result__snippet">Ad copy</a></div>` +
				`<div class="result__body">` + link("https://a.example", "A") + `</div>` +
				`<div class="result__body">` + link("https://b.example", "B") + `<a class="result__snippet">B only</a></div>`,
			want: []Result{
				{Title: "A", URL: "https://a.example", Snippet: "", Domain: "a.example"},
				{Title: "B", URL: "https://b.example", Snippet: "B only", Domain: "b.example"},
			},
		},
		{
			name: "result__a link the link pattern cannot read",
			page: `<div class="result__body">` + link("https://a.example", "A") + `</div>` +
				`<div class="result__body"><h2 class="result__title"><a href="https://b.example" class="result__a">B</a></h2>` +
				`<a class="result__snippet">B only</a></div>`,
			want: []Result{
				{Title: "A", URL: "https://a.example", Snippet: "", Domain: "a.example"},
			},
		},
		{
			name: "alternate snippet markup without result__body",
			page: link("https://a.example", "A") +
				link("https://b.example", "B") + `<div class="result__snippet">B only</div>`,
			want: []Result{
				{Title: "A", URL: "https://a.example", Snippet: "", Domain: "a.example"},
				{Title: "B", URL: "https://b.example", Snippet: "B only", Domain: "b.example"},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := parseResults(tt.page, 10, t.Logf)
			if len(got) != len(tt.want) {
				t.Fatalf("results = %+v, want %+v", got, tt.want)
			}
			for i := range tt.want {
				if got[i] != tt.want[i] {
					t.Fatalf("result %d = %+v, want %+v", i, got[i], tt.want[i])
				}
			}
		})
	}
}

func TestSearchSkipsUnsafeAndInternalLinks(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(fixture(t, "unsafe.html"))
	}))
	defer server.Close()

	results, err := newTestClient(server.URL).Search(context.Background(), "q", 10)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 1 || results[0].URL != "https://safe.example/page" {
		t.Fatalf("results = %+v, want only the https result", results)
	}
}

// Issue #9500: only links whose host is DuckDuckGo are internal. A URL that
// merely mentions duckduckgo in its path or query is a normal result.
func TestParsersDropOnlyDuckDuckGoHosts(t *testing.T) {
	tests := []struct {
		target string
		kept   bool
	}{
		{"https://example.org/docs/duckduckgo.com", true},
		{"https://example.org/search?ref=duckduckgo", true},
		{"https://example.org/#duckduckgo.com", true},
		{"https://notduckduckgo.com/page", true},
		{"https://duckduckgo.com.example.org/page", true},
		{"https://duckduckgo.com/settings", false},
		{"https://help.duckduckgo.com/privacy", false},
		{"https://DuckDuckGo.COM./about", false},
		{"https://duckduckgo.com:443/about", false},
	}
	for _, tt := range tests {
		t.Run(tt.target, func(t *testing.T) {
			redirect := "//duckduckgo.com/l/?uddg=" + url.QueryEscape(tt.target) + "&amp;rut=1"
			parsers := []struct {
				name  string
				parse func() []Result
			}{
				{"parseResults direct", func() []Result {
					return parseResults(`<div class="result__body"><a class="result__a" href="`+tt.target+`">Title</a></div>`, 10, t.Logf)
				}},
				{"parseResults redirect", func() []Result {
					return parseResults(`<div class="result__body"><a class="result__a" href="`+redirect+`">Title</a></div>`, 10, t.Logf)
				}},
				// href before class does not match linkPattern, so only the
				// fallback parser reads this block.
				{"parseSimpleResults", func() []Result {
					return parseSimpleResults(`<div class="result__body"><a href="`+redirect+`" class="result__a">Title</a></div>`, 10)
				}},
			}
			for _, p := range parsers {
				got := p.parse()
				if tt.kept && (len(got) != 1 || got[0].URL != tt.target) {
					t.Errorf("%s: results = %+v, want the one result for %s", p.name, got, tt.target)
				}
				if !tt.kept && len(got) != 0 {
					t.Errorf("%s: results = %+v, want the DuckDuckGo link dropped", p.name, got)
				}
			}
		})
	}
}

func TestSearchFallsBackWhenPrimaryMarkupDoesNotMatch(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(fixture(t, "fallback.html"))
	}))
	defer server.Close()

	results, err := newTestClient(server.URL).Search(context.Background(), "q", 10)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	want := Result{Title: "Fallback title", URL: "https://fallback.example/a", Snippet: "Fallback snippet", Domain: "fallback.example"}
	if len(results) != 1 || results[0] != want {
		t.Fatalf("results = %+v, want [%+v]", results, want)
	}
}

func TestSearchClampsResultCount(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	client := newTestClient(server.URL)
	results, err := client.Search(context.Background(), "q", 2)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 2 {
		t.Fatalf("len(results) = %d, want 2 (caller asked for 2)", len(results))
	}

	results, err = client.Search(context.Background(), "q", 0)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 3 {
		t.Fatalf("len(results) = %d, want all 3 (default %d is larger than the fixture)", len(results), DefaultNumResults)
	}
}

func TestSearchReportsChallengePageAsStatusError(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusAccepted)
		_, _ = w.Write([]byte("<html><body>anomaly detected</body></html>"))
	}))
	defer server.Close()

	_, err := newTestClient(server.URL, WithMaxRetries(2)).Search(context.Background(), "q", 5)
	var statusErr *StatusError
	if !errors.As(err, &statusErr) || statusErr.Status != http.StatusAccepted {
		t.Fatalf("Search() error = %v, want *StatusError with status 202", err)
	}
	if calls.Load() != 2 {
		t.Fatalf("upstream calls = %d, want 2 (202 is retried like other transient failures)", calls.Load())
	}
}

func TestSearchDoesNotRetryClientErrors(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusForbidden)
	}))
	defer server.Close()

	_, err := newTestClient(server.URL, WithMaxRetries(3)).Search(context.Background(), "q", 5)
	var statusErr *StatusError
	if !errors.As(err, &statusErr) || statusErr.Status != http.StatusForbidden {
		t.Fatalf("Search() error = %v, want *StatusError with status 403", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("upstream calls = %d, want 1 (4xx must not be retried)", calls.Load())
	}
}

func TestSearchRetriesServerErrorsThenSucceeds(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) < 3 {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	results, err := newTestClient(server.URL, WithMaxRetries(3)).Search(context.Background(), "q", 5)
	if err != nil {
		t.Fatalf("Search() error = %v, want success on the third attempt", err)
	}
	if len(results) == 0 || calls.Load() != 3 {
		t.Fatalf("results = %d, calls = %d; want results after exactly 3 calls", len(results), calls.Load())
	}
}

func TestSearchReportsTimeout(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-r.Context().Done()
	}))
	defer server.Close()

	client := newTestClient(server.URL,
		WithHTTPClient(&http.Client{Timeout: 50 * time.Millisecond}),
		WithMaxRetries(1),
	)
	_, err := client.Search(context.Background(), "q", 5)
	if !errors.Is(err, ErrTimeout) {
		t.Fatalf("Search() error = %v, want ErrTimeout", err)
	}
}

func TestSearchLimitsConcurrentUpstreamRequests(t *testing.T) {
	arrived := make(chan struct{}, 1)
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case arrived <- struct{}{}:
		default:
		}
		<-release
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	client := newTestClient(server.URL, WithMaxConcurrent(1), WithMaxRetries(1))
	firstDone := make(chan error, 1)
	go func() {
		_, err := client.Search(context.Background(), "q", 5)
		firstDone <- err
	}()
	<-arrived // the first call has reached upstream, so it holds the only slot

	_, err := client.Search(context.Background(), "q", 5)
	if !errors.Is(err, ErrTooManyConcurrentRequests) {
		t.Fatalf("second Search() error = %v, want ErrTooManyConcurrentRequests", err)
	}

	close(release)
	if err := <-firstDone; err != nil {
		t.Fatalf("first Search() error = %v", err)
	}
}

func TestSearchSendsBrowserHeadersFromConfiguredAgents(t *testing.T) {
	var gotAgent, gotAccept atomic.Value
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotAgent.Store(r.Header.Get("User-Agent"))
		gotAccept.Store(r.Header.Get("Accept"))
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	client := newTestClient(server.URL, WithUserAgents([]string{"TestAgent/1.0"}))
	if _, err := client.Search(context.Background(), "q", 5); err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if gotAgent.Load() != "TestAgent/1.0" {
		t.Fatalf("User-Agent = %q, want the configured agent", gotAgent.Load())
	}
	if gotAccept.Load() == "" {
		t.Fatal("Accept header was not sent")
	}
}

func TestSearchRotatesDefaultUserAgents(t *testing.T) {
	var mu sync.Mutex
	seen := map[string]bool{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		seen[r.Header.Get("User-Agent")] = true
		mu.Unlock()
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	known := map[string]bool{}
	for _, agent := range websearch.DefaultUserAgents() {
		known[agent] = true
	}
	client := newTestClient(server.URL)
	for i := 0; i < 50; i++ {
		if _, err := client.Search(context.Background(), "q", 5); err != nil {
			t.Fatalf("Search() error = %v", err)
		}
	}
	if len(seen) < 2 {
		t.Fatalf("50 searches used %d distinct user agents, want rotation", len(seen))
	}
	for agent := range seen {
		if !known[agent] {
			t.Fatalf("User-Agent %q is not one of the shared browser agents", agent)
		}
	}
}

func TestSearchChargesTheBudgetOncePerSearch(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) < 3 {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	var charged atomic.Int32
	client := newTestClient(server.URL, WithMaxRetries(3), WithBudget(func() bool {
		charged.Add(1)
		return true
	}))
	if _, err := client.Search(context.Background(), "q", 5); err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if calls.Load() != 3 || charged.Load() != 1 {
		t.Fatalf("upstream calls = %d, budget charges = %d; want 3 calls charged once (retries share one reservation)",
			calls.Load(), charged.Load())
	}
}

func TestSearchRefusesWhenBudgetIsExhausted(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	var charged atomic.Int32
	client := newTestClient(server.URL, WithMaxRetries(3), WithBudget(func() bool {
		charged.Add(1)
		return false
	}))
	_, err := client.Search(context.Background(), "q", 5)
	if !errors.Is(err, ErrBudgetExhausted) {
		t.Fatalf("Search() error = %v, want ErrBudgetExhausted", err)
	}
	if calls.Load() != 0 || charged.Load() != 1 {
		t.Fatalf("upstream calls = %d, budget charges = %d; want no upstream call and a single refused charge",
			calls.Load(), charged.Load())
	}
}

func TestSearchKeepsEndpointQueryParameters(t *testing.T) {
	var gotQuery, gotRegion atomic.Value
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotQuery.Store(r.URL.Query().Get("q"))
		gotRegion.Store(r.URL.Query().Get("kl"))
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	client := newTestClient(server.URL + "/html/?kl=us-en")
	if _, err := client.Search(context.Background(), "vllm router", 5); err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if gotQuery.Load() != "vllm router" || gotRegion.Load() != "us-en" {
		t.Fatalf("upstream received q=%q kl=%q, want the query and the endpoint's own parameter", gotQuery.Load(), gotRegion.Load())
	}
}

func TestSearchWrapsBodyReadFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "100")
		_, _ = w.Write([]byte("short"))
		w.(http.Flusher).Flush()
		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Errorf("hijack: %v", err)
			return
		}
		_ = conn.Close()
	}))
	defer server.Close()

	_, err := newTestClient(server.URL, WithMaxRetries(1)).Search(context.Background(), "q", 5)
	if !errors.Is(err, ErrRequestFailed) || !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("Search() error = %v, want ErrRequestFailed wrapping io.ErrUnexpectedEOF", err)
	}
}

func TestSearchLogsTransportFailureWithoutTheQuery(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	endpoint := server.URL
	server.Close() // every connection is now refused

	var lines []string
	client := newTestClient(endpoint, WithMaxRetries(1), WithLogf(func(format string, args ...any) {
		lines = append(lines, fmt.Sprintf(format, args...))
	}))
	_, err := client.Search(context.Background(), "secret query", 5)
	if !errors.Is(err, ErrRequestFailed) {
		t.Fatalf("Search() error = %v, want ErrRequestFailed", err)
	}
	joined := strings.Join(lines, "\n")
	if !strings.Contains(joined, "connection refused") {
		t.Fatalf("diagnostics %q do not name the transport failure", joined)
	}
	if strings.Contains(joined, "secret query") || strings.Contains(joined, "secret+query") {
		t.Fatalf("diagnostics %q leak the query", joined)
	}
}

func TestSearchLogsContentFreeDiagnostics(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(fixture(t, "results.html"))
	}))
	defer server.Close()

	var lines []string
	client := newTestClient(server.URL, WithLogf(func(format string, args ...any) {
		lines = append(lines, fmt.Sprintf(format, args...))
	}))
	if _, err := client.Search(context.Background(), "secret query", 5); err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(lines) == 0 {
		t.Fatal("no diagnostics were logged")
	}
	for _, line := range lines {
		if strings.Contains(line, "secret query") || strings.Contains(line, "vllm-sr.ai") {
			t.Fatalf("diagnostic %q leaks query or result content", line)
		}
	}
}

// Issue #9448: links the parser drops (unsafe schemes, DuckDuckGo's own
// pages) must not use up the maxResults budget.
func TestSearchDroppedLinksDoNotUseUpResultBudget(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(fixture(t, "unsafe.html"))
	}))
	defer server.Close()

	results, err := newTestClient(server.URL).Search(context.Background(), "q", 1)
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(results) != 1 || results[0].URL != "https://safe.example/page" {
		t.Fatalf("results = %+v, want the one safe result even though three dropped links precede it", results)
	}
}

func TestParseSimpleResultsDroppedBlocksDoNotUseUpResultBudget(t *testing.T) {
	block := func(target, title string) string {
		return `<div class="result__body"><a class="result__a" href="//duckduckgo.com/l/?uddg=` + target + `">` + title + `</a>` +
			`<a class="result__snippet">snippet</a></div>`
	}
	page := `<html><body>` +
		block("https%3A%2F%2Fduckduckgo.com%2Fy.js%3Fad", "Ad") +
		block("https%3A%2F%2Fa.example%2F", "A") +
		block("https%3A%2F%2Fb.example%2F", "B") +
		`</body></html>`

	results := parseSimpleResults(page, 2)
	if len(results) != 2 || results[0].URL != "https://a.example/" || results[1].URL != "https://b.example/" {
		t.Fatalf("results = %+v, want a.example and b.example", results)
	}
}
