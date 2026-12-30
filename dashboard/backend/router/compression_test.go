package router

import (
	"compress/gzip"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/middleware"
)

func serveWith(handler http.HandlerFunc, acceptEncoding string) *httptest.ResponseRecorder {
	request := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
	if acceptEncoding != "" {
		request.Header.Set("Accept-Encoding", acceptEncoding)
	}
	response := httptest.NewRecorder()
	compressResponses(handler).ServeHTTP(response, request)
	return response
}

// A large JSON answer is gzipped for a client that takes gzip, with a weak
// tag since the encoded bytes differ, and decodes to the same body; a small
// one, an encoded one, an event stream and a client without gzip get the
// answer as it is.
func TestTheDashboardCompressesLargeTextAnswers(t *testing.T) {
	large := `{"recipes":"` + strings.Repeat("recipe ", 4096) + `"}`
	json := func(body string) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("ETag", `"abc"`)
			_, _ = io.WriteString(w, body)
		}
	}

	response := serveWith(json(large), "gzip, deflate, br")
	if response.Header().Get("Content-Encoding") != "gzip" || response.Header().Get("ETag") != `W/"abc"` ||
		!strings.Contains(response.Header().Get("Vary"), "Accept-Encoding") || response.Body.Len() >= len(large)/4 {
		t.Fatalf("headers %v, %d of %d bytes", response.Header(), response.Body.Len(), len(large))
	}
	reader, err := gzip.NewReader(response.Body)
	if err != nil {
		t.Fatal(err)
	}
	if decoded, _ := io.ReadAll(reader); string(decoded) != large {
		t.Fatal("the decoded body differs")
	}

	for name, answer := range map[string]*httptest.ResponseRecorder{
		"small":        serveWith(json(`{"ok":true}`), "gzip"),
		"without gzip": serveWith(json(large), ""),
		"gzip refused": serveWith(json(large), "gzip;q=0"),
		"encoded": serveWith(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("Content-Encoding", "gzip")
			_, _ = io.WriteString(w, large)
		}, "gzip"),
		"event stream": serveWith(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, large)
		}, "gzip"),
	} {
		if encoding := answer.Header().Get("Content-Encoding"); (encoding == "gzip") != (name == "encoded") || answer.Body.Len() != map[bool]int{true: len(`{"ok":true}`), false: len(large)}[name == "small"] {
			t.Errorf("%s: encoding %q, %d bytes", name, encoding, answer.Body.Len())
		}
	}
}

// A stream that flushes its first piece before 1 KB is written as it comes.
func TestTheDashboardLeavesAFlushedStreamUncompressed(t *testing.T) {
	response := serveWith(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"first":`)
		w.(http.Flusher).Flush()
		_, _ = io.WriteString(w, strings.Repeat(" ", 4096)+`1}`)
	}, "gzip")
	if response.Header().Get("Content-Encoding") != "" || !strings.HasPrefix(response.Body.String(), `{"first":`) {
		t.Fatalf("a flushed stream was compressed: %v", response.Header())
	}
}

// The identity and the gzip variant of an answer, a not-modified answer
// included, name Accept-Encoding once, so a shared cache keeps them apart.
func TestEveryVariantVariesByAcceptEncoding(t *testing.T) {
	large := strings.Repeat("a", 4096)
	plain := func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain")
		_, _ = io.WriteString(w, large)
	}
	notModified := func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNotModified) }
	for name, response := range map[string]*httptest.ResponseRecorder{
		"identity":     serveWith(plain, ""),
		"gzip":         serveWith(plain, "gzip"),
		"not modified": serveWith(notModified, ""),
	} {
		if values := response.Header().Values("Vary"); len(values) != 1 || values[0] != "Accept-Encoding" {
			t.Errorf("%s: Vary %q", name, values)
		}
	}
}

func TestCompressResponsesPreservesVaryAcceptEncodingWithCORS(t *testing.T) {
	large := `{"config":"` + strings.Repeat("x", 4096) + `"}`
	handler := compressResponses(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if middleware.HandleCORSPreflight(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, large)
	}))

	req := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
	req.Header.Set("Origin", "https://dashboard.example")
	req.Header.Set("Accept-Encoding", "gzip")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if got := rec.Header().Get("Content-Encoding"); got != "gzip" {
		t.Fatalf("Content-Encoding = %q, want gzip", got)
	}
	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "https://dashboard.example" {
		t.Fatalf("Access-Control-Allow-Origin = %q, want %q", got, "https://dashboard.example")
	}
	reader, err := gzip.NewReader(rec.Body)
	if err != nil {
		t.Fatal(err)
	}
	defer reader.Close()
	decoded, err := io.ReadAll(reader)
	if err != nil {
		t.Fatal(err)
	}
	if string(decoded) != large {
		t.Fatal("the decoded body differs")
	}

	counts := make(map[string]int)
	var tokens []string
	for _, value := range rec.Header().Values("Vary") {
		for _, field := range strings.Split(value, ",") {
			if token := strings.TrimSpace(field); token != "" {
				tokens = append(tokens, token)
				counts[strings.ToLower(token)]++
			}
		}
	}
	if len(tokens) != 2 || counts["accept-encoding"] != 1 || counts["origin"] != 1 {
		t.Fatalf("Vary tokens = %q (raw %q), want Accept-Encoding and Origin once each", tokens, rec.Header().Values("Vary"))
	}
}
