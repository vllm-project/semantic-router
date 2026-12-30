package middleware

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// The Dashboard's gzip layer names Accept-Encoding in Vary before any handler
// runs. Answering an Origin must add to that list, not replace it, or a shared
// cache can hand a gzipped answer to a client that never asked for one.
func TestHandleCORSPreflightKeepsEarlierVary(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Add("Vary", "Accept-Encoding")
	request := httptest.NewRequest(http.MethodGet, "/api/router/config", nil)
	request.Header.Set("Origin", "https://dashboard.example")

	if HandleCORSPreflight(recorder, request) {
		t.Fatal("a GET is not a preflight")
	}

	vary := recorder.Header().Values("Vary")
	if !hasVaryField(vary, "Accept-Encoding") || !hasVaryField(vary, "Origin") {
		t.Fatalf("Vary = %q, want both Accept-Encoding and Origin", vary)
	}
}

func TestHandleCORSPreflightNamesOriginOnce(t *testing.T) {
	recorder := httptest.NewRecorder()
	recorder.Header().Add("Vary", "Accept-Encoding, origin")
	request := httptest.NewRequest(http.MethodOptions, "/api/router/config", nil)
	request.Header.Set("Origin", "https://dashboard.example")

	if !HandleCORSPreflight(recorder, request) {
		t.Fatal("an OPTIONS with an Origin is a preflight")
	}
	if vary := recorder.Header().Values("Vary"); len(vary) != 1 {
		t.Fatalf("Vary = %q, want the one value that already names Origin", vary)
	}
}

func hasVaryField(values []string, field string) bool {
	for _, value := range values {
		for _, listed := range strings.Split(value, ",") {
			if strings.EqualFold(strings.TrimSpace(listed), field) {
				return true
			}
		}
	}
	return false
}
