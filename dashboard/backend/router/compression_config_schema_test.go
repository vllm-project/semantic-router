package router

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

// A browser that got a gzipped schema view keeps its weak tag and sends it
// back; the Dashboard answers 304 instead of the whole view again.
func TestCompressedConfigSchemaViewRevalidates(t *testing.T) {
	server := compressResponses(handlers.ConfigSchemaHandler("", nil))

	first := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodGet, "/api/router/config/schema", nil)
	request.Header.Set("Accept-Encoding", "gzip")
	server.ServeHTTP(first, request)
	etag := first.Header().Get("ETag")
	if first.Code != http.StatusOK || first.Header().Get("Content-Encoding") != "gzip" || etag == "" {
		t.Fatalf("status=%d encoding=%q etag=%q", first.Code, first.Header().Get("Content-Encoding"), etag)
	}

	again := httptest.NewRecorder()
	request = httptest.NewRequest(http.MethodGet, "/api/router/config/schema", nil)
	request.Header.Set("Accept-Encoding", "gzip")
	request.Header.Set("If-None-Match", etag)
	server.ServeHTTP(again, request)
	if again.Code != http.StatusNotModified {
		t.Fatalf("If-None-Match %s: status=%d (%d bytes), want 304", etag, again.Code, again.Body.Len())
	}
}
