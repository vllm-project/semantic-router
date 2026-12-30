package router

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/middleware"
)

// A route that answers CORS behind the gzip layer still names Accept-Encoding
// in Vary when its answer goes out compressed.
func TestCompressedCORSAnswerVariesOnAcceptEncoding(t *testing.T) {
	handler := compressResponses(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if middleware.HandleCORSPreflight(w, r) {
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"config":"` + strings.Repeat("x", 4096) + `"}`))
	}))
	request := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
	request.Header.Set("Origin", "https://dashboard.example")
	request.Header.Set("Accept-Encoding", "gzip")
	recorder := httptest.NewRecorder()

	handler.ServeHTTP(recorder, request)

	if got := recorder.Header().Get("Content-Encoding"); got != "gzip" {
		t.Fatalf("Content-Encoding = %q, want gzip", got)
	}
	vary := strings.ToLower(strings.Join(recorder.Header().Values("Vary"), ","))
	if !strings.Contains(vary, "accept-encoding") || !strings.Contains(vary, "origin") {
		t.Fatalf("Vary = %q, want Accept-Encoding and Origin", recorder.Header().Values("Vary"))
	}
}
