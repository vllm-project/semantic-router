package router

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestUnconfiguredStaticProxyRouteAnswersJSON(t *testing.T) {
	mux := http.NewServeMux()
	registerStaticProxyRoute(mux, "/public/", nil, "Grafana static proxy not configured")

	recorder := httptest.NewRecorder()
	mux.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/public/build/app.js", nil))

	assertJSONServiceError(t, recorder, http.StatusBadGateway, "Grafana static proxy not configured")
}

func TestUnavailableAuthRoutesAnswerJSON(t *testing.T) {
	mux := http.NewServeMux()
	registerAuthUnavailableRoutes(mux)

	for _, req := range []*http.Request{
		httptest.NewRequest(http.MethodGet, "/api/auth/me", nil),
		httptest.NewRequest(http.MethodPost, "/api/auth/login", nil),
	} {
		recorder := httptest.NewRecorder()
		mux.ServeHTTP(recorder, req)
		assertJSONServiceError(t, recorder, http.StatusServiceUnavailable, "Authentication service is not configured")
	}
}

func assertJSONServiceError(t *testing.T, recorder *httptest.ResponseRecorder, status int, message string) {
	t.Helper()
	if recorder.Code != status {
		t.Fatalf("expected status %d, got %d", status, recorder.Code)
	}
	if got := recorder.Header().Get("Content-Type"); !strings.HasPrefix(got, "application/json") {
		t.Fatalf("expected a JSON Content-Type, got %q", got)
	}
	var body struct {
		Error   string `json:"error"`
		Message string `json:"message"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &body); err != nil {
		t.Fatalf("expected a JSON body, got %q (%v)", recorder.Body.String(), err)
	}
	if body.Error != "Service not available" || body.Message != message {
		t.Fatalf("unexpected body %q", recorder.Body.String())
	}
}
