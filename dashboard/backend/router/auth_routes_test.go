package router

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// When the auth service fails to initialize (authSvc == nil), wrapWithAuth must
// fail CLOSED: routes that require authentication must be denied with 503 and
// their backend handlers must never run, while public/static routes stay
// reachable so the dashboard can surface the misconfiguration. This guards
// against the fail-open regression where the entire control plane was served
// unauthenticated whenever the auth store could not be opened.
func TestWrapWithAuthFailsClosedWhenAuthUnavailable(t *testing.T) {
	t.Parallel()

	protectedHit := false
	publicHit := false

	mux := http.NewServeMux()
	mux.HandleFunc("/api/router/config", func(w http.ResponseWriter, _ *http.Request) {
		protectedHit = true
		w.WriteHeader(http.StatusOK)
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, _ *http.Request) {
		publicHit = true
		w.WriteHeader(http.StatusOK)
	})

	handler := wrapWithAuth(mux, nil) // nil => auth store failed to initialize

	t.Run("protected route denied without executing handler", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/api/router/config", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("protected route status = %d, want %d", rec.Code, http.StatusServiceUnavailable)
		}
		if protectedHit {
			t.Fatal("protected handler executed while auth was unavailable (fail-open regression)")
		}
	})

	t.Run("public/static route still served", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("public route status = %d, want %d", rec.Code, http.StatusOK)
		}
		if !publicHit {
			t.Fatal("public handler did not run; fail-closed guard over-blocked")
		}
	})

	t.Run("protected admin route denied", func(t *testing.T) {
		mux.HandleFunc("/api/admin/users", func(w http.ResponseWriter, _ *http.Request) {
			t.Error("admin handler executed while auth was unavailable")
			w.WriteHeader(http.StatusOK)
		})
		req := httptest.NewRequest(http.MethodGet, "/api/admin/users", nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)

		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("admin route status = %d, want %d", rec.Code, http.StatusServiceUnavailable)
		}
	})
}

func TestUnavailableAnswersCarryJSONContentType(t *testing.T) {
	t.Parallel()

	mux := http.NewServeMux()
	registerAuthUnavailableRoutes(mux)
	registerStaticProxyRoute(mux, "/public/", nil, `Grafana "x" is not configured`)
	registerStaticProxyRoute(mux, "/avatar/", nil, "Grafana is not configured")

	for _, tc := range []struct {
		path string
		want int
		body string
	}{
		{"/api/auth/me", http.StatusServiceUnavailable, authUnavailableResponse},
		{"/api/auth/signup/x", http.StatusServiceUnavailable, authUnavailableResponse},
		{"/public/x.js", http.StatusBadGateway, `{"error":"Service not available","message":"Grafana \"x\" is not configured"}`},
		{"/avatar/x.png", http.StatusBadGateway, `{"error":"Service not available","message":"Grafana is not configured"}`},
	} {
		rec := httptest.NewRecorder()
		mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, tc.path, nil))
		if rec.Code != tc.want {
			t.Fatalf("%s: status = %d, want %d", tc.path, rec.Code, tc.want)
		}
		if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
			t.Fatalf("%s: Content-Type = %q, want application/json", tc.path, ct)
		}
		if got := strings.TrimSpace(rec.Body.String()); got != tc.body {
			t.Fatalf("%s: body = %q, want %q", tc.path, got, tc.body)
		}
	}
}
