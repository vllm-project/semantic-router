package middleware

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func varyTokens(header http.Header) []string {
	var tokens []string
	for _, value := range header.Values("Vary") {
		for _, field := range strings.Split(value, ",") {
			if token := strings.TrimSpace(field); token != "" {
				tokens = append(tokens, token)
			}
		}
	}
	return tokens
}

func assertVaryExact(t *testing.T, header http.Header, want ...string) {
	t.Helper()
	got := varyTokens(header)
	if len(got) != len(want) {
		t.Fatalf("Vary tokens = %q (raw %q), want %q", got, header.Values("Vary"), want)
	}
	counts := make(map[string]int, len(got))
	for _, token := range got {
		counts[strings.ToLower(token)]++
	}
	for _, token := range want {
		if counts[strings.ToLower(token)] != 1 {
			t.Fatalf("Vary tokens = %q (raw %q), want %q (exactly once each)", got, header.Values("Vary"), want)
		}
	}
}

func TestHandleCORSPreflightPreservesExistingVary(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
	req.Header.Set("Origin", "https://dashboard.example")
	rec := httptest.NewRecorder()
	rec.Header().Add("Vary", "Accept-Encoding")

	handled := HandleCORSPreflight(rec, req)
	if handled {
		t.Fatalf("HandleCORSPreflight returned true for GET")
	}
	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "https://dashboard.example" {
		t.Fatalf("Access-Control-Allow-Origin = %q, want %q", got, "https://dashboard.example")
	}
	if got := rec.Header().Get("Access-Control-Allow-Credentials"); got != "true" {
		t.Fatalf("Access-Control-Allow-Credentials = %q, want %q", got, "true")
	}
	assertVaryExact(t, rec.Header(), "Accept-Encoding", "Origin")
}

func TestHandleCORSPreflightDoesNotDuplicateVaryOrigin(t *testing.T) {
	cases := []struct {
		name     string
		existing []string
		want     []string
	}{
		{
			name:     "exact Origin already present",
			existing: []string{"Origin"},
			want:     []string{"Origin"},
		},
		{
			name:     "comma-separated lowercase origin already present",
			existing: []string{"Accept-Encoding, origin"},
			want:     []string{"Accept-Encoding", "origin"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
			req.Header.Set("Origin", "https://dashboard.example")
			rec := httptest.NewRecorder()
			for _, value := range tc.existing {
				rec.Header().Add("Vary", value)
			}

			if handled := HandleCORSPreflight(rec, req); handled {
				t.Fatalf("HandleCORSPreflight returned true for GET")
			}
			assertVaryExact(t, rec.Header(), tc.want...)
		})
	}
}

func TestHandleCORSPreflightOptionsPreservesVary(t *testing.T) {
	req := httptest.NewRequest(http.MethodOptions, "/api/router/config/all", nil)
	req.Header.Set("Origin", "https://dashboard.example")
	rec := httptest.NewRecorder()
	rec.Header().Add("Vary", "Accept-Encoding")

	if handled := HandleCORSPreflight(rec, req); !handled {
		t.Fatalf("HandleCORSPreflight returned false for OPTIONS")
	}
	if rec.Code != http.StatusNoContent {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusNoContent)
	}
	assertVaryExact(t, rec.Header(), "Accept-Encoding", "Origin")
}

func TestHandleCORSPreflightWithoutOriginLeavesVaryUntouched(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
	rec := httptest.NewRecorder()
	rec.Header().Add("Vary", "Accept-Encoding")

	if handled := HandleCORSPreflight(rec, req); handled {
		t.Fatalf("HandleCORSPreflight returned true for GET")
	}
	if got := rec.Header().Get("Access-Control-Allow-Origin"); got != "*" {
		t.Fatalf("Access-Control-Allow-Origin = %q, want %q", got, "*")
	}
	values := rec.Header().Values("Vary")
	if len(values) != 1 || values[0] != "Accept-Encoding" {
		t.Fatalf("Vary = %q, want [\"Accept-Encoding\"]", values)
	}
}
