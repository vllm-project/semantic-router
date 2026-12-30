package proxy

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestNewReverseProxyPreservesUpstreamVaryWithOrigin(t *testing.T) {
	cases := []struct {
		name         string
		upstreamVary []string
		want         []string
	}{
		{
			name:         "preserves Accept-Encoding and adds Origin",
			upstreamVary: []string{"Accept-Encoding"},
			want:         []string{"Accept-Encoding", "Origin"},
		},
		{
			name:         "does not duplicate existing Origin",
			upstreamVary: []string{"Accept-Encoding, origin"},
			want:         []string{"Accept-Encoding", "origin"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				for _, value := range tc.upstreamVary {
					w.Header().Add("Vary", value)
				}
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte("ok"))
			}))
			defer upstream.Close()

			rp, err := NewReverseProxy(upstream.URL, "/api/router", false)
			if err != nil {
				t.Fatalf("NewReverseProxy failed: %v", err)
			}

			req := httptest.NewRequest(http.MethodGet, "/api/router/config/all", nil)
			req.Header.Set("Origin", "https://dashboard.example")
			rec := httptest.NewRecorder()
			rp.ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d", rec.Code, http.StatusOK)
			}

			var got []string
			counts := make(map[string]int)
			for _, value := range rec.Header().Values("Vary") {
				for _, field := range strings.Split(value, ",") {
					if token := strings.TrimSpace(field); token != "" {
						got = append(got, token)
						counts[strings.ToLower(token)]++
					}
				}
			}
			if len(got) != len(tc.want) {
				t.Fatalf("Vary tokens = %q (raw %q), want %q", got, rec.Header().Values("Vary"), tc.want)
			}
			for _, token := range tc.want {
				if counts[strings.ToLower(token)] != 1 {
					t.Fatalf("Vary tokens = %q (raw %q), want %q (exactly once each)", got, rec.Header().Values("Vary"), tc.want)
				}
			}
		})
	}
}
