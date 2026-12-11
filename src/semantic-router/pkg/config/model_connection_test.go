package config

import "testing"

func TestSplitEndpoint(t *testing.T) {
	const origin = "https://gw.example.com"
	for _, tc := range []struct{ name, suffix, wantPath, wantQuery string }{
		{"encoded slash in a segment", "/gateway/tenant%2Fblue/v1", "/gateway/tenant%2Fblue/v1", ""},
		{"encoded slash before a trailing slash", "/a%2F/", "/a%2F", ""},
		{"encoded space", "/team%20blue/v1", "/team%20blue/v1", ""},
		{"ordinary path", "/models", "/models", ""},
		{"ordinary trailing slash", "/models/", "/models", ""},
		{"encoded query", "/models/?route=a%2Fb&name=team+blue", "/models", "route=a%2Fb&name=team+blue"},
		{"no path and empty query", "?", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			base, query, err := SplitEndpoint(origin + tc.suffix)
			if err != nil {
				t.Fatalf("SplitEndpoint() error = %v", err)
			}
			if wantBase := origin + tc.wantPath; base != wantBase || query != tc.wantQuery {
				t.Errorf("SplitEndpoint() = (%q, %q), want (%q, %q)", base, query, wantBase, tc.wantQuery)
			}
		})
	}
}

func TestLegacyEndpointURLKeepsAFullAddress(t *testing.T) {
	for _, tc := range []struct {
		address  string
		port     int
		protocol string
		want     string
	}{
		{"http://embedder.example.com:9000/v1", 8000, "", "http://embedder.example.com:9000/v1"},
		{"https://embedder.example.com/v1/", 443, "http", "https://embedder.example.com/v1"},
		{"embedder.example.com", 8000, "", "http://embedder.example.com:8000"},
		{"embedder.example.com", 443, "HTTPS", "https://embedder.example.com:443"},
		{"embedder.example.com", 0, "", "http://embedder.example.com"},
		{"::1", 8000, "", "http://[::1]:8000"},
	} {
		if got := legacyEndpointURL(tc.address, tc.port, tc.protocol); got != tc.want {
			t.Errorf("legacyEndpointURL(%q, %d, %q) = %q, want %q", tc.address, tc.port, tc.protocol, got, tc.want)
		}
	}
}
