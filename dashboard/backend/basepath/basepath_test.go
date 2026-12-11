package basepath

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestNormalize(t *testing.T) {
	for _, tc := range []struct{ raw, want string }{{"", ""}, {"/", ""}, {" /vllm-sr/ ", "/vllm-sr"}, {"/a/b", "/a/b"}} {
		if got, err := Normalize(tc.raw); err != nil || got != tc.want {
			t.Errorf("Normalize(%q) = %q, %v; want %q", tc.raw, got, err, tc.want)
		}
	}
	for _, raw := range []string{"vllm-sr", "//host", "/a/../b", "/a//b", "/a?b", "/a b"} {
		if _, err := Normalize(raw); err == nil {
			t.Errorf("Normalize(%q) accepted an unsafe prefix", raw)
		}
	}
}

// A mounted handler sees paths without the prefix, nothing outside the prefix
// reaches it, the prefix itself redirects to prefix/, and its root-relative
// redirects and cookies stay under the prefix.
func TestMountServesEverythingUnderThePrefix(t *testing.T) {
	inner := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/login":
			http.Redirect(w, r, "/", http.StatusFound)
		case "/away":
			http.Redirect(w, r, "https://example.com/x", http.StatusFound)
		default:
			w.Header().Set("X-Path", r.URL.Path)
			w.Header().Set("X-Cookie-Path", CookiePath(r.Context()))
			w.WriteHeader(http.StatusOK)
		}
	})
	handler := Mount("/vllm-sr", inner)
	serve := func(path string) *httptest.ResponseRecorder {
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, path, nil))
		return recorder
	}

	if got := serve("/vllm-sr/api/settings?x=1"); got.Code != http.StatusOK || got.Header().Get("X-Path") != "/api/settings" ||
		got.Header().Get("X-Cookie-Path") != "/vllm-sr" {
		t.Fatalf("prefixed request: %d path %q cookie path %q", got.Code, got.Header().Get("X-Path"), got.Header().Get("X-Cookie-Path"))
	}
	for _, outside := range []string{"/api/settings", "/assets/index.js", "/vllm-srx/api", "/"} {
		if got := serve(outside); got.Code != http.StatusNotFound {
			t.Errorf("%s outside the prefix answered %d, want 404", outside, got.Code)
		}
	}
	if got := serve("/vllm-sr?a=b"); got.Code != http.StatusPermanentRedirect || got.Header().Get("Location") != "/vllm-sr/" {
		t.Errorf("the bare prefix: %d to %q", got.Code, got.Header().Get("Location"))
	}
	if got := serve("/vllm-sr/login"); got.Header().Get("Location") != "/vllm-sr/" {
		t.Errorf("an inner redirect to / goes to %q, want /vllm-sr/", got.Header().Get("Location"))
	}
	if got := serve("/vllm-sr/away"); got.Header().Get("Location") != "https://example.com/x" {
		t.Errorf("an absolute redirect changed to %q", got.Header().Get("Location"))
	}
	if got := Mount("", inner); got == nil {
		t.Fatal("an empty prefix must serve the handler")
	}
	root := httptest.NewRecorder()
	Mount("", inner).ServeHTTP(root, httptest.NewRequest(http.MethodGet, "/api/settings", nil))
	if root.Header().Get("X-Path") != "/api/settings" || root.Header().Get("X-Cookie-Path") != "/" {
		t.Errorf("without a prefix: path %q cookie path %q", root.Header().Get("X-Path"), root.Header().Get("X-Cookie-Path"))
	}
}
