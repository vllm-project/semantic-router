package handlers

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

// A file the build names after its content is cached for a year; the shell
// and every other file are revalidated on each use.
func TestStaticFilesCacheOnlyWhatTheirNameFixes(t *testing.T) {
	dir := t.TempDir()
	for name, body := range map[string]string{
		"index.html":                  "<html><head></head><body></body></html>",
		"favicon.svg":                 "<svg/>",
		"assets/index-BAFxTNbJ.js":    "console.log(1)",
		"assets/fonts-Ab_9-xY2.woff2": "font",
		"assets/app.js":               "console.log(2)",
	} {
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	server := StaticFileServer(dir)
	for path, want := range map[string]string{
		"/assets/index-BAFxTNbJ.js":    "public, max-age=31536000, immutable",
		"/assets/fonts-Ab_9-xY2.woff2": "public, max-age=31536000, immutable",
		"/assets/app.js":               "no-cache",
		"/favicon.svg":                 "no-cache",
	} {
		response := httptest.NewRecorder()
		server.ServeHTTP(response, httptest.NewRequest(http.MethodGet, path, nil))
		if response.Code != http.StatusOK || response.Header().Get("Cache-Control") != want {
			t.Errorf("%s: status %d, Cache-Control %q, want %q", path, response.Code, response.Header().Get("Cache-Control"), want)
		}
	}
	response := httptest.NewRecorder()
	server.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/routing/decisions", nil))
	if cache := response.Header().Get("Cache-Control"); response.Code != http.StatusOK || cache == "" || cache == "public, max-age=31536000, immutable" {
		t.Errorf("the shell: status %d, Cache-Control %q", response.Code, cache)
	}
}
