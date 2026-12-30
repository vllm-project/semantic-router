package handlers

import (
	"html"
	"net/http"
	"os"
	"path"
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/dashboard/backend/basepath"
)

// StaticFileServer serves static files and handles SPA routing
func StaticFileServer(staticDir string) http.Handler {
	// Prefer dist/ subfolder if it exists (production build output)
	distDir := path.Join(staticDir, "dist")
	if info, err := os.Stat(distDir); err == nil && info.IsDir() {
		staticDir = distDir
	}
	fs := http.FileServer(http.Dir(staticDir))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Never serve index.html for API or embedded proxy routes
		// These should be handled by their respective handlers
		p := r.URL.Path
		// Never serve static files for proxy routes
		if strings.HasPrefix(p, "/api/") || strings.HasPrefix(p, "/embedded/") ||
			strings.HasPrefix(p, "/metrics/") || strings.HasPrefix(p, "/public/") ||
			strings.HasPrefix(p, "/avatar/") || strings.HasPrefix(p, "/static/") ||
			p == "/logout" ||
			strings.HasPrefix(p, "/r/") {
			// These paths should have been handled by other handlers
			// If we reach here, it means the proxy failed or route not found
			writeJSONErrorBody(w, http.StatusBadGateway, `{"error":"Route not found","message":"This path should have been handled by a proxy"}`)
			return
		}

		// Probe paths must not take the SPA shell: a liveness check
		// pointed at one of them would read the dashboard's HTML with a
		// green status as a healthy answer.
		switch strings.TrimSuffix(p, "/") {
		case "/health", "/ready", "/live":
			http.NotFound(w, r)
			return
		}

		full := path.Join(staticDir, path.Clean(p))

		// Check if file exists
		info, err := os.Stat(full)
		if err == nil {
			// File exists
			if !info.IsDir() && path.Base(full) == "index.html" {
				serveIndex(w, r, full)
				return
			}
			if !info.IsDir() {
				// Hashed assets (Vite bundles) can be cached forever;
				// everything else (index.html) must be revalidated.
				setCacheHeaders(w, p)
				fs.ServeHTTP(w, r)
				return
			}
			// It's a directory, try index.html
			indexPath := path.Join(full, "index.html")
			if _, err := os.Stat(indexPath); err == nil {
				serveIndex(w, r, indexPath)
				return
			}
		}

		// File doesn't exist or is directory without index.html
		// For SPA routing: serve index.html for routes without file extension
		if !strings.Contains(path.Base(p), ".") {
			serveIndex(w, r, path.Join(staticDir, "index.html"))
			return
		}

		// Otherwise let the file server handle it (will return 404)
		fs.ServeHTTP(w, r)
	})
}

// writeJSONErrorBody writes a fixed JSON error body. http.Error would label it
// text/plain, whatever Content-Type the caller set before.
func writeJSONErrorBody(w http.ResponseWriter, status int, body string) {
	w.Header().Del("Content-Length")
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(body + "\n"))
}

// headTag finds the opening <head> tag of an HTML page.
var headTag = regexp.MustCompile(`(?i)<head(\s[^>]*)?>`)

// relativeShellURL matches the shell's own relative references, such as
// src="./assets/index.js", which the build writes for a base path it cannot
// know.
var relativeShellURL = regexp.MustCompile(`((?:src|href)=["'])\./`)

// serveIndex serves the SPA shell with a <base href> naming the path the
// dashboard is served under, which its router and API calls read. The
// shell's own asset URLs are written out under that path too, because a
// Content-Security-Policy with base-uri 'none' makes browsers ignore <base>,
// and a deep link would then load its scripts relative to its own path.
func serveIndex(w http.ResponseWriter, r *http.Request, indexPath string) {
	page, err := os.ReadFile(indexPath)
	if err != nil {
		http.NotFound(w, r)
		return
	}
	root := html.EscapeString(basepath.FromContext(r.Context()) + "/")
	page = relativeShellURL.ReplaceAll(page, []byte("${1}"+strings.ReplaceAll(root, "$", "$$")))
	base := `<base href="` + root + `">`
	if location := headTag.FindIndex(page); location != nil {
		page = append(page[:location[1]:location[1]], append([]byte(base), page[location[1]:]...)...)
	} else {
		page = append([]byte(base), page...)
	}
	setNoCacheHeaders(w)
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if r.Method == http.MethodHead {
		return
	}
	_, _ = w.Write(page)
}

// setNoCacheHeaders prevents browser caching (used for index.html).
func setNoCacheHeaders(w http.ResponseWriter) {
	w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
	w.Header().Set("Pragma", "no-cache")
	w.Header().Set("Expires", "0")
}

// setCacheHeaders sets appropriate caching for static assets.
// Vite-hashed files (contain hash in name) can be cached aggressively.
// hashedAssetPattern matches the files the build names after their content,
// such as /assets/index-BAFxTNbJ.js: a name never serves other bytes.
var hashedAssetPattern = regexp.MustCompile(`^/assets/[^/]+-[A-Za-z0-9_-]{8,}\.[A-Za-z0-9]+$`)

func setCacheHeaders(w http.ResponseWriter, p string) {
	if hashedAssetPattern.MatchString(p) {
		w.Header().Set("Cache-Control", "public, max-age=31536000, immutable")
		return
	}
	// Any other file, such as the favicon, revalidates by its modification time.
	w.Header().Set("Cache-Control", "no-cache")
}
