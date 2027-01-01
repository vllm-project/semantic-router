// Package basepath serves the dashboard under a path prefix, such as /vllm-sr
// behind a reverse proxy that passes the prefix through. Every route, asset,
// redirect and cookie then lives under the prefix, and nothing is answered
// outside it.
package basepath

import (
	"context"
	"errors"
	"net/http"
	"strings"
)

type contextKey struct{}

// Normalize returns raw as a prefix the dashboard can be served under: "" for
// the root, else a path that starts with "/" and has no trailing slash.
func Normalize(raw string) (string, error) {
	prefix := strings.TrimRight(strings.TrimSpace(raw), "/")
	if prefix == "" {
		return "", nil
	}
	if !strings.HasPrefix(prefix, "/") || strings.HasPrefix(prefix, "//") || strings.ContainsAny(prefix, "?#\\ ") {
		return "", errors.New("the base path must be an absolute path such as /vllm-sr")
	}
	for _, segment := range strings.Split(prefix[1:], "/") {
		if segment == "" || segment == "." || segment == ".." {
			return "", errors.New("the base path must be an absolute path such as /vllm-sr")
		}
	}
	return prefix, nil
}

// FromContext is the prefix the request was served under, "" at the root.
func FromContext(ctx context.Context) string {
	prefix, _ := ctx.Value(contextKey{}).(string)
	return prefix
}

// CookiePath is the Path of a cookie the dashboard sets for the request, so
// it is sent back only to the dashboard.
func CookiePath(ctx context.Context) string {
	if prefix := FromContext(ctx); prefix != "" {
		return prefix
	}
	return "/"
}

// Mount serves next under prefix: a request for prefix/x reaches next as /x,
// a request for the prefix itself is redirected to prefix/, any other path is
// not found, and a root-relative Location next answers with gains the
// prefix. An empty prefix serves next as it is.
func Mount(prefix string, next http.Handler) http.Handler {
	if prefix == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == prefix {
			http.Redirect(w, r, prefix+"/", http.StatusPermanentRedirect)
			return
		}
		rest, ok := strings.CutPrefix(r.URL.Path, prefix)
		if !ok || !strings.HasPrefix(rest, "/") {
			http.NotFound(w, r)
			return
		}
		inner := r.Clone(context.WithValue(r.Context(), contextKey{}, prefix))
		inner.URL.Path = rest
		if raw, found := strings.CutPrefix(r.URL.RawPath, prefix); found {
			inner.URL.RawPath = raw
		} else {
			inner.URL.RawPath = ""
		}
		inner.RequestURI = inner.URL.RequestURI()
		next.ServeHTTP(&prefixedWriter{ResponseWriter: w, prefix: prefix}, inner)
	})
}

// prefixedWriter puts the prefix in front of a root-relative Location.
type prefixedWriter struct {
	http.ResponseWriter
	prefix      string
	wroteHeader bool
}

func (w *prefixedWriter) WriteHeader(status int) {
	if !w.wroteHeader {
		if status >= 200 {
			w.wroteHeader = true
		}
		header := w.Header()
		if location := header.Get("Location"); strings.HasPrefix(location, "/") && !strings.HasPrefix(location, "//") &&
			location != w.prefix && !strings.HasPrefix(location, w.prefix+"/") {
			header.Set("Location", w.prefix+location)
		}
	}
	w.ResponseWriter.WriteHeader(status)
}

func (w *prefixedWriter) Write(body []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	return w.ResponseWriter.Write(body)
}

func (w *prefixedWriter) Flush() {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

// Unwrap lets http.ResponseController reach the underlying writer.
func (w *prefixedWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}
