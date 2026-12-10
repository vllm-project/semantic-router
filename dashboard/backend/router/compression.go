package router

import (
	"compress/gzip"
	"net/http"
	"strconv"
	"strings"
)

// compressMinBytes is the smallest answer worth compressing.
const compressMinBytes = 1024

// compressibleTypes are the content types worth gzip: text, JSON, scripts,
// styles, SVG and WebAssembly.
var compressibleTypes = []string{
	"text/", "application/json", "application/javascript", "application/x-javascript",
	"application/yaml", "application/xml", "image/svg+xml", "application/wasm", "application/manifest+json",
}

// compressResponses gzips the dashboard's text, JSON and scripts of 1 KB and
// more for a client that accepts gzip: a large deployment's configuration
// and the app's scripts shrink about tenfold, most of the wait on a slow
// link. An answer already encoded, an event stream, a range, an upgrade and a
// stream flushed before 1 KB pass as they are.
func compressResponses(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Every variant names Accept-Encoding, so a shared cache never hands an
		// identity answer to a client that takes gzip, or the other way round.
		if r.Header.Get("Upgrade") == "" {
			addVaryAcceptEncoding(w.Header())
		}
		if r.Method == http.MethodHead || r.Header.Get("Range") != "" || r.Header.Get("Upgrade") != "" ||
			!acceptsGzip(r.Header.Get("Accept-Encoding")) {
			next.ServeHTTP(w, r)
			return
		}
		writer := &gzipResponseWriter{ResponseWriter: w, status: http.StatusOK}
		defer writer.finish()
		next.ServeHTTP(writer, r)
	})
}

func addVaryAcceptEncoding(header http.Header) {
	for _, value := range header.Values("Vary") {
		for _, field := range strings.Split(value, ",") {
			if strings.EqualFold(strings.TrimSpace(field), "Accept-Encoding") {
				return
			}
		}
	}
	header.Add("Vary", "Accept-Encoding")
}

// gzipResponseWriter holds an answer's first bytes until it can tell whether
// the answer is worth compressing, then writes it through gzip or as it is.
type gzipResponseWriter struct {
	http.ResponseWriter
	status      int
	wroteHeader bool
	decided     bool
	gzip        *gzip.Writer
	pending     []byte
}

func (w *gzipResponseWriter) WriteHeader(status int) {
	if w.wroteHeader {
		return
	}
	w.wroteHeader = true
	w.status = status
	if status < http.StatusOK || status == http.StatusNoContent || status == http.StatusNotModified {
		w.decide(false)
	}
}

func (w *gzipResponseWriter) Write(data []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if w.decided {
		if w.gzip != nil {
			return w.gzip.Write(data)
		}
		return w.ResponseWriter.Write(data)
	}
	w.pending = append(w.pending, data...)
	if len(w.pending) >= compressMinBytes {
		w.decide(w.compressible())
	}
	return len(data), nil
}

// Flush sends what is held: a stream that flushes before 1 KB is written as
// it is, so its pieces arrive as they come.
func (w *gzipResponseWriter) Flush() {
	if !w.decided {
		w.decide(len(w.pending) >= compressMinBytes && w.compressible())
	}
	if w.gzip != nil {
		_ = w.gzip.Flush()
	}
	if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
		flusher.Flush()
	}
}

func (w *gzipResponseWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// compressible reports whether the held answer is worth gzip by its headers.
func (w *gzipResponseWriter) compressible() bool {
	header := w.Header()
	if header.Get("Content-Encoding") != "" || header.Get("Content-Range") != "" {
		return false
	}
	if length, err := strconv.Atoi(header.Get("Content-Length")); err == nil && length < compressMinBytes {
		return false
	}
	contentType := header.Get("Content-Type")
	if contentType == "" {
		contentType = http.DetectContentType(w.pending)
		header.Set("Content-Type", contentType)
	}
	contentType = strings.ToLower(contentType)
	if strings.HasPrefix(contentType, "text/event-stream") {
		return false
	}
	for _, prefix := range compressibleTypes {
		if strings.HasPrefix(contentType, prefix) {
			return true
		}
	}
	return false
}

// decide writes the header, compressed or not, and what is held.
func (w *gzipResponseWriter) decide(compress bool) {
	if w.decided {
		return
	}
	w.decided = true
	header := w.Header()
	if compress {
		header.Del("Content-Length")
		header.Set("Content-Encoding", "gzip")
		if etag := header.Get("ETag"); etag != "" && !strings.HasPrefix(etag, "W/") {
			header.Set("ETag", "W/"+etag)
		}
		w.gzip, _ = gzip.NewWriterLevel(w.ResponseWriter, gzip.BestSpeed)
	}
	w.ResponseWriter.WriteHeader(w.status)
	if len(w.pending) > 0 {
		if w.gzip != nil {
			_, _ = w.gzip.Write(w.pending)
		} else {
			_, _ = w.ResponseWriter.Write(w.pending)
		}
	}
	w.pending = nil
}

// finish decides an answer smaller than 1 KB, which goes as it is, and closes
// the gzip stream.
func (w *gzipResponseWriter) finish() {
	if !w.decided {
		if !w.wroteHeader && len(w.pending) == 0 {
			return
		}
		w.decide(false)
	}
	if w.gzip != nil {
		_ = w.gzip.Close()
	}
}
