package handlers

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"strings"
)

// payloadETag is the strong entity tag of body.
func payloadETag(body []byte) string {
	sum := sha256.Sum256(body)
	return `"` + hex.EncodeToString(sum[:16]) + `"`
}

// etagMatches reports whether an If-None-Match header names etag, or any
// representation. If-None-Match uses the weak comparison (RFC 9110 13.1.2),
// so a W/ prefix on either tag is ignored: the Dashboard's gzip layer weakens
// the tags it compresses, and a browser revalidates with the weak form.
func etagMatches(ifNoneMatch, etag string) bool {
	etag = strings.TrimPrefix(etag, "W/")
	for _, candidate := range strings.Split(ifNoneMatch, ",") {
		candidate = strings.TrimPrefix(strings.TrimSpace(candidate), "W/")
		if candidate == "*" || candidate == etag {
			return true
		}
	}
	return false
}

// writeConditionalPayload writes a config view with its entity tag, or 304
// Not Modified to a client that names that tag in If-None-Match. The browser
// never stores a config view; the page that holds one in memory revalidates
// it instead of downloading it again.
func writeConditionalPayload(w http.ResponseWriter, r *http.Request, contentType string, body []byte) {
	etag := payloadETag(body)
	w.Header().Set("ETag", etag)
	w.Header().Set("Cache-Control", "private, no-store")
	if etagMatches(r.Header.Get("If-None-Match"), etag) {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	w.Header().Set("Content-Type", contentType)
	_, _ = w.Write(body)
}
