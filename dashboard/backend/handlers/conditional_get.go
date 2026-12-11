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
// representation.
func etagMatches(ifNoneMatch, etag string) bool {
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
	writeConditionalPayloadWithETag(w, r, contentType, body, payloadETag(body))
}

// writeConditionalPayloadWithETag is writeConditionalPayload for a view whose
// entity tag must describe a different representation than the response body,
// such as the config view keyed by the persisted config bytes.
func writeConditionalPayloadWithETag(
	w http.ResponseWriter,
	r *http.Request,
	contentType string,
	body []byte,
	etag string,
) {
	w.Header().Set("ETag", etag)
	w.Header().Set("Cache-Control", "private, no-store")
	if etagMatches(r.Header.Get("If-None-Match"), etag) {
		w.WriteHeader(http.StatusNotModified)
		return
	}
	w.Header().Set("Content-Type", contentType)
	_, _ = w.Write(body)
}
