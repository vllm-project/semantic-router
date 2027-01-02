package handlers

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
)

// configETag is a strong entity tag over the exact persisted document. Every
// producer writes that same document, so the hash identifies the saved
// configuration regardless of how a reader projects it (issue #7839).
func configETag(data []byte) string {
	sum := sha256.Sum256(data)
	return `"` + hex.EncodeToString(sum[:]) + `"`
}

// configETagForView names the persisted document and the credential view a
// reader got. A config view is never stored, but a page revalidates the view
// it holds, and a credential view must not share a tag with a redacted view of
// the same document. The document hash stays a prefix of the tag so a save can
// still match the snapshot against the bytes on disk.
func configETagForView(data []byte, withCredentials bool) string {
	view := "redacted"
	if withCredentials {
		view = "credentials"
	}
	return `"` + configETagIdentity(data) + "-" + view + `"`
}

// configETagIdentity is the unquoted document hash shared by every view.
func configETagIdentity(data []byte) string {
	return strings.Trim(configETag(data), `"`)
}

// configETagMatches reports whether an If-Match precondition still holds.
// An absent precondition keeps the historical behavior for callers that do not
// track a snapshot (CLI scripts, API clients and existing tests). When present,
// a comma-separated list and weak ETag prefixes are accepted per RFC 9110, and
// a tag for any view of the current document matches.
func configETagMatches(ifMatch string, data []byte) bool {
	if strings.TrimSpace(ifMatch) == "" {
		return true
	}
	current := configETagIdentity(data)
	for _, candidate := range strings.Split(ifMatch, ",") {
		candidate = strings.TrimSpace(candidate)
		candidate = strings.TrimPrefix(candidate, "W/")
		candidate = strings.Trim(candidate, `"`)
		if candidate == current || strings.HasPrefix(candidate, current+"-") {
			return true
		}
	}
	return false
}
