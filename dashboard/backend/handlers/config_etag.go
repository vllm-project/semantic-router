package handlers

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
)

// configETag is a strong entity tag over the exact persisted document. The
// Dashboard read path turns that document into a (possibly redacted) view, but
// every producer writes the same document, so the hash gives every view of a
// saved configuration the same identity (issue #7839).
func configETag(data []byte) string {
	sum := sha256.Sum256(data)
	return `"` + hex.EncodeToString(sum[:]) + `"`
}

// configETagMatches reports whether an If-Match precondition still holds.
// An absent precondition keeps the historical behavior for callers that do not
// track a snapshot (CLI scripts, API clients and existing tests). When present,
// a comma-separated list and weak ETag prefixes are accepted per RFC 9110.
func configETagMatches(ifMatch string, data []byte) bool {
	if strings.TrimSpace(ifMatch) == "" {
		return true
	}
	current := configETag(data)
	for _, candidate := range strings.Split(ifMatch, ",") {
		candidate = strings.TrimSpace(candidate)
		candidate = strings.TrimPrefix(candidate, "W/")
		if candidate == current {
			return true
		}
	}
	return false
}
