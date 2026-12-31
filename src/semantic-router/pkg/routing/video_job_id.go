package routing

import (
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Bound the complete route-bearing ID to the default protocol identifier
// limit, including any nested Router prefixes.
const maxVideoJobIDBytes = 1024

// ErrInvalidVideoJobID indicates malformed or oversized video-job identity.
// Parsing an ID does not authenticate its caller or authorize its route.
var ErrInvalidVideoJobID = errors.New("invalid video job ID")

// EncodeVideoJobID prefixes a raw provider ID exactly once at this Router's
// boundary, even when the provider ID already begins with this route. The
// result is an ID, not an escaped URL path segment or proof of ownership.
func EncodeVideoJobID(route, providerID string) (string, error) {
	if !validVideoJobIDParts(route, providerID) {
		return "", ErrInvalidVideoJobID
	}
	return route + ":" + providerID, nil
}

// DecodeVideoJobID removes only the first route prefix and returns the rest
// unchanged as the raw provider ID. The caller must check that the route is
// authorized and use path-safe forwarding to the creating backend.
func DecodeVideoJobID(id string) (route, providerID string, err error) {
	if len(id) > maxVideoJobIDBytes {
		return "", "", ErrInvalidVideoJobID
	}
	route, providerID, ok := strings.Cut(id, ":")
	if !ok || !validVideoJobIDParts(route, providerID) {
		return "", "", ErrInvalidVideoJobID
	}
	return route, providerID, nil
}

func validVideoJobIDParts(route, providerID string) bool {
	// Check lengths before scanning the fields or allocating the combined ID.
	if len(route) >= maxVideoJobIDBytes || len(providerID) > maxVideoJobIDBytes-len(route)-1 {
		return false
	}
	return route != "" && strings.TrimSpace(route) == route && !strings.ContainsRune(route, ':') &&
		strings.TrimSpace(providerID) != "" &&
		safeVideoJobIDPart(route) && safeVideoJobIDPart(providerID)
}

func safeVideoJobIDPart(value string) bool {
	return utf8.ValidString(value) && strings.IndexFunc(value, unicode.IsControl) < 0
}
