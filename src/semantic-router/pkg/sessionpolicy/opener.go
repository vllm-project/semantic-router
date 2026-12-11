package sessionpolicy

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"strings"
)

// openerSearchWindow is how far from its expected position an opener is
// looked for, for instructions the memory missed.
const openerSearchWindow = 2

// OpenerHasher hashes a session's instructions for the memory's pointers: an
// HMAC-SHA256 under a key bound to the deployment's secret and the session,
// cut to 64 bits. A hash proves a match; it cannot be inverted, and it does
// not match across sessions. Without a secret the key is a plain hash of the
// session, which still keeps no text but lets whoever knows the session test
// a guessed instruction.
type OpenerHasher struct {
	key []byte
}

// NewOpenerHasher returns the hasher of one session.
func NewOpenerHasher(secret, session string) OpenerHasher {
	if secret == "" {
		sum := sha256.Sum256([]byte("routing-memory-opener\n" + session))
		return OpenerHasher{key: sum[:]}
	}
	mac := hmac.New(sha256.New, []byte(secret))
	_, _ = mac.Write([]byte("routing-memory-opener\n" + session))
	return OpenerHasher{key: mac.Sum(nil)}
}

// Hash is an instruction's hash.
func (h OpenerHasher) Hash(instruction string) string {
	mac := hmac.New(sha256.New, h.key)
	_, _ = mac.Write([]byte(strings.TrimSpace(instruction)))
	return hex.EncodeToString(mac.Sum(nil)[:8])
}

// Resolve finds each segment's opening instruction among the request's
// instructions, oldest first and ending with the current one, and returns
// them by segment ID for one call; nothing it returns is stored. An opener is
// looked for at its position and, for instructions the memory missed, a few
// positions around it, where a match moves the pointer. One that matches
// nowhere, because the client dropped or changed that part of the
// conversation, stays unresolved.
func (m *Memory) Resolve(instructions []string, hasher OpenerHasher) map[int]string {
	resolved := map[int]string{}
	for index := range m.Segments {
		segment := &m.Segments[index]
		expected := len(instructions) - segment.Opener.FromEnd
		for _, at := range searchOrder(expected, len(instructions)) {
			if hasher.Hash(instructions[at]) == segment.Opener.Hash {
				segment.Opener.FromEnd = len(instructions) - at
				resolved[segment.ID] = instructions[at]
				break
			}
		}
	}
	return resolved
}

// searchOrder is expected, then the positions around it nearest first, inside
// [0, count).
func searchOrder(expected, count int) []int {
	var order []int
	for distance := 0; distance <= openerSearchWindow; distance++ {
		for _, at := range []int{expected - distance, expected + distance} {
			if at >= 0 && at < count && !slices.Contains(order, at) {
				order = append(order, at)
			}
		}
	}
	return order
}
