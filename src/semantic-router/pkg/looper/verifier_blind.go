package looper

import (
	cryptorand "crypto/rand"
	"encoding/hex"
	"math/rand/v2"
)

// blindVerifierRequest projects a policy-valid panel into the shared Verifier
// contract. Only the caller can look up the original panel slot for an ID.
// Never put that map on the request, a trace or the returned protocol response.
// The task and answers are verbatim, including any self-identification in prose.
func blindVerifierRequest(kind VerifierKind, task, trustedContext string, panel []*ModelResponse) (*VerifierRequest, map[string]int) {
	req := &VerifierRequest{Task: task, Candidates: make([]VerifierCandidate, 0, len(panel))}
	if kind == VerifierKindFaithfulness {
		req.TrustedContext = trustedContext
	}
	index := make(map[string]int, len(panel))

	// Read all 128-bit IDs in one call, independent of model and slot.
	const idSize = 16
	random := make([]byte, idSize*len(panel))
	_, _ = cryptorand.Read(random) // In Go 1.24+ Read always fills the buffer.
	for i, answer := range panel {
		if answer == nil {
			continue
		}
		block := random[i*idSize : (i+1)*idSize]
		id := hex.EncodeToString(block)
		for _, exists := index[id]; exists; _, exists = index[id] {
			_, _ = cryptorand.Read(block)
			id = hex.EncodeToString(block)
		}
		index[id] = i
		req.Candidates = append(req.Candidates, VerifierCandidate{ID: id, Content: answer.Content})
	}
	rand.Shuffle(len(req.Candidates), func(i, j int) {
		req.Candidates[i], req.Candidates[j] = req.Candidates[j], req.Candidates[i]
	})
	return req, index
}
