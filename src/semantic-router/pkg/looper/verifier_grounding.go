/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package looper

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

// FaithfulnessVerifier scores each candidate against trusted context using the
// shared hallucination-detector backend (trusted-context faithfulness: fewer
// unsupported spans => higher score). The scoring rule is identical to fusion
// grounding's context mode: 1/(1+number of unsupported spans).
type FaithfulnessVerifier struct {
	detect  HallucinationDetectFunc
	version string
}

// NewFaithfulnessVerifier wraps the hallucination-detector backend as a
// Verifier. A nil detect func reports unavailable.
func NewFaithfulnessVerifier(detect HallucinationDetectFunc) *FaithfulnessVerifier {
	return &FaithfulnessVerifier{detect: detect, version: "local/faithfulness/1"}
}

// Kind implements Verifier.
func (v *FaithfulnessVerifier) Kind() VerifierKind { return VerifierKindFaithfulness }

// Verify implements Verifier. req.TrustedContext is the source material,
// req.Task the question; each candidate is scored and its unsupported spans
// are carried in the candidate's Flags. It measures evidence and never decides,
// so it reports tie and leaves accept/rerank/escalate policy to the caller
// (issue #2857).
func (v *FaithfulnessVerifier) Verify(ctx context.Context, req *VerifierRequest) (*VerifierResult, error) {
	if v.detect == nil {
		return nil, NewVerifierError(VerifierFailureUnavailable, fmt.Errorf("hallucination detector backend not configured"))
	}
	if req == nil || len(req.Candidates) == 0 {
		return nil, NewVerifierError(VerifierFailureNoCandidate, fmt.Errorf("faithfulness verifier requires a candidate"))
	}
	if strings.TrimSpace(req.TrustedContext) == "" {
		return nil, NewVerifierError(VerifierFailureUnavailable, fmt.Errorf("faithfulness verifier requires trusted context"))
	}
	start := time.Now()
	best := -1.0
	scores := make([]CandidateScore, 0, len(req.Candidates))
	for _, c := range req.Candidates {
		evidence, err := v.detect(ctx, req.TrustedContext, req.Task, c.Content)
		if err != nil {
			return nil, &VerifierError{Code: VerifierFailureUnavailable, Err: err}
		}
		// Preserve span-count scoring for localized evidence. A positive
		// verdict without spans must never be mistaken for a clean answer.
		score := 1.0 / (1.0 + float64(len(evidence.Spans)))
		if evidence.Unsupported && len(evidence.Spans) == 0 {
			score = 1 - peerContradiction(evidence)
		}
		scores = append(scores, CandidateScore{CandidateID: c.ID, Confidence: score, Flags: evidence.Spans})
		if score > best {
			best = score
		}
	}
	return &VerifierResult{
		Disposition: DispositionTie,
		Confidence:  &best,
		Kind:        v.Kind(),
		Version:     v.version,
		Scores:      scores,
		LatencyMs:   waitForLatency(start),
	}, nil
}

// PeerConsistencyVerifier scores each candidate by how well its peers support
// it, using the shared hallucination-detector backend with each peer as the
// context: the peer's contradiction is the detector's highest
// hallucinated-token probability for the candidate (0 when it flags no span)
// and its support is the rest. It is agreement evidence only - never a truth
// label, so it never approves. The scoring rule is fusion grounding's panel
// mode: clamp01((mean(support - penalty*contradiction) + penalty) / (1 + penalty)).
type PeerConsistencyVerifier struct {
	detect  HallucinationDetectFunc
	penalty float64
	version string
}

// NewPeerConsistencyVerifier wraps the hallucination-detector backend plus the
// contradiction penalty as a Verifier. A nil detect func reports unavailable.
func NewPeerConsistencyVerifier(detect HallucinationDetectFunc, penalty float64) *PeerConsistencyVerifier {
	if penalty <= 0 {
		penalty = 1.0
	}
	return &PeerConsistencyVerifier{detect: detect, penalty: penalty, version: "local/peer_consistency/2"}
}

// peerContradiction reads one detector answer as contradiction evidence in
// [0, 1]. A span reported without a score counts as full contradiction.
func peerContradiction(evidence GroundingEvidence) float64 {
	if !evidence.Unsupported && len(evidence.Spans) == 0 {
		return 0
	}
	if evidence.Probability == nil || *evidence.Probability <= 0 {
		return 1
	}
	return clamp01(float64(*evidence.Probability))
}

// Kind implements Verifier.
func (v *PeerConsistencyVerifier) Kind() VerifierKind { return VerifierKindPeerConsistency }

// Verify implements Verifier. Every candidate is scored against all other
// candidates (the panel as its own mutual reference); peers that contradict a
// candidate are recorded in that candidate's Flags. With fewer than two
// candidates there is no consensus evidence, so the verifier abstains (never
// tie — there is nothing to judge).
func (v *PeerConsistencyVerifier) Verify(ctx context.Context, req *VerifierRequest) (*VerifierResult, error) {
	if v.detect == nil {
		return nil, NewVerifierError(VerifierFailureUnavailable, fmt.Errorf("hallucination detector backend not configured"))
	}
	if len(req.Candidates) == 0 {
		return nil, NewVerifierError(VerifierFailureNoCandidate, fmt.Errorf("peer-consistency verifier requires a candidate"))
	}
	start := time.Now()
	contradictions, err := v.readAgainstPeers(ctx, req)
	if err != nil {
		return nil, &VerifierError{Code: VerifierFailureUnavailable, Err: err}
	}
	best := -1.0
	scores := make([]CandidateScore, 0, len(req.Candidates))
	for i, c := range req.Candidates {
		var sum float64
		var n int
		var flags []string
		for j, peer := range req.Candidates {
			if i == j {
				continue
			}
			contradiction := contradictions[i][j]
			sum += (1 - contradiction) - v.penalty*contradiction
			n++
			if contradiction > 0.5 {
				flags = append(flags, peer.ID)
			}
		}
		raw := 0.0
		if n > 0 {
			raw = sum / float64(n)
		}
		// raw is in [-penalty, 1]; map to [0,1].
		score := clamp01((raw + v.penalty) / (1.0 + v.penalty))
		scores = append(scores, CandidateScore{CandidateID: c.ID, Confidence: score, Flags: flags})
		if score > best {
			best = score
		}
	}
	r := &VerifierResult{
		Disposition: DispositionTie,
		Kind:        v.Kind(),
		Version:     v.version,
		Scores:      scores,
		LatencyMs:   waitForLatency(start),
	}
	if len(req.Candidates) < 2 {
		r.Disposition = DispositionAbstain
		r.ReasonCodes = []string{"insufficient_peers"}
		return r, nil
	}
	r.Confidence = &best
	return r, nil
}

// readAgainstPeers reads every candidate against every peer as its context
// (directional: contradictions[i][j] is candidate i read against peer j). The
// readings are independent, so they run concurrently.
func (v *PeerConsistencyVerifier) readAgainstPeers(ctx context.Context, req *VerifierRequest) ([][]float64, error) {
	n := len(req.Candidates)
	contradictions := make([][]float64, n)
	errs := make([]error, n*n)
	var wg sync.WaitGroup
	for i := range req.Candidates {
		contradictions[i] = make([]float64, n)
		for j := range req.Candidates {
			if i == j {
				continue
			}
			wg.Add(1)
			go func(i, j int) {
				defer wg.Done()
				evidence, err := v.detect(ctx, req.Candidates[j].Content, req.Task, req.Candidates[i].Content)
				contradictions[i][j], errs[i*n+j] = peerContradiction(evidence), err
			}(i, j)
		}
	}
	wg.Wait()
	return contradictions, errors.Join(errs...)
}
