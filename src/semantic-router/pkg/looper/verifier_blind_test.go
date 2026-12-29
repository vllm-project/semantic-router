package looper

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestBlindVerifierRequest(t *testing.T) {
	p := panel("same", "same", "third", "fourth")
	p = slices.Insert(p, 1, nil)
	p[0].Model = "provider-a/secret-model"
	p[0].Raw = []byte(`{"provider":"provider-a"}`)
	p[0].ReasoningContent = "private reasoning"
	original := slices.Clone(p)
	ids := make(map[string]bool)
	var first []int
	var varied bool
	for range 16 {
		req, index := blindVerifierRequest(VerifierKindPairwise, "task", "private source", p)
		require.Equal(t, "task", req.Task)
		require.Empty(t, req.TrustedContext)
		require.Len(t, req.Candidates, 4)
		require.Len(t, index, 4)
		var order []int
		for _, c := range req.Candidates {
			require.NotEmpty(t, c.ID)
			require.NotContains(t, c.ID, "panel-")
			require.False(t, ids[c.ID], "ID reused across candidates or requests")
			ids[c.ID] = true
			i, ok := index[c.ID]
			require.True(t, ok)
			require.Equal(t, p[i].Content, c.Content)
			order = append(order, i)
		}
		require.ElementsMatch(t, []int{0, 2, 3, 4}, order)
		if first == nil {
			first = order
		}
		varied = varied || !slices.Equal(first, order)
		wire, err := json.Marshal(req)
		require.NoError(t, err)
		for _, hidden := range []string{"provider-a", "secret-model", "private reasoning", "private source"} {
			require.NotContains(t, string(wire), hidden)
		}
	}
	require.True(t, varied, "candidate order stayed fixed across calls")
	require.Equal(t, original, p)
}

func TestVerifierContextIsExplicit(t *testing.T) {
	var inbound Request
	var check VerifierRequest
	for _, dst := range []any{&inbound, &check} {
		require.NoError(t, json.Unmarshal([]byte(`{"TrustedContext":"client source"}`), dst))
	}
	require.Empty(t, inbound.TrustedContext)
	require.Empty(t, check.TrustedContext)
	for _, kind := range []VerifierKind{VerifierKindLLMJudge, VerifierKindPairwise, VerifierKindPeerConsistency, VerifierKindDeterministic} {
		req, _ := blindVerifierRequest(kind, "question", "source", panel("one", "two"))
		require.Empty(t, req.TrustedContext, kind)
	}
	req, _ := blindVerifierRequest(VerifierKindFaithfulness, "question", "source", panel("one"))
	require.Equal(t, "source", req.TrustedContext)
}

func TestGroundingRejectsUnmappedScores(t *testing.T) {
	p := panel("same answer", "same answer")
	index := map[string]int{"x": 0, "y": 1}
	for name, scores := range map[string][]CandidateScore{
		"missing":      {{CandidateID: "x"}},
		"unknown":      {{CandidateID: "x"}, {CandidateID: "other-request"}},
		"duplicate":    {{CandidateID: "x"}, {CandidateID: "x"}},
		"unknown peer": {{CandidateID: "x", Flags: []string{"other-request"}}, {CandidateID: "y"}},
		"self":         {{CandidateID: "x", Flags: []string{"x"}}, {CandidateID: "y"}},
	} {
		t.Run(name, func(t *testing.T) {
			got, err := groundingScoresFromVerifier(&VerifierResult{Kind: VerifierKindPeerConsistency, Scores: scores}, p, index)
			var failure *VerifierError
			require.ErrorAs(t, err, &failure)
			require.Equal(t, VerifierFailureMalformed, failure.Code)
			require.NotContains(t, err.Error(), "other-request")
			require.Nil(t, got)
		})
	}
}
