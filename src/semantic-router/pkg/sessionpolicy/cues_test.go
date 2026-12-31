package sessionpolicy

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// The cues stand in only for an answer the decision model left out, and a
// back or side cue outranks the satisfied cue it often opens with.
func TestTheCuesStandInOnlyForMissingAnswers(t *testing.T) {
	cue := func(label string) map[string]float64 { return map[string]float64{label: CueConfidence} }
	answered := map[string]float64{ContinuityContinues: 0.9, ContinuityNew: 0.1}
	neutral := map[string]float64{"neutral": 0.7}
	for name, tc := range map[string]struct {
		continuity, feedback   map[string]float64
		cues                   Cues
		wantContinuity, wantFB map[string]float64
	}{
		"ok, back to the cache": {cues: Cues{Satisfied: true, Back: true}, wantContinuity: cue(ContinuityReturns), wantFB: cue(FeedbackPositive)},
		"good, btw":             {cues: Cues{Satisfied: true, Side: true}, wantContinuity: cue(ContinuityRelated), wantFB: cue(FeedbackPositive)},
		"that's wrong":          {cues: Cues{Wrong: true}, wantFB: cue(FeedbackNegativeExplicit)},
		"once more":             {cues: Cues{Reask: true}, wantFB: cue(FeedbackNegativeImplicit)},
		"wrong, once more":      {cues: Cues{Wrong: true, Reask: true}, wantFB: cue(FeedbackNegativeExplicit)},
		"no cue":                {},
		"answered":              {continuity: answered, feedback: neutral, cues: Cues{Wrong: true, Back: true}, wantContinuity: answered, wantFB: neutral},
		"feedback missing":      {continuity: answered, cues: Cues{Wrong: true, Back: true}, wantContinuity: answered, wantFB: cue(FeedbackNegativeExplicit)},
	} {
		continuity, feedback := WithCues(tc.continuity, tc.feedback, tc.cues)
		require.Equal(t, tc.wantContinuity, continuity, name)
		require.Equal(t, tc.wantFB, feedback, name)
	}
}

func TestBestIsTheMostLikelyOption(t *testing.T) {
	require.Equal(t, Answer{}, Best(nil))
	require.Equal(t, Answer{Label: "returns", Probability: 0.6}, Best(map[string]float64{"new": 0.4, "returns": 0.6}))
	require.Equal(t, Answer{Label: "continues", Probability: 0.5}, Best(map[string]float64{"related": 0.5, "continues": 0.5}))
}

// The faster and deeper cues stand in only for a missing pace answer, and an
// instruction that matches both asks for neither.
func TestPaceCuesStandInOnlyForAMissingAnswer(t *testing.T) {
	require.Equal(t, PaceFaster, PaceWithCues("", Cues{Faster: true}))
	require.Equal(t, PaceDeeper, PaceWithCues("", Cues{Deeper: true}))
	require.Empty(t, PaceWithCues("", Cues{Faster: true, Deeper: true}))
	require.Empty(t, PaceWithCues("", Cues{Wrong: true}))
	require.Equal(t, "normal", PaceWithCues("normal", Cues{Faster: true}), "the decision model's answer wins")
}
