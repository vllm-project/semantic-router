package sessionpolicy

import "sort"

// The feedback question's options the cues stand in for.
const (
	FeedbackNegativeExplicit = "negative-explicit"
	FeedbackNegativeImplicit = "negative-implicit"
	FeedbackPositive         = "positive"
)

// CueConfidence is the probability a matched cue stands in for a missing
// answer with.
const CueConfidence = 0.8

// The pace question's options the cues stand in for.
const (
	PaceFaster = "faster"
	PaceDeeper = "deeper"
)

// Cues are the session cues an instruction matched.
type Cues struct {
	Satisfied, Side, Back, Wrong, Reask, Faster, Deeper bool
}

// WithCues fills a continuity or feedback answer the decision model did not
// give from the cues the instruction matched. For continuity a back cue
// returns to an earlier task, a side cue relates to the task and a satisfied
// cue continues it, in that order, since "OK, back to the cache" is both a
// satisfied and a back cue. For feedback a wrong cue is a complaint about the
// last answer, a re-ask cue shows it fell short and a satisfied cue is an
// approval. With no cue, the answer stays empty.
func WithCues(continuity, feedback map[string]float64, cues Cues) (map[string]float64, map[string]float64) {
	if len(continuity) == 0 {
		switch {
		case cues.Back:
			continuity = map[string]float64{ContinuityReturns: CueConfidence}
		case cues.Side:
			continuity = map[string]float64{ContinuityRelated: CueConfidence}
		case cues.Satisfied:
			continuity = map[string]float64{ContinuityContinues: CueConfidence}
		}
	}
	if len(feedback) == 0 {
		switch {
		case cues.Wrong:
			feedback = map[string]float64{FeedbackNegativeExplicit: CueConfidence}
		case cues.Reask:
			feedback = map[string]float64{FeedbackNegativeImplicit: CueConfidence}
		case cues.Satisfied:
			feedback = map[string]float64{FeedbackPositive: CueConfidence}
		}
	}
	return continuity, feedback
}

// Best is a distribution's most likely option, the first by name of equals;
// empty for an empty distribution.
func Best(distribution map[string]float64) Answer {
	options := make([]string, 0, len(distribution))
	for option := range distribution {
		options = append(options, option)
	}
	sort.Strings(options)
	var best Answer
	for _, option := range options {
		if best.Label == "" || distribution[option] > best.Probability {
			best = Answer{Label: option, Probability: distribution[option]}
		}
	}
	return best
}

// PaceWithCues is the pace answer, or, when the decision model gave none,
// the one the faster or the deeper cue stands in for. An instruction that
// matches both asks for neither.
func PaceWithCues(pace string, cues Cues) string {
	switch {
	case pace != "":
		return pace
	case cues.Faster && !cues.Deeper:
		return PaceFaster
	case cues.Deeper && !cues.Faster:
		return PaceDeeper
	}
	return ""
}
