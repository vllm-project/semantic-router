package classification

import (
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// This weak textual hint only selects an excerpt for an optional question.
// It is never a failure, a recovery or a workspace-change signal on its own.
var localFailureMarker = regexp.MustCompile(`(?mi)(?:\b(?:error|exception|failed|failure|traceback|mismatch|unexpected|incorrect)\b|\bexpected\b.*\b(?:got|actual)\b|^FAIL\s)`)

// Preserve the lines around explicit failure markers, not a long task or source
// file. The excerpt is evidence for this result only, never a success verdict.
func reviewExcerpt(text string) string {
	lines := strings.Split(text, "\n")
	var selected []string
	last := -1
	for i, line := range lines {
		if !localFailureMarker.MatchString(line) {
			continue
		}
		for j := max(last+1, i-1); j <= min(len(lines)-1, i+2); j++ {
			selected = append(selected, lines[j])
			last = j
		}
		if len(selected) >= 12 {
			break
		}
	}
	return routingView(strings.Join(selected, "\n"), 1200, .5)
}

// The last sequential pair is the entire lifetime of tentative evidence.
// Rebuild it from the visible prefix, without storing verdicts across requests.
// A marker only admits a question. Different operations still need an explicit
// semantic decision about whether both observations show the same problem.
func (e *ToolEvidence) projectFailureProbe(previous, current *completedCall) {
	if current.recovered || current.view.Timeout != nil {
		return
	}
	if previous != nil && previous.review && previous.batch != current.batch &&
		(current.review || (current.failed && previous.operation == current.operation)) {
		e.probeRetry = previous.operation == current.operation
		e.probe = []toolObservation{probeObservation(previous), probeObservation(current)}
		return
	}
	if current.review {
		e.probe = []toolObservation{probeObservation(current)}
	}
}

func probeObservation(item *completedCall) toolObservation {
	view := item.view
	if item.review {
		view.Kind = "unclassified_result"
		text, _ := visibleToolResult(item.result)
		view.Result = reviewExcerpt(text)
	}
	return view
}

// A lone candidate is visible immediately. On the next qualifying result the
// first question reads the same candidate. For an exact retry the router
// knows the operation identity, so only the new result needs a verdict.
// Different operations need both observations to assess corroboration.
func (e *ToolEvidence) reviewInput(input config.SystemOneInput) []toolObservation {
	switch {
	case input.ToolFailureReview:
		return e.review
	case input.ToolFailureProbe == config.ToolFailureProbeInitial && len(e.probe) > 0:
		return e.probe[:1]
	case input.ToolFailureProbe == config.ToolFailureProbeRetry && len(e.probe) == 2 && e.probeRetry:
		return e.probe[1:]
	case input.ToolFailureProbe == config.ToolFailureProbeFollowUp && len(e.probe) == 2 && !e.probeRetry:
		return e.probe
	default:
		return nil
	}
}
