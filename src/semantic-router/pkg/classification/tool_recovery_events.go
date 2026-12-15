package classification

import (
	"regexp"
	"strings"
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
