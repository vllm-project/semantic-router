package classification

import (
	"regexp"
	"strconv"
	"strings"
)

// A deadline in the arguments is a request, not evidence of a timeout.
// Only an explicit deadline report at the end of a completed result counts.
// Never infer a pipeline stage's status or elapsed time from command text.
type toolTimeout struct {
	Source  string `json:"source"`
	LimitMS int64  `json:"limit_ms,omitempty"`
}

var timeoutTrailer = regexp.MustCompile(`(?:^|\n)\[timed out after ([1-9][0-9]{0,12})ms\](?:\n\[killed by signal: [A-Z0-9]+\])?$`)

func observedToolTimeout(item *completedCall, text string, incomplete bool) *toolTimeout {
	if incomplete || runsInBackground(item.call.Arguments) {
		return nil
	}
	match := timeoutTrailer.FindStringSubmatch(strings.TrimSpace(text))
	if match == nil {
		return nil
	}
	limit, _ := strconv.ParseInt(match[1], 10, 64)
	return &toolTimeout{Source: "tool_deadline", LimitMS: limit}
}
