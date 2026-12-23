package classification

import (
	"encoding/json"
	"regexp"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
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
	text = strings.TrimSpace(text)
	if structuredToolTimeout(item.result, text) {
		return &toolTimeout{Source: "tool_deadline"}
	}
	match := timeoutTrailer.FindStringSubmatch(text)
	if match == nil {
		return nil
	}
	limit, _ := strconv.ParseInt(match[1], 10, 64)
	return &toolTimeout{Source: "tool_deadline", LimitMS: limit}
}

// Require a failed invocation as well as a deadline indication. Ordinary
// output may describe somebody else's timeout, e.g. a log query result.
func structuredToolTimeout(result *llmprotocol.ToolResult, text string) bool {
	const maxEnvelopeBytes = 16 << 10
	if len(text) > maxEnvelopeBytes || len(result.Content) != 1 ||
		result.Content[0].Kind != llmprotocol.ContentText || (result.IsError != nil && !*result.IsError) {
		return false
	}
	raw, failed := strings.CutPrefix(text, "Error: ")
	raw = strings.TrimSpace(raw)
	if !strings.HasPrefix(raw, "{") {
		return false
	}
	var envelope struct {
		OK       *bool `json:"ok"`
		TimedOut *bool `json:"timed_out"`
		Error    struct {
			Code   string `json:"code"`
			Status string `json:"status"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(raw), &envelope) != nil {
		return false
	}
	if envelope.OK != nil {
		if *envelope.OK {
			return false
		}
		failed = true
	}
	if !failed && result.IsError == nil {
		return false
	}
	timeout := false
	if envelope.TimedOut != nil {
		if !*envelope.TimedOut {
			return false
		}
		timeout = true
	}
	for _, field := range []string{envelope.Error.Code, envelope.Error.Status} {
		switch strings.ToUpper(field) {
		case "DEADLINE_EXCEEDED", "TIMEOUT", "TIMED_OUT":
			timeout = true
		case "":
		default:
			return false
		}
	}
	return timeout
}
