package classification

import (
	"regexp"
	"strconv"
	"strings"
)

// A tool timeout belongs to one completed call, even when a downstream
// pipeline stage exited successfully. A configured deadline alone says nothing.
type toolTimeout struct {
	Source        string `json:"source"`
	LimitMS       int64  `json:"limit_ms,omitempty"`
	ElapsedMS     *int64 `json:"elapsed_ms,omitempty"`
	FirstExitCode *int   `json:"first_exit_code,omitempty"`
	ExitCode      *int   `json:"exit_code,omitempty"`
}

var (
	dshTimeoutTrailer = regexp.MustCompile(`(?:^|\n)\[timed out after ([1-9][0-9]{0,12})ms\](?:\n\[killed by signal: [A-Z0-9]+\])?$`)
	toolExitTrailer   = regexp.MustCompile(`(?:^|\n)\[tool execution: first_exit_code=124 exit_code=([0-9]{1,3}) elapsed_ms=([0-9]{1,13})\](?:\n\[exit code: ([0-9]{1,3})\])?$`)
	// Only a leading deadline wrapper qualifies. Reject compound scripts
	// whose final pipeline could be unrelated to the timeout command.
	deadlinePrefix = regexp.MustCompile(`^[ \t]*(?:cd[ \t]+[\w./-]+[ \t]*&&[ \t]*)?(?:/(?:[\w.+-]+/)*)?timeout[ \t]+(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)[smhd]?[ \t]+`)
	deadlineBody   = regexp.MustCompile(`^(?:[^\x60$\\'"&;\r\n|]+|'[^']*'|"[^"$\x60\\]*"|2>&1|\|)+$`)
)

func observedToolTimeout(item *completedCall, action toolAction, text string, incomplete bool) *toolTimeout {
	if incomplete || !shellTool(item.call.Name) || action.command == "" || runsInBackground(item.call.Arguments) {
		return nil
	}
	text = strings.TrimSpace(text)
	if strings.Contains(text, "Process running with session ID ") {
		return nil
	}
	if match := dshTimeoutTrailer.FindStringSubmatch(text); match != nil && !readOnlyToolAction(item.call, action) {
		limit, _ := strconv.ParseInt(match[1], 10, 64)
		return &toolTimeout{Source: "tool_deadline", LimitMS: limit}
	}
	prefix := deadlinePrefix.FindStringIndex(action.command)
	if prefix == nil {
		return nil
	}
	body := strings.TrimSpace(action.command[prefix[1]:])
	if !deadlineBody.MatchString(body) || strings.Contains(body, "||") {
		return nil
	}
	first := 124
	if match := toolExitTrailer.FindStringSubmatch(text); match != nil {
		exit, _ := strconv.Atoi(match[1])
		if exit > 255 || (match[3] != "" && match[3] != match[1]) {
			return nil
		}
		elapsed, _ := strconv.ParseInt(match[2], 10, 64)
		return &toolTimeout{Source: "pipeline", FirstExitCode: &first, ExitCode: &exit, ElapsedMS: &elapsed}
	}
	// Status 124 is the timeout utility's convention. The outer exit of
	// a pipeline alone cannot attribute a failure to its first stage.
	if !strings.Contains(body, "|") && (text == "[exit code: 124]" || strings.HasSuffix(text, "\n[exit code: 124]")) {
		return &toolTimeout{Source: "timeout_exit", ExitCode: &first}
	}
	return nil
}
