package classification

import (
	"crypto/sha256"
	"encoding/json"
	"regexp"
	"strings"
)

// Recovery events describe the latest completed assistant tool batch. An old
// unresolved failure stays in the ledger, but is not a new escalation event.
// All state is reconstructed from this request, without model affinity.
func (e *ToolEvidence) projectRecoveryEvents(calls []*completedCall, turn int) {
	latest := -1
	for _, item := range calls {
		if item.turn == turn {
			latest = max(latest, item.batch)
		}
	}
	failures := make(map[string]int)
	verified := make(map[string]int)
	reviews := make(map[[sha256.Size]byte]int)
	lastChange := 0
	var pending bool
	for _, item := range calls {
		if item.turn != turn {
			continue
		}
		if item.ambiguous || item.result == nil {
			pending = true
			continue
		}
		action := describeToolCall(item.call)
		text, incomplete := visibleToolResult(item.result)
		current := item.batch == latest
		for _, key := range item.recoveries {
			if current && failures[key] > 0 {
				e.progress.RecoveredFailures++
			}
			delete(failures, key)
		}
		for _, key := range item.successes {
			delete(failures, key)
			verified[key] = max(verified[key], item.completed)
		}
		for _, key := range item.failures {
			previous := failures[key]
			// A repeated sequential failure, or a test failure after an
			// observed edit, is repair feedback. A first baseline failure is not.
			afterChange := !strings.HasPrefix(key, "false:") && lastChange > verified[key] && item.issued > lastChange
			if current && !knownToolArgumentRepair(item) && !incomplete &&
				((previous > 0 && item.issued > previous) || afterChange) {
				e.progress.RepairFailures++
			}
			failures[key] = max(previous, item.completed)
		}
		if mutationCompleted(item, action, text, incomplete) {
			lastChange = max(lastChange, item.completed)
		}
		if !failureNeedsReview(item, action, text, incomplete) {
			delete(reviews, action.operation)
			continue
		}
		previous := reviews[action.operation]
		reviews[action.operation] = item.completed
		// Only ask when the answer could support repair escalation: after
		// a visible edit or a repeated report from the same operation.
		if current && ((lastChange > 0 && item.issued > lastChange) || (previous > 0 && item.issued > previous)) {
			view := item.view
			view.Kind = "unclassified_result"
			view.Result = reviewExcerpt(text)
			e.review = append(e.review, view)
		}
	}
	// Parallel/pending observations cannot establish a sequential repair.
	// A native repair failure already supplies evidence; no semantic call is
	// needed to choose the recovery lane. Never send a partial review batch.
	if pending || e.unpaired {
		e.progress.RepairFailures, e.progress.RecoveredFailures = 0, 0
	}
	if pending || e.unpaired || e.progress.RepairFailures > 0 || len(e.review) != 1 {
		e.review = nil
	}
	e.progress.FailureReview = len(e.review)
}

var (
	localFailureMarker   = regexp.MustCompile(`(?mi)(?:\b(?:error|exception|failed|failure|traceback|mismatch|unexpected|incorrect)\b|\bexpected\b.*\b(?:got|actual)\b|^FAIL\s)`)
	explicitPatchCommand = regexp.MustCompile(`^\s*(?:cd [a-zA-Z0-9_./-]+\s*&&\s*)?(?:apply_patch|patch|git apply)\b`)
)

func mutationCompleted(item *completedCall, action toolAction, text string, incomplete bool) bool {
	if incomplete || len(item.failures) != 0 || runsInBackground(item.call.Arguments) || strings.Contains(text, "Process running with session ID ") {
		return false
	}
	switch strings.ToLower(item.call.Name) {
	case "edit", "write", "write_file", "apply_patch", "replace", "replace_in_file":
		return true
	case "str_replace_editor":
		var args struct {
			Command string `json:"command"`
		}
		if json.Unmarshal([]byte(item.call.Arguments), &args) == nil {
			return args.Command == "str_replace" || args.Command == "create" || args.Command == "insert"
		}
	}
	return shellTool(item.call.Name) && explicitPatchCommand.MatchString(action.command) && !operationError(item.call, text, ToolResultUnknown)
}

func failureNeedsReview(item *completedCall, action toolAction, text string, incomplete bool) bool {
	if incomplete || len(item.failures) != 0 || len(item.recoveries) != 0 || item.view.Outcome != "" || knownToolArgumentRepair(item) ||
		!shellTool(item.call.Name) || action.command == "" || runsInBackground(item.call.Arguments) ||
		strings.Contains(text, "Process running with session ID ") || terminatedShell.MatchString(text) ||
		readOnlyToolAction(item.call, action) || boundedReadSequence(action.command) || inspectionCommand.MatchString(action.command) {
		return false
	}
	return localFailureMarker.MatchString(text)
}

var simpleChangeDirectory = regexp.MustCompile(`^cd [a-zA-Z0-9_./-]+$`)

// A chain of bounded reads still only quotes source/log text. Keep this
// separate from the repetition detector: mixed scripts are never excluded.
func boundedReadSequence(command string) bool {
	parts := strings.Split(command, "&&")
	if len(parts) < 2 {
		return false
	}
	if simpleChangeDirectory.MatchString(strings.TrimSpace(parts[0])) {
		parts = parts[1:]
	}
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if !boundedShellRead.MatchString(part) || strings.Contains(part, " -f ") || strings.Contains(part, " -F ") {
			return false
		}
	}
	return true
}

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
