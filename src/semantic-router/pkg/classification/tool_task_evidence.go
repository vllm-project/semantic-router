package classification

import (
	"encoding/json"
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// These observations are not a persisted semantic verdict. Keep the first
// executions and recent changes/checks visible so a question can compare a
// reproduction with its later repair, even after many intervening reads.
// A successful process exit alone must not mark task behavior as recovered.
func taskToolObservations(calls []*completedCall, turn int) []toolObservation {
	var observations []toolObservation
	for _, item := range calls {
		if item.turn != turn || item.ambiguous || item.result == nil {
			continue
		}
		action := describeToolCall(item.call)
		kind := taskObservationKind(item, action)
		if kind == "" {
			continue
		}
		view := item.view
		view.Kind = kind
		observations = append(observations, view)
	}
	return boundTaskObservations(observations, config.MaxSystemOneRecentToolCalls)
}

func taskObservationKind(item *completedCall, action toolAction) string {
	switch strings.ToLower(item.call.Name) {
	case "edit", "write", "write_file", "apply_patch", "replace", "replace_in_file":
		return "change"
	}
	if !shellTool(item.call.Name) || action.command == "" || knownToolArgumentRepair(item) {
		return ""
	}
	if action.verification || len(item.view.Checks) > 0 {
		return "check"
	}
	if readOnlyToolAction(item.call, action) || inspectionCommand.MatchString(action.command) {
		return ""
	}
	return "execution"
}

// Inspection commands are excluded only when the entire command is a single
// conventional read/search (optionally following cd). Mixed scripts remain
// observations; guessing that an arbitrary shell program is read-only would
// hide reproductions and changes.
var inspectionCommand = regexp.MustCompile(`^(?:cd [a-zA-Z0-9_./-]+ && )?(?:(?:ls|find|grep|rg|cat|head|tail|sed -n)\s+[^\n;&|]*|git (?:status|diff|log|show)\b[^\n;&|]*)$`)

func boundTaskObservations(items []toolObservation, n int) []toolObservation {
	if n <= 0 {
		return nil
	}
	if len(items) <= n {
		return items
	}
	// Reserve a third for early reproductions. The remaining entries show
	// the latest attempted fixes and validations in chronological order.
	head := max(1, n/3)
	if n == 1 {
		return items[len(items)-1:]
	}
	bounded := append([]toolObservation(nil), items[:head]...)
	return append(bounded, items[len(items)-(n-head):]...)
}

func (e *ToolEvidence) taskCalls(n int) []toolObservation {
	return boundTaskObservations(e.task, n)
}

func (e *ToolEvidence) taskContext(n int) string {
	return renderToolObservations(e.taskCalls(n))
}

// Only a missing descriptive label on an otherwise specified shell operation
// is a mechanically known repair. Missing commands/paths, malformed JSON,
// arbitrary error text and actual execution failures do not qualify.
func knownToolArgumentRepair(item *completedCall) bool {
	if item.result == nil || item.ambiguous || !shellTool(item.call.Name) {
		return false
	}
	text, incomplete := visibleToolResult(item.result)
	if incomplete || strings.TrimSpace(text) != `Error: invalid arguments: missing required property "description"` {
		return false
	}
	var args map[string]json.RawMessage
	if json.Unmarshal([]byte(item.call.Arguments), &args) != nil || args == nil {
		return false
	}
	if _, present := args["description"]; present {
		return false
	}
	return describeToolCall(item.call).command != ""
}
