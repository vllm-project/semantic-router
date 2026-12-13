package classification

import (
	"crypto/sha256"
	"encoding/json"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolProgress contains observations, not a model preference. It is rebuilt
// from visible history, so routing does not require learning or session locks.
type ToolProgress struct {
	CompletedToolCalls    int  `json:"completed_tool_calls"`
	ToolArgumentRepair    int  `json:"tool_argument_repair"`
	RepeatedReadResults   int  `json:"repeated_read_results"`
	UnresolvedTests       int  `json:"unresolved_tests"`
	RecentErrors          int  `json:"recent_errors"`
	Incomplete            bool `json:"incomplete"`
	RepairFailures        int  `json:"repair_failures"`
	RecoveredFailures     int  `json:"recovered_failures"`
	FailureReview         int  `json:"failure_review"`
	ToolTimeouts          int  `json:"tool_timeouts"`
	PreEditRepeatedOutput int  `json:"pre_edit_repeated_output"`
}

func (e *ToolEvidence) Progress() ToolProgress { return e.progress }

// The lazy extractor and the held-decision shortcut must agree on every
// conversation source that depends on paired tool results.
func readsToolProgress(source string) bool {
	switch source {
	case "repeated_tool_read", "unresolved_test_failure", "recent_tool_error", "tool_evidence_incomplete",
		"completed_tool_call", "tool_argument_repair", "tool_repair_failure", "tool_failure_recovered",
		"tool_failure_review", "tool_timeout", "pre_edit_repeated_output":
		return true
	}
	return false
}

// MarshalJSON exposes the same bounded, visible evidence used for routing.
// Offline prefix replay can audit it without invoking a semantic model.
func (e *ToolEvidence) MarshalJSON() ([]byte, error) {
	return json.Marshal(struct {
		Progress ToolProgress      `json:"progress"`
		Recent   []toolObservation `json:"recent_calls"`
		Active   []toolObservation `json:"active_failures"`
		Task     []toolObservation `json:"task_tool_calls"`
		Review   []toolObservation `json:"tool_failure_review,omitempty"`
	}{e.progress, e.last(2), e.active, e.task, e.review})
}

func startsToolEvidenceTurn(msg llmprotocol.Message, calls []*completedCall) bool {
	if msg.Role != llmprotocol.RoleUser {
		return false
	}
	if isToolRuntimeMessage(msg, calls) {
		return false
	}
	for _, block := range msg.Content {
		if block.Kind == llmprotocol.ContentToolResult {
			return false
		}
	}
	return true
}

func projectToolProgress(calls []*completedCall, turn int, evidence *ToolEvidence) ToolProgress {
	p := ToolProgress{Incomplete: evidence.unpaired}
	for _, item := range evidence.active {
		switch item.Outcome {
		case "test_failed":
			p.UnresolvedTests++
		case "failed":
			p.RecentErrors++
		}
		p.Incomplete = p.Incomplete || item.incomplete
	}
	var previous [sha256.Size]byte
	var previousArgumentRepair [sha256.Size]byte
	var probes probeRun
	lastCompletion := 0
	var pending bool
	for _, item := range calls {
		if item.turn != turn {
			continue
		}
		if item.ambiguous || item.result == nil {
			p.RepeatedReadResults = 0
			p.Incomplete = true
			pending = true
			continue
		}
		p.CompletedToolCalls++
		action := describeToolCall(item.call)
		if knownToolArgumentRepair(item) && item.issued > lastCompletion {
			if p.ToolArgumentRepair > 0 && action.operation == previousArgumentRepair {
				p.ToolArgumentRepair++
			} else {
				p.ToolArgumentRepair = 1
			}
			previousArgumentRepair = action.operation
		} else {
			p.ToolArgumentRepair = 0
		}
		text, incomplete := visibleToolResult(item.result)
		text = strings.TrimSpace(text)
		probes.observe(item, action, text, incomplete, item.issued > lastCompletion)
		// Only sequential, completed reads count. Parallel observations,
		// opaque results, polling and commands that may write cannot establish
		// a no-progress streak merely by printing the same text.
		if item.issued <= lastCompletion || incomplete || text == "" ||
			!readOnlyToolAction(item.call, action) ||
			terminatedShell.MatchString(text) || strings.Contains(text, "Process running with session ID ") {
			p.RepeatedReadResults = 0
			lastCompletion = max(lastCompletion, item.completed)
			continue
		}
		key := sha256.Sum256(append(action.operation[:], []byte(text)...))
		if p.RepeatedReadResults == 0 || key != previous {
			p.RepeatedReadResults = 1
		} else {
			p.RepeatedReadResults++
		}
		previous, lastCompletion = key, item.completed
	}
	// An older unfinished call may still be doing work while later reads run.
	// Those reads alone cannot establish a sequential no-progress episode.
	if evidence.unpaired || pending {
		p.RepeatedReadResults = 0
		p.ToolArgumentRepair = 0
	} else {
		p.PreEditRepeatedOutput = probes.count
	}
	return p
}

func readOnlyToolAction(call *llmprotocol.ToolCall, action toolAction) bool {
	if runsInBackground(call.Arguments) || action.target == "" {
		return false
	}
	switch strings.ToLower(call.Name) {
	case "read", "read_file":
		return true
	}
	return shellTool(call.Name) && boundedReadSequence(action.command)
}
