package classification

import (
	"crypto/sha256"
	"encoding/json"
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolProgress contains observations, not a model preference. It is rebuilt
// from visible history, so routing does not require learning or session locks.
type ToolProgress struct {
	CompletedToolCalls  int  `json:"completed_tool_calls"`
	ToolArgumentRepair  int  `json:"tool_argument_repair"`
	RepeatedReadResults int  `json:"repeated_read_results"`
	UnresolvedTests     int  `json:"unresolved_tests"`
	RecentErrors        int  `json:"recent_errors"`
	Incomplete          bool `json:"incomplete"`
	RepairFailures      int  `json:"repair_failures"`
	RecoveredFailures   int  `json:"recovered_failures"`
	FailureReview       int  `json:"failure_review"`
}

func (e *ToolEvidence) Progress() ToolProgress { return e.progress }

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
	}
	return p
}

// Deliberately narrow: arbitrary shell programs can write or intentionally
// poll. Do not infer progress from changing a description, or lack of progress
// from equal stdout of edits and tests. More tools can add explicit readers.
var boundedShellRead = regexp.MustCompile(`^(?:cd [a-zA-Z0-9_./-]+ && )?(?:cat [a-zA-Z0-9_./ -]+|(?:head|tail) (?:-n [0-9]+ )?[a-zA-Z0-9_./ -]+|sed -n ['"]?[0-9]+(?:,[0-9]+)?p['"]? [a-zA-Z0-9_./-]+)$`)

func readOnlyToolAction(call *llmprotocol.ToolCall, action toolAction) bool {
	if runsInBackground(call.Arguments) || action.target == "" {
		return false
	}
	switch strings.ToLower(call.Name) {
	case "read", "read_file":
		return true
	}
	return shellTool(call.Name) && boundedShellRead.MatchString(strings.TrimSpace(action.command)) &&
		!strings.Contains(action.command, " -f ") && !strings.Contains(action.command, " -F ")
}
