package classification

import (
	"encoding/json"
	"slices"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolEvidence is reconstructed from the request. It is never shared between sessions.
type ToolEvidence struct {
	calls    []toolObservation
	active   []toolObservation
	task     []toolObservation
	unpaired bool
	progress ToolProgress
	review   []toolObservation
}

// RequestToolEvidence defers the extra walk and argument decoding until a configured
// rule needs them. Concurrent questions on the same request share its projection.
func RequestToolEvidence(req *llmprotocol.Request) func() *ToolEvidence {
	if req == nil {
		return nil
	}
	return sync.OnceValue(func() *ToolEvidence { return projectToolEvidence(req) })
}

type completedCall struct {
	call              *llmprotocol.ToolCall
	result            *llmprotocol.ToolResult
	issued, completed int
	turn              int
	ambiguous         bool
	view              toolObservation
	batch             int
	failures          []string
	recoveries        []string
	successes         []string
}

type toolObservation struct {
	Kind          string         `json:"kind,omitempty"`
	Tool          string         `json:"tool"`
	Operation     string         `json:"operation,omitempty"`
	Target        string         `json:"target,omitempty"`
	Result        string         `json:"result,omitempty"`
	Outcome       string         `json:"outcome,omitempty"`
	Timeout       *toolTimeout   `json:"timeout,omitempty"`
	Checks        []toolCheck    `json:"checks,omitempty"`
	CheckCounts   map[string]int `json:"check_counts,omitempty"`
	OmittedChecks int            `json:"omitted_checks,omitempty"`
	incomplete    bool
}

func projectToolEvidence(req *llmprotocol.Request) *ToolEvidence {
	out := &ToolEvidence{}
	byID := make(map[string]*completedCall)
	var calls, completions []*completedCall
	position := 0
	turn := 0
	for batch, msg := range req.Messages {
		if startsToolEvidenceTurn(msg, calls) {
			turn++
		}
		for _, block := range msg.Content {
			position++
			switch {
			case block.Kind == llmprotocol.ContentToolCall && msg.Role == llmprotocol.RoleAssistant && block.ToolCall != nil:
				call := block.ToolCall
				if call.ID == "" {
					out.unpaired = true
					continue
				}
				if prev := byID[call.ID]; prev != nil {
					prev.ambiguous, out.unpaired = true, true
					continue
				}
				item := &completedCall{call: call, issued: position, turn: turn, batch: batch}
				byID[call.ID] = item
				calls = append(calls, item)
			case block.Kind == llmprotocol.ContentToolResult && (msg.Role == llmprotocol.RoleTool || msg.Role == llmprotocol.RoleUser):
				if block.ToolResult == nil {
					out.unpaired = true
					continue
				}
				item := byID[block.ToolResult.CallID]
				if item == nil {
					out.unpaired = true
					continue
				}
				if item.result != nil {
					item.ambiguous, out.unpaired = true, true
					continue
				}
				item.result, item.completed = block.ToolResult, position
				completions = append(completions, item)
			}
		}
	}
	pending := make(toolFailures)
	named := make(namedToolFailures)
	for _, item := range completions {
		if item.ambiguous {
			continue
		}
		action := describeToolCall(item.call)
		text, incomplete := visibleToolResult(item.result)
		item.view = toolObservation{
			Tool: action.name, Target: routingView(action.target, 420, .25),
			Operation: routingView(action.description, 200, .25), Result: routingView(text, 780, .25),
			Timeout: observedToolTimeout(item, action, text, incomplete),
		}
		item.view.incomplete = incomplete || item.view.Target != action.target ||
			item.view.Result != text || item.view.Operation != action.description
		pending.observe(req.Trusted.SourceFormat, item, action, text, incomplete)
		named.observe(req.Trusted.SourceFormat, item, action, text, incomplete)
	}
	// Both the recent view and its operational errors follow issue order.
	// Test failures remain visible through unrelated reads, edits and passes.
	completed := 0
	for i := len(calls) - 1; i >= 0; i-- {
		item := calls[i]
		if item.result == nil || item.ambiguous {
			continue
		}
		completed++
		if completed <= config.MaxSystemOneRecentToolCalls {
			out.calls = append(out.calls, item.view)
		}
		if item.view.Outcome == "test_failed" || (completed <= 2 && item.view.Outcome == "failed") {
			out.active = append(out.active, item.view)
		}
	}
	slices.Reverse(out.calls)
	slices.Reverse(out.active)
	out.active = append(out.active, named.active()...)
	out.task = taskToolObservations(calls, turn)
	out.progress = projectToolProgress(calls, turn, out)
	out.projectRecoveryEvents(calls, turn)
	return out
}

func visibleToolResult(result *llmprotocol.ToolResult) (string, bool) {
	var texts []string
	var incomplete bool
	for _, block := range result.Content {
		switch block.Kind {
		case llmprotocol.ContentText, llmprotocol.ContentRefusal:
			texts = append(texts, block.Text)
		default:
			incomplete = true
		}
	}
	return stripToolFormatting(strings.Join(texts, "\n")), incomplete
}

func (e *ToolEvidence) last(n int) []toolObservation {
	if n <= 0 {
		return nil
	}
	return e.calls[max(0, len(e.calls)-n):]
}

func renderToolObservations(observations []toolObservation) string {
	if len(observations) == 0 {
		return ""
	}
	// Observations contain only JSON-safe evidence fields.
	b, _ := json.Marshal(observations)
	return string(b)
}

func (e *ToolEvidence) recent(n int) string { return renderToolObservations(e.last(n)) }
func (e *ToolEvidence) failures() string    { return renderToolObservations(e.active) }
func (e *ToolEvidence) has(input config.SystemOneInput) bool {
	return (input.RecentToolCalls > 0 && len(e.calls) > 0) || (input.ActiveToolFailures && len(e.active) > 0) || (input.TaskToolCalls > 0 && len(e.task) > 0) || (input.ToolFailureReview && len(e.review) > 0)
}

func (e *ToolEvidence) incomplete(input config.SystemOneInput) bool {
	if e.unpaired {
		return true
	}
	for _, o := range e.last(input.RecentToolCalls) {
		if o.incomplete {
			return true
		}
	}
	for _, o := range e.taskCalls(input.TaskToolCalls) {
		if o.incomplete {
			return true
		}
	}
	if input.ActiveToolFailures {
		for _, o := range e.active {
			if o.incomplete {
				return true
			}
		}
	}
	if input.ToolFailureReview {
		for _, o := range e.review {
			if o.incomplete {
				return true
			}
		}
	}
	return false
}
