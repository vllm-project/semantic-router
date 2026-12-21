package classification

import (
	"crypto/sha256"
	"encoding/json"
	"slices"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// ToolEvidence is reconstructed from the request. It is never shared between sessions.
type ToolEvidence struct {
	batches      map[string]toolBatch
	parentBatch  string
	revisited    bool
	outcomes     toolOutcomeTimeline
	replyRepeats int
	calls        []toolObservation
	active       []toolObservation
	task         []toolObservation
	unpaired     bool
	progress     ToolProgress
	review       []toolObservation
	probe        []toolObservation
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
	call                                         *llmprotocol.ToolCall
	result                                       *llmprotocol.ToolResult
	issued, completed                            int
	ambiguous                                    bool
	requiresRetry                                bool
	failedSince                                  int
	testFailed                                   bool
	view                                         toolObservation
	batch                                        int
	operation                                    [sha256.Size]byte
	resultKey, outputKey                         [sha256.Size]byte
	failed, recovered, repeated, review, partial bool
}

type toolObservation struct {
	Kind       string       `json:"kind,omitempty"`
	Tool       string       `json:"tool"`
	Operation  string       `json:"operation,omitempty"`
	Target     string       `json:"target,omitempty"`
	Result     string       `json:"result,omitempty"`
	Outcome    string       `json:"outcome,omitempty"`
	Timeout    *toolTimeout `json:"timeout,omitempty"`
	incomplete bool
}

func projectToolEvidence(req *llmprotocol.Request) *ToolEvidence {
	out := &ToolEvidence{}
	byID := make(map[string]*completedCall)
	var calls, completions []*completedCall
	position := 0
	// Never associate IDs or carry failures across a new user instruction.
	messages := currentToolTurn(req.Messages)
	for batch, msg := range messages {
		for _, block := range msg.Content {
			position++
			switch {
			case block.Kind == llmprotocol.ContentToolCall && msg.Role == llmprotocol.RoleAssistant:
				call := block.ToolCall
				if call == nil || call.ID == "" || call.Name == "" {
					out.unpaired = true
					continue
				}
				if prev := byID[call.ID]; prev != nil {
					prev.ambiguous = true
					out.unpaired = true
					continue
				}
				item := &completedCall{call: call, issued: position, batch: batch}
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
					item.ambiguous = true
					out.unpaired = true
					continue
				}
				item.result, item.completed = block.ToolResult, position
				completions = append(completions, item)
			}
		}
	}
	pending := make(toolFailures)
	for _, item := range completions {
		if item.ambiguous {
			continue
		}
		action := describeToolCall(item.call)
		text, incomplete := visibleToolResult(item.result)
		item.view = toolObservation{
			Tool: action.name, Target: routingView(action.target, 420, .25),
			Operation: routingView(action.description, 200, .25), Result: routingView(text, 780, .25),
			Timeout: observedToolTimeout(item, text, incomplete),
		}
		item.view.incomplete = incomplete || item.view.Target != action.target ||
			item.view.Result != text || item.view.Operation != action.description
		pending.observe(req.Trusted.SourceFormat, item, action, text, incomplete)
		item.operation = action.operation
		item.outputKey = sha256.Sum256([]byte(text))
		item.partial = incomplete
		key, ok := toolResultKey(item)
		item.resultKey = key
		item.partial = item.partial || !ok
		item.review = !incomplete && item.view.Outcome == "" && localFailureMarker.MatchString(text)
	}
	// Both the recent view and its operational errors follow issue order.
	// Test failures remain visible through unrelated reads, edits and passes.
	completed := 0
	for i := len(calls) - 1; i >= 0; i-- {
		item := calls[i]
		if item.result == nil || item.ambiguous {
			out.unpaired = true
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
	out.progress.HasOpenFailures = len(pending) > 0
	out.task = taskToolObservations(calls)
	out.projectToolProgress(messages, calls, pending)
	out.progress.corroboratePlateau(req.Messages, messages, calls)
	// Only a new, completed foreground call can corroborate a repeat. Never
	// import another instruction's failures, batch keys or hold state.
	if len(messages) == 3 && len(calls) == 1 && out.outcomes.feedback && !out.progress.Incomplete &&
		plainUserText(messages[0]) && calls[0].batch == 1 {
		out.progress.ResumedToolRepeats = resumedToolRepeats(req.Messages, calls[0])
	}
	return out
}

func currentToolTurn(messages []llmprotocol.Message) []llmprotocol.Message {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != llmprotocol.RoleUser || messages[i].WithToolResults {
			continue
		}
		result := false
		for _, b := range messages[i].Content {
			if b.Kind == llmprotocol.ContentToolResult {
				result = true
				break
			}
		}
		if !result {
			return messages[i:]
		}
	}
	return messages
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
	return (input.RecentToolCalls > 0 && len(e.calls) > 0) || (input.ActiveToolFailures && len(e.active) > 0) || (input.TaskToolCalls > 0 && len(e.task) > 0) || len(e.reviewInput(input)) > 0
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
	for _, o := range e.reviewInput(input) {
		if o.incomplete {
			return true
		}
	}
	return false
}
