package classification

import (
	"encoding/json"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// RuntimeMessageName is an optional Chat Completions participant name for
// harness notifications within the same task. It is caller-supplied routing
// context, not authenticated identity, and never grants permission.
const RuntimeMessageName = "vsr_runtime"

const repeatedCallNotice = "You are repeating the exact same tool call with identical arguments. Carefully analyze the previous result before calling again: if the task is not complete, try a different approach or different arguments instead of repeating the call."

const repeatedCallAdvice = "The repeated calls are not making progress. Do not call this tool with these exact arguments again. Inspect the latest result and choose a different action, different arguments, or finish the task if enough evidence has been gathered."

// isToolRuntimeMessage also accepts the legacy DSH repeat notices, but only
// when their complete format and operands agree with an actually completed
// repeated read. Quoted notices, unrelated user instructions, incomplete calls
// and notices about another operation must still open a user turn.
func isToolRuntimeMessage(msg llmprotocol.Message, calls []*completedCall) bool {
	if msg.WithToolResults || msg.ToolResultMedia || msg.Name == RuntimeMessageName {
		return true
	}
	if len(msg.Content) != 1 || msg.Content[0].Kind != llmprotocol.ContentText {
		return false
	}
	text := msg.Content[0].Text
	count := 3
	var name, arguments string
	if text != repeatedCallNotice {
		lines := strings.Split(text, "\n")
		if len(lines) != 5 || lines[0] != "Repeated tool call detected:" || lines[4] != repeatedCallAdvice {
			return false
		}
		var ok bool
		if name, ok = strings.CutPrefix(lines[1], "- tool: "); !ok || strings.TrimSpace(name) == "" {
			return false
		}
		n, ok := strings.CutPrefix(lines[2], "- consecutive_calls: ")
		if !ok {
			return false
		}
		var err error
		count, err = strconv.Atoi(n)
		if err != nil || count < 3 || count > len(calls) {
			return false
		}
		if arguments, ok = strings.CutPrefix(lines[3], "- arguments: "); !ok || !json.Valid([]byte(arguments)) {
			return false
		}
	}
	if len(calls) < count {
		return false
	}
	last := calls[len(calls)-1]
	action := describeToolCall(last.call)
	if !readOnlyToolAction(last.call, action) {
		return false
	}
	if name != "" {
		claimed := *last.call
		claimed.Name, claimed.Arguments = name, arguments
		if describeToolCall(&claimed).operation != action.operation {
			return false
		}
	}
	var result string
	lastCompletion := 0
	for _, item := range calls[len(calls)-count:] {
		if item.ambiguous || item.result == nil || item.issued <= lastCompletion || describeToolCall(item.call).operation != action.operation {
			return false
		}
		observed, incomplete := visibleToolResult(item.result)
		if incomplete || strings.TrimSpace(observed) == "" || (result != "" && result != observed) || terminatedShell.MatchString(observed) {
			return false
		}
		result, lastCompletion = observed, item.completed
	}
	return true
}
