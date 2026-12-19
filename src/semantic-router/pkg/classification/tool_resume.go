package classification

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// A text message can be a new instruction or an interposed notification.
// Do not guess which. Count matching pairs only on the first fresh result
// after the boundary. All normal turn-local evidence remains independent.
func resumedToolRepeats(history []llmprotocol.Message, current *completedCall) int {
	if call, _ := serialToolPair(history[len(history)-2], history[len(history)-1]); call == nil {
		return 0
	}
	seen := map[string]bool{current.call.ID: true}
	count := 0
	// The final assistant/result pair was already validated in this turn.
	for end := len(history) - 2; end > 0; {
		for end > 0 && plainUserText(history[end-1]) {
			end--
		}
		if end < 2 {
			break
		}
		call, result := serialToolPair(history[end-2], history[end-1])
		if call == nil || seen[call.ID] {
			break
		}
		// Compare the full normalized operation and result, never a display
		// excerpt. Equality also preserves the foreground flag and status.
		op := describeToolCall(call).operation
		if op != current.operation {
			break
		}
		key, ok := toolResultKey(&completedCall{operation: op, result: result})
		if !ok || key != current.resultKey {
			break
		}
		seen[call.ID] = true
		count++
		end -= 2
	}
	return count
}

func plainUserText(m llmprotocol.Message) bool {
	if m.Role != llmprotocol.RoleUser || m.WithToolResults || len(m.Content) == 0 {
		return false
	}
	for _, b := range m.Content {
		if b.Kind != llmprotocol.ContentText {
			return false
		}
	}
	return true
}

// Never pair across a boundary, parallel batch or mixed user/result message.
func serialToolPair(a, b llmprotocol.Message) (*llmprotocol.ToolCall, *llmprotocol.ToolResult) {
	if a.Role != llmprotocol.RoleAssistant || (b.Role != llmprotocol.RoleTool && b.Role != llmprotocol.RoleUser) ||
		len(b.Content) != 1 || b.Content[0].Kind != llmprotocol.ContentToolResult {
		return nil, nil
	}
	var call *llmprotocol.ToolCall
	for _, block := range a.Content {
		if block.Kind == llmprotocol.ContentToolCall {
			if call != nil || block.ToolCall == nil {
				return nil, nil
			}
			call = block.ToolCall
		}
	}
	result := b.Content[0].ToolResult
	if call == nil || call.ID == "" || result == nil || result.CallID != call.ID || result.DeferredLink {
		return nil, nil
	}
	return call, result
}
