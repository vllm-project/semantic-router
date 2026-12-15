package classification

import (
	"encoding/hex"
	"encoding/json"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Repetition is local to this instruction. Calls must also have identical
// paired results. A changing result (e.g. a paginated search) is progress.
func repeatedReply(messages []llmprotocol.Message, repeatedResults int) int {
	var previous string
	seen := false
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != llmprotocol.RoleAssistant {
			continue
		}
		var parts []string
		for _, b := range messages[i].Content {
			switch b.Kind {
			case llmprotocol.ContentText, llmprotocol.ContentRefusal:
				if text := strings.TrimSpace(b.Text); text != "" {
					parts = append(parts, string(b.Kind), text)
				}
			case llmprotocol.ContentToolCall:
				if b.ToolCall == nil || repeatedResults == 0 {
					return 0
				}
				op := describeToolCall(b.ToolCall).operation
				parts = append(parts, string(b.Kind), hex.EncodeToString(op[:]))
			default:
				return 0
			}
		}
		if len(parts) == 0 {
			return 0
		}
		data, _ := json.Marshal(parts)
		if seen {
			return conversationBoolCount(previous == string(data))
		}
		previous, seen = string(data), true
	}
	return 0
}
