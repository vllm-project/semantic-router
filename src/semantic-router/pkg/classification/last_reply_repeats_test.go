package classification

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestLastReplyRepeats(t *testing.T) {
	text := llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "checking"}}}
	for _, tc := range []struct {
		name string
		msgs []llmprotocol.Message
		want int
	}{
		{"same text", []llmprotocol.Message{text, text}, 1},
		{"new task", []llmprotocol.Message{text, {Role: llmprotocol.RoleUser}, text}, 0},
		{"empty", []llmprotocol.Message{text, {Role: llmprotocol.RoleAssistant}, text}, 0},
	} {
		if p := RequestToolEvidence(&llmprotocol.Request{Messages: tc.msgs})().Progress(); p.RepeatedReplies != tc.want {
			t.Fatalf("%s: %+v", tc.name, p)
		}
	}
	var req llmprotocol.Request
	progressRun(&req, "a", "poll", "1")
	if p := progressRun(&req, "b", "poll", "2").Progress(); p.RepeatedReplies != 0 {
		t.Fatalf("poll: %+v", p)
	}
	if p := progressRun(&req, "c", "poll", "2").Progress(); p.RepeatedReplies != 1 {
		t.Fatalf("repeat: %+v", p)
	}
	req.Messages[4].Content[0].ToolCall.Namespace = "other"
	if p := RequestToolEvidence(&req)().Progress(); p.RepeatedReplies != 0 {
		t.Fatalf("other tool: %+v", p)
	}
}
