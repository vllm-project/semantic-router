package classification

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolRecoveryFollowup(t *testing.T) {
	const line = "Rendering the next set of measurements will take a moment."
	const excerpt = "Rendering the next set of measurements"
	const other = "重复生成的这一段内容需要换一种解决方式才能得到新的结果"
	const table = "| 12 | 32 | - | - | - | pending measurements |"
	text := func(role llmprotocol.Role, s string) llmprotocol.Message {
		return llmprotocol.Message{Role: role, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: s}}}
	}
	repeated := strings.Repeat(line+"\n", 3)
	for _, tc := range []struct {
		name, reply, followup string
		want                  bool
	}{
		{"excerpt", repeated, "Try another route instead of: " + excerpt, true},
		{"unicode", strings.Repeat(other+"\n", 3), "不要再输出「" + other + "」", true},
		{"structured line", strings.Repeat(table+"\n", 3), "Review " + table, true},
		{"only a common prefix", strings.Repeat(table+"\n", 3), table[:24], false},
		{"ordinary question", repeated, "Can we discuss a different task?", false},
		{"single quotation", line, excerpt, false},
		{"two references", strings.Repeat(line+"\n", 2), excerpt, false},
		{"short", strings.Repeat("pending\n", 30), "pending", false},
		{"punctuation", strings.Repeat("------------------------------\n", 4), strings.Repeat("-", 30), false},
		{"oversized reply", strings.Repeat(line+"\n", 500), excerpt, false},
		{"oversized followup", repeated, strings.Repeat(excerpt, 200), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			history := []llmprotocol.Message{
				evidenceCall("a", "measure", "{}"), evidenceResult("a", "complete"),
				text(llmprotocol.RoleAssistant, tc.reply), text(llmprotocol.RoleUser, tc.followup),
			}
			if ToolRecoveryFollowup(history) != tc.want {
				t.Fatalf("expected recovery=%t", tc.want)
			}
			if ToolRecoveryFollowup(history[2:]) || ToolRecoveryFollowup(append(history, history[3])) {
				t.Fatal("recovery requires the immediately preceding tool exchange")
			}
			history[1] = evidenceResult("unrelated", "complete")
			if ToolRecoveryFollowup(history) {
				t.Fatal("unpaired result")
			}
		})
	}
}
