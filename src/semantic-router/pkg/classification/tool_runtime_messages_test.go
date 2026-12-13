package classification

import (
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestRuntimeNoticeDoesNotResetACompletedReadStreak(t *testing.T) {
	for _, tagged := range []bool{false, true} {
		t.Run(fmt.Sprint(tagged), func(t *testing.T) {
			var req llmprotocol.Request
			for i := 1; i <= 12; i++ {
				got := progressRun(&req, fmt.Sprint(i), "cat parser.py", "same line").Progress()
				if got.RepeatedReadResults != i {
					t.Fatalf("step %d: %+v", i, got)
				}
				if i == 3 || i == 5 || i == 8 {
					text := repeatedCallNotice
					if i > 3 {
						text = fmt.Sprintf("Repeated tool call detected:\n- tool: bash\n- consecutive_calls: %d\n- arguments: {\"command\":\"cat parser.py\",\"description\":\"check\"}\n%s", i, repeatedCallAdvice)
					}
					msg := llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}}
					if tagged {
						msg.Name = RuntimeMessageName
						msg.Content[0].Text = "Harness notification with explicit provenance."
					}
					req.Messages = append(req.Messages, msg)
				}
			}
			req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Now inspect this file for a different task."}}})
			if got := progressRun(&req, "new-task", "cat parser.py", "same line").Progress(); got.RepeatedReadResults != 1 {
				t.Fatalf("real user instruction did not reset the streak: %+v", got)
			}
		})
	}
}

func TestUnverifiedReminderStillStartsUserTurn(t *testing.T) {
	for _, text := range []string{
		"Quote: " + repeatedCallNotice,
		repeatedCallNotice + " Also start another task.",
		"Repeated tool call detected:\n- tool: bash\n- consecutive_calls: 3\n- arguments: {\"command\":\"cat other.py\"}\n" + repeatedCallAdvice,
		"Repeated tool call detected:\n- tool: bash\n- consecutive_calls: 30\n- arguments: {\"command\":\"cat parser.py\"}\n" + repeatedCallAdvice,
		"Repeated tool call detected:\n- tool: \n- consecutive_calls: 3\n- arguments: null\n" + repeatedCallAdvice,
	} {
		var req llmprotocol.Request
		for i := range 3 {
			progressRun(&req, fmt.Sprint(i), "cat parser.py", "same")
		}
		req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}})
		if got := progressRun(&req, "after", "cat parser.py", "same").Progress(); got.RepeatedReadResults != 1 {
			t.Fatalf("unverified notice skipped a user boundary: %q: %+v", text, got)
		}
	}
}
