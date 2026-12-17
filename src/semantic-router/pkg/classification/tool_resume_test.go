package classification

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestResumedToolRepeatRequiresFreshEvidence(t *testing.T) {
	user := llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "any text"}}}
	req := llmprotocol.Request{Messages: []llmprotocol.Message{user}}
	first := progressRun(&req, "a", "check", "Error: busy")
	req.Messages = append(req.Messages, user)
	if p := RequestToolEvidence(&req)().Progress(); p.ResumedToolRepeats != 0 || p.HasOpenFailures {
		t.Fatalf("a message alone must not inherit a failure or a repeat: %+v", p)
	}
	if p := progressRun(&req, "b", "check", "Error: busy").Progress(); p.ResumedToolRepeats != 1 || p.RepairFailures != 0 {
		t.Fatalf("first fresh result: %+v", p)
	}
	req.Messages = append(req.Messages, user, user)
	next := progressRun(&req, "c", "check", "Error: busy")
	p := next.Progress()
	if p.ResumedToolRepeats != 2 || p.RepeatedToolResults != 0 || p.CompletedToolCalls != 1 ||
		p.RepairFailures != 0 || next.IncludesBatch(first.Progress().BatchKey) {
		t.Fatalf("only the repeat count may cross the boundary: %+v", p)
	}
	if p := progressRun(&req, "d", "check", "Error: busy").Progress(); p.ResumedToolRepeats != 0 || p.RepeatedToolResults != 1 {
		t.Fatalf("second result belongs to the ordinary repeat signal: %+v", p)
	}
}

func TestResumedToolRepeatRejectsUnrelatedOrAmbiguousHistory(t *testing.T) {
	const args = `{"key":"a","page":1}`
	user := llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "continue"}}}
	for _, tc := range []string{"equivalent", "new task", "changed output", "status", "pending", "parallel", "mixed", "reused id", "unpaired", "background", "empty", "different tool"} {
		t.Run(tc, func(t *testing.T) {
			before, after := evidenceCall("a", "lookup", args), evidenceCall("b", "lookup", `{"page": 1, "key":"a"}`)
			x, y := evidenceResult("a", "waiting"), evidenceResult("b", "waiting")
			want := 0
			switch tc {
			case "equivalent":
				want = 1
			case "new task":
				after.Content[0].ToolCall.Arguments = `{"key":"b","page":1}`
			case "changed output":
				y = evidenceResult("b", "ready")
			case "status":
				x.Content[0].ToolResult.IsError = new(bool)
			case "pending":
				x = evidenceCall("pending", "lookup", args)
			case "parallel":
				before.Content = append(before.Content, evidenceCall("other", "lookup", args).Content...)
			case "mixed":
				x.Role = llmprotocol.RoleUser
				x.Content = append(x.Content, user.Content...)
			case "reused id":
				after, y = before, x
			case "unpaired":
				x = evidenceResult("wrong", "waiting")
			case "background":
				before.Content[0].ToolCall.Arguments = `{"run_in_background":true}`
				after.Content[0].ToolCall.Arguments = before.Content[0].ToolCall.Arguments
			case "empty":
				x, y = evidenceResult("a", ""), evidenceResult("b", "")
			case "different tool":
				after.Content[0].ToolCall.Name = "other"
			}
			req := llmprotocol.Request{Messages: []llmprotocol.Message{user, before, x, user, after, y}}
			if got := RequestToolEvidence(&req)().Progress().ResumedToolRepeats; got != want {
				t.Fatalf("got %d, want %d", got, want)
			}
		})
	}
}

func TestToolResultCompanionTextKeepsTheTurn(t *testing.T) {
	var req llmprotocol.Request
	progressRun(&req, "a", "query", "waiting")
	req.Messages = append(req.Messages, llmprotocol.Message{
		Role: llmprotocol.RoleUser, WithToolResults: true,
		Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "attached"}},
	})
	if p := progressRun(&req, "b", "query", "waiting").Progress(); p.RepeatedToolResults != 1 || p.ResumedToolRepeats != 0 {
		t.Fatalf("companion text split the tool loop: %+v", p)
	}
}
