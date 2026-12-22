package classification

import (
	"encoding/json"
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func progressRun(req *llmprotocol.Request, id, command, output string) *ToolEvidence {
	args, _ := json.Marshal(map[string]string{"command": command, "description": "check"})
	req.Messages = append(req.Messages, evidenceCall(id, "bash", string(args)), evidenceResult(id, output))
	return RequestToolEvidence(req)()
}

func TestToolFailureCandidateRequiresExplicitBlock(t *testing.T) {
	const blocked = `{"error":{"status":"PERMISSION_DENIED","code":403}}`
	for _, tc := range []struct {
		output   string
		excluded int
	}{
		{blocked, 1},
		{`{"error":{"status_code":401}}`, 1},
		{`{"error":{"status":"RESOURCE_EXHAUSTED"}}`, 1},
		{`{"error":{"status":"UNAVAILABLE","status_code":503}}`, 1},
		{`{"error":{"status":"INVALID_ARGUMENT","status_code":403}}`, 0},
		{`{"error":{"status":"UNAVAILABLE","code":400}}`, 0},
		{`{"error":{"code":403}}`, 0},
		{`{"error":{"status_code":404}}`, 0},
		{`{"error":{"status_code":403}`, 0},
		{"access denied 403", 0},
		{"log: " + blocked, 0},
	} {
		var req llmprotocol.Request
		p := progressRun(&req, "x", "any", "Error: "+tc.output).Progress()
		if p.NewFailures != 1 || p.BlockedFailures != tc.excluded || !p.HasOpenFailures || p.RecoveredFailures != 0 {
			t.Fatalf("output %q: %+v", tc.output, p)
		}
	}
	var req llmprotocol.Request
	if p := progressRun(&req, "a", "first", blocked).Progress(); p.NewFailures != 0 || p.BlockedFailures != 0 {
		t.Fatalf("ordinary JSON is not a failed result: %+v", p)
	}
	progressRun(&req, "b", "check", "1 failed in 0.1s")
	if p := progressRun(&req, "c", "check", "Error: "+blocked).Progress(); p.NewTestFailures != 1 || p.BlockedFailures != 0 {
		t.Fatalf("masked an unresolved test: %+v", p)
	}
}

func TestToolFailureCandidateCountsMixedBatchByCallID(t *testing.T) {
	pair := evidenceResult("b", `{"error":{"status_code":503}}`)
	failed := true
	pair.Content[0].ToolResult.IsError = &failed
	message := evidenceCall("a", "lookup", `{}`)
	message.Content = append(message.Content, evidenceCall("b", "other", `{}`).Content...)
	req := llmprotocol.Request{Messages: []llmprotocol.Message{message, pair, evidenceResult("a", "Error: invalid argument")}}
	p := RequestToolEvidence(&req)().Progress()
	if p.NewFailures != 2 || p.BlockedFailures != 1 || p.Incomplete {
		t.Fatalf("mixed batch: %+v", p)
	}
}

func TestRetryEvidenceCannotCrossRecoveryOrParallelSiblings(t *testing.T) {
	const fail = "1 failed in 0.1s"
	var req llmprotocol.Request
	origin := progressRun(&req, "a", "check", fail).Progress().BatchKey
	progressRun(&req, "b", "check", "1 passed in 0.1s")
	if progressRun(&req, "c", "check", fail).RetryPending(origin) {
		t.Fatal("a regression must start a new chain")
	}
	req.Messages = nil
	progressRun(&req, "d", "check", fail)
	progressRun(&req, "e", "other", fail)
	req.Messages[1], req.Messages[2] = req.Messages[2], req.Messages[1]
	origin = RequestToolEvidence(&req)().Progress().BatchKey
	if progressRun(&req, "f", "inspect", "info").RetryPending(origin) {
		t.Fatal("parallel siblings cannot authorize a reserve")
	}
}

func TestToolProgressIsLazyAndDisablesHeldDecisionShortcut(t *testing.T) {
	read := false
	facts := RequestFacts{ToolEvidence: func() *ToolEvidence {
		read = true
		return &ToolEvidence{progress: ToolProgress{RepeatedToolResults: 9}}
	}}
	c := &Classifier{Config: &config.RouterConfig{}}
	c.Config.ConversationRules = []config.ConversationRule{{Name: "repeat", Feature: config.ConversationFeature{Type: "count", Source: config.ConversationSource{Type: "repeated_tool_result"}}}}
	c.withToolProgress(ConversationFacts{}, facts, map[string]bool{})
	if read {
		t.Fatal("unused progress rule scanned history")
	}
	got := c.withToolProgress(ConversationFacts{}, facts, map[string]bool{"conversation:repeat": true})
	if !read || got.RepeatedToolResults != 9 {
		t.Fatalf("progress missing: %+v", got)
	}
	c.Config.Decisions = []config.Decision{{Name: "rescue", Rules: config.RuleCombination{Operator: "AND", Conditions: []config.RuleNode{{Type: "conversation", Name: "repeat"}}}}}
	if !c.ReadsToolResults() {
		t.Fatal("tool progress allowed a stale held decision")
	}
}

func TestToolProgressPairsFullOperationsAndResults(t *testing.T) {
	const query = `{"page":1,"query":"书"}`
	var req llmprotocol.Request
	run := func(id, args, result string) ToolProgress {
		req.Messages = append(req.Messages, evidenceCall(id, "lookup", args), evidenceResult(id, result))
		return RequestToolEvidence(&req)().Progress()
	}
	for i, tc := range []struct {
		args, result string
		repeats      int
	}{
		{query, "等待", 0},
		{`{"query": "书", "page": 1}`, "等待", 1},
		{query, "完成", 0},
		{`{"page":2,"query":"书"}`, "完成", 0},
		{query, "完成", 0},
		{query, "", 0},
		{query, "", 0},
	} {
		got := run(fmt.Sprint(i), tc.args, tc.result)
		if got.RepeatedToolResults != tc.repeats || got.NewFailures != 0 || got.RepairFailures != 0 {
			t.Fatalf("case %d: %+v", i, got)
		}
	}
	req.Messages = append(req.Messages, evidenceCall("pending", "lookup", query))
	if got := run("other", query, "完成"); !got.Incomplete || got.RepeatedToolResults != 0 {
		t.Fatalf("pending: %+v", got)
	}
}

func TestToolProgressDoesNotGuessFromCommands(t *testing.T) {
	for _, cmd := range []string{"x > y", "echo x > y", "sed -i s/a/b/ y", "python /tmp/run.py", "run --test", "edit file"} {
		var req llmprotocol.Request
		progressRun(&req, "before", cmd, "ok")
		for i := 0; i < 6; i++ {
			p := progressRun(&req, fmt.Sprint(i), fmt.Sprintf("check %d", i), "1 passed in 0.1s").Progress()
			if p.RepeatedToolResults != 0 || p.RepairFailures != 0 || p.FailureReview != 0 {
				t.Fatalf("%q: %+v", cmd, p)
			}
		}
	}
}

func TestToolProgressDescriptionIsNotProof(t *testing.T) {
	for _, args := range []string{`{"command":"check"}`, `{"command":"check","description":"retry"}`, `{"command":"check","label":"retry"}`} {
		req := &llmprotocol.Request{Messages: []llmprotocol.Message{
			evidenceCall("1", "bash", args), evidenceResult("1", "Error: unavailable"),
			evidenceCall("2", "bash", args), evidenceResult("2", "pending"),
		}}
		p := RequestToolEvidence(req)().Progress()
		if p.RecoveredFailures != 0 || p.RecentErrors != 1 {
			t.Fatalf("%s: %+v", args, p)
		}
	}
}

func TestRequestRepeatsOnlyWhenUsed(t *testing.T) {
	c := &Classifier{Config: &config.RouterConfig{}}
	c.Config.ConversationRules = []config.ConversationRule{{Name: "resend", Feature: config.ConversationFeature{Type: "exists", Source: config.ConversationSource{Type: "identical_request_repeat"}}}}
	if c.ReadsRequestRepeats() {
		t.Fatal("unused signal requested a full request hash")
	}
	c.Config.Decisions = []config.Decision{{Name: "detect", Rules: config.RuleNode{Type: "conversation", Name: "resend"}}}
	if !c.ReadsRequestRepeats() {
		t.Fatal("missing resend detection")
	}
}

func TestToolProgressDoesNotTrustPartialResults(t *testing.T) {
	var req llmprotocol.Request
	progressRun(&req, "a", "check", "1 failed in 0.1s")
	progressRun(&req, "b", "check", "1 passed in 0.1s")
	result := req.Messages[3].Content[0].ToolResult
	result.Content = append(result.Content, llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: "private"})
	p := RequestToolEvidence(&req)().Progress()
	if !p.Incomplete || !p.HasOpenFailures || p.RecoveredFailures != 0 || p.UnresolvedTests != 1 {
		t.Fatalf("partial: %+v", p)
	}
}
