package classification

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func progressRun(req *llmprotocol.Request, id, command, output string) *ToolEvidence {
	args, _ := json.Marshal(map[string]string{"command": command, "description": "check"})
	req.Messages = append(req.Messages, evidenceCall(id, "bash", string(args)), evidenceResult(id, output))
	return RequestToolEvidence(req)()
}

func TestToolProgressIsLazyAndDisablesHeldDecisionShortcut(t *testing.T) {
	read := false
	facts := RequestFacts{ToolEvidence: func() *ToolEvidence {
		read = true
		return &ToolEvidence{progress: ToolProgress{RepeatedReadResults: 9}}
	}}
	c := &Classifier{Config: &config.RouterConfig{}}
	c.Config.ConversationRules = []config.ConversationRule{{Name: "repeat", Feature: config.ConversationFeature{Type: "count", Source: config.ConversationSource{Type: "repeated_tool_read"}}}}
	c.withToolProgress(ConversationFacts{}, facts, map[string]bool{})
	if read {
		t.Fatal("unused progress rule scanned history")
	}
	got := c.withToolProgress(ConversationFacts{}, facts, map[string]bool{"conversation:repeat": true})
	if !read || got.RepeatedReadResults != 9 {
		t.Fatalf("progress missing: %+v", got)
	}
	c.Config.Decisions = []config.Decision{{Name: "rescue", Rules: config.RuleCombination{Operator: "AND", Conditions: []config.RuleNode{{Type: "conversation", Name: "repeat"}}}}}
	if !c.ReadsToolResults() {
		t.Fatal("tool progress allowed a stale held decision")
	}
}

func TestToolProgressRepeatedReadPersistsUntilNewEvidence(t *testing.T) {
	var req llmprotocol.Request
	const command = "cd /work && sed -n '42,42p' parser.py"
	for i := 1; i <= 12; i++ {
		got := progressRun(&req, string(rune('a'+i)), command, "def parse():\n").Progress()
		if got.RepeatedReadResults != i {
			t.Fatalf("repeat %d: %+v", i, got)
		}
	}
	if got := progressRun(&req, "changed", command, "def parse_v2():\n").Progress(); got.RepeatedReadResults != 1 {
		t.Fatalf("new evidence did not reset repeat streak: %+v", got)
	}
	req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "new instruction"}}})
	if got := progressRun(&req, "new", command, "def parse_v2():\n").Progress(); got.RepeatedReadResults != 1 {
		t.Fatalf("streak crossed user turn: %+v", got)
	}
}

func TestToolProgressDoesNotTreatEditsPollingAndParallelResultsAsStalls(t *testing.T) {
	for _, command := range []string{"echo done > module.py", "python edit.py", "tail -f output.log", "sleep 1; cat output.log", "sed -n '1p' a.py; touch b", "pytest test_a.py"} {
		var req llmprotocol.Request
		for i := 1; i <= 12; i++ {
			progressRun(&req, string(rune('a'+i)), command, "same")
		}
		if got := RequestToolEvidence(&req)().Progress(); got.RepeatedReadResults != 0 {
			t.Fatalf("%s: %+v", command, got)
		}
	}
	const args = `{"path":"module.py"}`
	req := &llmprotocol.Request{Messages: []llmprotocol.Message{evidenceCall("a", "read", args), evidenceCall("b", "read", args), evidenceResult("b", "same"), evidenceResult("a", "same")}}
	if got := RequestToolEvidence(req)().Progress(); got.RepeatedReadResults != 0 {
		t.Fatalf("parallel results counted as retries: %+v", got)
	}
	req.Messages = append(req.Messages, evidenceCall("pending", "read", args))
	if got := RequestToolEvidence(req)().Progress(); got.RepeatedReadResults != 0 || !got.Incomplete {
		t.Fatalf("pending call: %+v", got)
	}
	for i := range 12 {
		progressRun(req, string(rune('k'+i)), "cat module.py", "same")
	}
	if got := RequestToolEvidence(req)().Progress(); got.RepeatedReadResults != 0 || !got.Incomplete {
		t.Fatalf("reads ignored an older unfinished call: %+v", got)
	}
}

func TestToolProgressTestsRecoverByScope(t *testing.T) {
	var req llmprotocol.Request
	progressRun(&req, "a", "pytest tests/a.py", "1 failed in 0.1s")
	progressRun(&req, "b", "pytest tests/b.py", "1 failed in 0.1s")
	if got := progressRun(&req, "other", "pytest tests/c.py", "1 passed in 0.1s").Progress(); got.UnresolvedTests != 2 {
		t.Fatalf("unrelated pass: %+v", got)
	}
	if got := progressRun(&req, "retry", "pytest -q tests/a.py", "1 passed in 0.1s").Progress(); got.UnresolvedTests != 1 {
		t.Fatalf("scoped recovery: %+v", got)
	}
}
