package classification

import (
	"context"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

func TestRepairEventsDoNotTurnAnOpenFailureIntoPermanentEscalation(t *testing.T) {
	var req llmprotocol.Request
	first := progressRun(&req, "baseline", "pytest tests/a.py", "1 failed in 0.1s").Progress()
	if first.RepairFailures != 0 || first.UnresolvedTests != 1 {
		t.Fatalf("baseline: %+v", first)
	}
	other := progressRun(&req, "unrelated", "pytest tests/b.py", "1 passed in 0.1s").Progress()
	if other.RecoveredFailures != 0 || other.UnresolvedTests != 1 {
		t.Fatalf("unrelated pass: %+v", other)
	}
	retry := progressRun(&req, "retry", "pytest tests/a.py", "1 failed in 0.1s").Progress()
	if retry.RepairFailures != 1 {
		t.Fatalf("same check failed again: %+v", retry)
	}
	read := progressRun(&req, "read", "cat module.py", "implementation").Progress()
	if read.RepairFailures != 0 || read.UnresolvedTests != 1 || read.FailureReview != 0 {
		t.Fatalf("old failure became a new event: %+v", read)
	}
	passed := progressRun(&req, "pass", "pytest tests/a.py", "1 passed in 0.1s").Progress()
	if passed.RecoveredFailures != 1 || passed.UnresolvedTests != 0 || passed.RepairFailures != 0 {
		t.Fatalf("matching recovery: %+v", passed)
	}
	again := progressRun(&req, "new", "pytest tests/a.py", "1 failed in 0.1s").Progress()
	if again.RepairFailures != 0 {
		t.Fatalf("recovered retry count leaked: %+v", again)
	}
}

func TestParallelAndPendingCallsCannotCreateRepairRetries(t *testing.T) {
	const args = `{"command":"pytest tests/a.py"}`
	for _, pending := range []bool{false, true} {
		var req llmprotocol.Request
		req.Messages = []llmprotocol.Message{evidenceCall("a", "bash", args), evidenceCall("b", "bash", args), evidenceResult("b", "1 failed in 0.1s"), evidenceResult("a", "1 failed in 0.1s")}
		if pending {
			req.Messages = append(req.Messages, evidenceCall("pending", "bash", args))
		}
		e := RequestToolEvidence(&req)()
		if e.Progress().RepairFailures != 0 || len(e.review) != 0 {
			t.Fatalf("parallel retry or pending call: %+v", e.Progress())
		}
	}
}

func TestRecoveryEventsResetAtANewTask(t *testing.T) {
	var req llmprotocol.Request
	progressRun(&req, "old", "pytest tests/a.py", "1 failed in 0.1s")
	req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "A different task"}}})
	e := progressRun(&req, "new", "pytest tests/a.py", "1 failed in 0.1s")
	if e.Progress().RepairFailures != 0 || e.Progress().UnresolvedTests != 1 || e.Progress().CompletedToolCalls != 1 {
		t.Fatalf("failure counter crossed task boundary: %+v", e.Progress())
	}

	var other llmprotocol.Request
	progressRun(&other, "old-failure", "pytest tests/a.py", "1 failed in 0.1s")
	other.Messages = append(other.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "A different task"}}})
	if got := progressRun(&other, "pass", "pytest tests/a.py", "1 passed in 0.1s").Progress(); got.RecoveredFailures != 0 {
		t.Fatalf("recovery event crossed task boundary: %+v", got)
	}
}

func TestLocalReviewSkipsInferenceAndDoesNotReuseAnEarlierVerdict(t *testing.T) {
	no := false
	rule := config.SystemOneRule{Name: "local", Deployment: "kai", Question: config.SystemOneQuestion{Type: "noul", Instructions: "Does this result report an actual failure?"}, Input: config.SystemOneInput{Request: &no, ToolFailureReview: true}}
	d := newFakeDecider(map[string]modelservice.Answer{"systemone:local": {Type: "noul", Noul: .9}})
	c := newSystemOneTestClassifier(d, rule)
	var req llmprotocol.Request
	var mu sync.Mutex
	ask := func() *SignalResults {
		results := newSignalResults()
		c.askSystemOneRules(context.Background(), results, &mu, []askedRule{systemOneAsked(rule)}, systemOneReading{request: "Large unrelated task", toolEvidence: RequestToolEvidence(&req)})
		return results
	}
	ask()
	progressRun(&req, "metadata", "python check.py", `Error: invalid arguments: missing required property "description"`)
	ask()
	if len(d.asked) != 0 {
		t.Fatal("initial or known metadata branch invoked the model")
	}
	progressRun(&req, "first", "python verify.py", "suite result: failed to match expected output")
	progressRun(&req, "ambiguous", "python verify.py", "suite result: failed to match expected output")
	ask()
	if len(d.asked) != 1 || len(d.asked[0].Questions) != 1 || len(d.asked[0].Parts) != 1 || d.asked[0].Parts["tool_failure_review"] == "" {
		t.Fatalf("local-only model request: %+v", d.asked)
	}
	progressRun(&req, "read", "cat module.py", "implementation")
	results := ask()
	if len(d.asked) != 1 || len(results.MatchedSystemOneRules) != 0 || len(results.SignalErrors) != 0 {
		t.Fatalf("earlier verdict leaked into ordinary read: %+v", results)
	}
}
