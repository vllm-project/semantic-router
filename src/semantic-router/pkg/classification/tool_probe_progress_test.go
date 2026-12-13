package classification

import (
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestPreEditRepeatedOutputDoesNotMergeOperations(t *testing.T) {
	var req llmprotocol.Request
	const result = "no usable data"
	const format = "cd /work && timeout 5 /opt/bin/analyze --trial %d 2>&1 | head -3"
	for i := 1; i <= 8; i++ {
		got := progressRun(&req, fmt.Sprint(i), fmt.Sprintf(format, i), result).Progress()
		if got.PreEditRepeatedOutput != i || got.RepeatedReadResults != 0 || got.RepairFailures != 0 || got.ToolTimeouts != 0 {
			t.Fatalf("trial %d changed operation or failure facts: %+v", i, got)
		}
	}
	if p := progressRun(&req, "value", fmt.Sprintf(format, 9), "new result").Progress(); p.PreEditRepeatedOutput != 1 {
		t.Fatalf("new evidence did not reset observations: %+v", p)
	}
	recoveryEdit(&req)
	for i := 10; i < 15; i++ {
		if p := progressRun(&req, fmt.Sprint(i), fmt.Sprintf(format, i), result).Progress(); p.PreEditRepeatedOutput != 0 {
			t.Fatalf("probe counter survived an edit: %+v", p)
		}
	}
	req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "new task"}}})
	if p := progressRun(&req, "new", "runtime -e 'print(3)'", result).Progress(); p.PreEditRepeatedOutput != 1 {
		t.Fatalf("edit leaked across user boundary: %+v", p)
	}
}

func TestPreEditProgressSkipsNonProbesAndIncompleteEvidence(t *testing.T) {
	const cmd = "timeout 2 analyzer --sample 1"
	for _, other := range []string{
		"cat a", "ls", "sleep 1", "timeout 2 sleep 1", "timeout 2 tail -f log",
		"timeout 2 analyzer --sample 1 | tee a", "timeout 2 analyzer > x",
		"timeout 2 pytest suite", "timeout 2 analyzer; touch file",
		"git apply patch", "echo unchanged", "timeout 2 cat a",
	} {
		var req llmprotocol.Request
		progressRun(&req, "one", cmd, "unchanged")
		if p := progressRun(&req, "other", other, "unchanged").Progress(); p.PreEditRepeatedOutput != 0 {
			t.Errorf("unsupported probe %q: %+v", other, p)
		}
	}
	var req llmprotocol.Request
	for i, args := range []string{
		`{"command":"runtime -e 'print(1)'","workdir":"/a"}`,
		`{"command":"runtime -e 'print(2)'","workdir":"/b"}`,
		`{"command":"runtime -e 'print(3)'","workdir":"/b"}`,
		`{"command":"other -e 'print(3)'","workdir":"/b"}`,
		`{"command":"other -e 'print(4)'","workdir":"/b","run_in_background":true}`,
	} {
		id := fmt.Sprint(i)
		req.Messages = append(req.Messages, evidenceCall(id, "bash", args), evidenceResult(id, "unchanged"))
		if p := RequestToolEvidence(&req)().Progress(); p.PreEditRepeatedOutput != []int{1, 1, 2, 1, 0}[i] {
			t.Fatalf("step %d crossed execution contexts: %+v", i, p)
		}
	}
	const args = `{"command":"timeout 2 analyzer --sample 1"}`
	req.Messages = append(req.Messages, evidenceCall("x", "bash", args), evidenceCall("y", "bash", args), evidenceResult("y", "same"), evidenceResult("x", "same"))
	if p := RequestToolEvidence(&req)().Progress(); p.PreEditRepeatedOutput != 0 {
		t.Fatalf("parallel observations counted: %+v", p)
	}
	req.Messages = append(req.Messages, evidenceCall("pending", "bash", args))
	if p := progressRun(&req, "z", cmd, "same").Progress(); p.PreEditRepeatedOutput != 0 || !p.Incomplete {
		t.Fatalf("pending evidence counted: %+v", p)
	}
}
