package classification

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestTaskObservationsRetainReproductionAcrossReadsAndShowRepair(t *testing.T) {
	var req llmprotocol.Request
	progressRun(&req, "reproduce", `python -c "print(convert('distance/time'))"`, "unexpected: distance * time")
	for i := range 40 {
		progressRun(&req, fmt.Sprint(i), fmt.Sprintf("sed -n '%d,%dp' parser.py", i+1, i+1), "source code")
	}
	req.Messages = append(req.Messages, evidenceCall("edit", "edit", `{"file_path":"parser.py","old_string":"wrong","new_string":"fixed"}`), evidenceResult("edit", "updated"))
	progressRun(&req, "unrelated", "pytest tests/other.py", "1 passed in 0.1s")
	evidence := RequestToolEvidence(&req)()
	context := evidence.taskContext(8)
	for _, want := range []string{"unexpected: distance * time", "parser.py", "tests/other.py"} {
		if !strings.Contains(context, want) {
			t.Fatalf("lost task observation %q: %s", want, context)
		}
	}
	if strings.Contains(context, "source code") || strings.Contains(context, `"outcome":"recovered"`) {
		t.Fatalf("an inspection or unrelated pass claimed task recovery: %s", context)
	}
	progressRun(&req, "verify", `python -c "print(convert('distance/time'))"`, "expected: distance / time")
	context = RequestToolEvidence(&req)().taskContext(8)
	if !strings.Contains(context, "unexpected:") || !strings.Contains(context, "expected:") {
		t.Fatalf("question cannot compare old and new behavior: %s", context)
	}
	req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "New task"}}})
	if got := RequestToolEvidence(&req)().taskContext(8); got != "" {
		t.Fatalf("task observations crossed a real new task: %s", got)
	}
}

func TestTaskObservationsBoundEarlyAndRecentEvidence(t *testing.T) {
	var req llmprotocol.Request
	for i := range 50 {
		progressRun(&req, fmt.Sprint(i), fmt.Sprintf("python check_%d.py", i), fmt.Sprintf("result %d", i))
	}
	evidence := RequestToolEvidence(&req)()
	var got []toolObservation
	if err := json.Unmarshal([]byte(evidence.taskContext(6)), &got); err != nil {
		t.Fatal(err)
	}
	if len(got) != 6 || got[0].Result != "result 0" || got[1].Result != "result 1" || got[2].Result != "result 46" || got[5].Result != "result 49" {
		t.Fatalf("wrong evidence window: %+v", got)
	}
	if !evidence.has(config.SystemOneInput{TaskToolCalls: 6}) || evidence.has(config.SystemOneInput{}) {
		t.Fatal("task evidence input is not opt-in")
	}
}

func TestToolArgumentRepairRequiresAnUnexecutedSpecifiedOperation(t *testing.T) {
	for _, tc := range []struct {
		args, result string
		want         int
	}{
		{`{"command":"python check.py"}`, `Error: invalid arguments: missing required property "description"`, 1},
		{`{"command":"python check.py","description":"check"}`, `Error: invalid arguments: missing required property "description"`, 0},
		{`{}`, `Error: invalid arguments: missing required property "command"`, 0},
		{`{"command":"python check.py"}`, "Traceback (most recent call last):\nAssertionError", 0},
	} {
		req := llmprotocol.Request{Messages: []llmprotocol.Message{evidenceCall("call", "bash", tc.args), evidenceResult("call", tc.result)}}
		got := RequestToolEvidence(&req)().Progress()
		if got.CompletedToolCalls != 1 || got.ToolArgumentRepair != tc.want {
			t.Fatalf("%s / %s: %+v", tc.args, tc.result, got)
		}
		progressRun(&req, "retry", "python check.py", "passed")
		if got := RequestToolEvidence(&req)().Progress(); got.ToolArgumentRepair != 0 {
			t.Fatalf("correction stuck after next observation: %+v", got)
		}
	}
}

func TestTaskEvidenceIsRenderedAsAnExplicitQuestionInput(t *testing.T) {
	var req llmprotocol.Request
	progressRun(&req, "repro", "python reproduce.py", "observed wrong behavior")
	reading := systemOneReading{toolEvidence: RequestToolEvidence(&req)}
	rule := config.SystemOneRule{Input: config.SystemOneInput{RecentToolCalls: 2, TaskToolCalls: 6, ActiveToolFailures: true}}
	state := reading.state(rule)
	if !strings.Contains(state.Parts["task_tool_calls"], "observed wrong behavior") || !strings.Contains(state.Parts["recent_tool_calls"], "reproduce.py") {
		t.Fatalf("question lost paired task context: %+v", state)
	}
	rule.Input.TaskToolCalls = 0
	if _, included := reading.state(rule).Parts["task_tool_calls"]; included {
		t.Fatal("ordinary questions acquired task history implicitly")
	}
}

func TestToolArgumentRepairCountsOnlySequentialIdenticalFailures(t *testing.T) {
	var req llmprotocol.Request
	for i := 1; i <= 5; i++ {
		id := fmt.Sprint(i)
		req.Messages = append(req.Messages,
			evidenceCall(id, "bash", `{"command":"python check.py"}`),
			evidenceResult(id, `Error: invalid arguments: missing required property "description"`),
		)
		if got := RequestToolEvidence(&req)().Progress().ToolArgumentRepair; got != i {
			t.Fatalf("repeated metadata failure %d: got %d", i, got)
		}
	}
	progressRun(&req, "fixed", "python check.py", "passed")
	if got := RequestToolEvidence(&req)().Progress().ToolArgumentRepair; got != 0 {
		t.Fatalf("successful retry retained metadata failure: %d", got)
	}
	req.Messages = append(req.Messages,
		evidenceCall("a", "bash", `{"command":"python check.py"}`),
		evidenceCall("b", "bash", `{"command":"python check.py"}`),
		evidenceResult("a", `Error: invalid arguments: missing required property "description"`),
		evidenceResult("b", `Error: invalid arguments: missing required property "description"`),
	)
	if got := RequestToolEvidence(&req)().Progress().ToolArgumentRepair; got != 0 {
		t.Fatalf("parallel calls formed a sequential retry streak: %d", got)
	}
}
