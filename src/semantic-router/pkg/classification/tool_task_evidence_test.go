package classification

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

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
