package classification

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolFailureProbeLifetime(t *testing.T) {
	const warning = "validation mismatch: expected 20, got 23"
	const other = "comparison failed for another sample"
	first := config.SystemOneInput{ToolFailureProbe: config.ToolFailureProbeInitial}
	retry := config.SystemOneInput{ToolFailureProbe: config.ToolFailureProbeRetry}
	pair := config.SystemOneInput{ToolFailureProbe: config.ToolFailureProbeFollowUp}
	for _, tc := range []struct {
		name, op, result string
		wantPair         bool
	}{
		{"different output", "check", other, true},
		{"independent observation", "compare", other, true},
		{"retry failed explicitly", "check", "failed\n[exit code: 2]", true},
		{"unrelated failure", "other", "failed\n[exit code: 2]", false},
		{"same operation passed", "check", "3 passed in 0.1s", false},
		{"new timeout", "retry", "[timed out after 2000ms]", false},
		{"ordinary observation", "inspect", "23", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var req llmprotocol.Request
			e := progressRun(&req, "a", "check", warning)
			initial := renderToolObservations(e.reviewInput(first))
			if !e.has(first) || e.has(pair) || e.has(retry) || e.Progress().FailureReview != 0 || !strings.Contains(initial, warning) {
				t.Fatalf("unexpected initial projection: %s", initial)
			}
			e = progressRun(&req, "b", tc.op, tc.result)
			if (e.has(pair) || e.has(retry)) != tc.wantPair || e.has(first) != tc.wantPair || (e.has(pair) && e.has(retry)) {
				t.Fatalf("unexpected corroboration: %+v", e.probe)
			}
			if !tc.wantPair {
				return
			}
			if renderToolObservations(e.reviewInput(first)) != initial {
				t.Fatalf("initial result changed across prefixes: %+v", e.probe)
			}
			follow := e.reviewInput(pair)
			if tc.op == "check" {
				follow = e.reviewInput(retry)
				if len(follow) != 1 || follow[0].Result != tc.result {
					t.Fatalf("a retry should need only the latest result: %+v", follow)
				}
			} else if len(follow) != 2 || follow[0].Result != warning || follow[1].Result != other {
				t.Fatalf("cross-operation confirmation needs both results: %+v", follow)
			}
		})
	}
}

func TestToolFailureProbeRejectsStaleOrIncompletePairs(t *testing.T) {
	const suspect = "reported mismatch"
	for _, mode := range []string{"parallel", "pending", "ordinary", "instruction", "duplicate"} {
		var req llmprotocol.Request
		progressRun(&req, "a", "inspect", suspect)
		switch mode {
		case "parallel":
			req.Messages = []llmprotocol.Message{evidenceCall("a", "verify", "{}"), evidenceCall("b", "verify", "{}"), evidenceResult("b", suspect), evidenceResult("a", suspect)}
		case "pending":
			req.Messages = append(req.Messages, evidenceCall("b", "inspect", "{}"))
		case "ordinary":
			progressRun(&req, "b", "other", "a number")
			progressRun(&req, "c", "inspect", suspect)
		case "instruction":
			req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "new task"}}})
			progressRun(&req, "c", "inspect", suspect)
		case "duplicate":
			progressRun(&req, "a", "inspect", suspect)
		}
		e := RequestToolEvidence(&req)()
		if len(e.probe) > 1 || (mode != "instruction" && mode != "ordinary" && len(e.probe) > 0) {
			t.Fatalf("%s accepted stale or incomplete evidence: %+v", mode, e.probe)
		}
	}
}
