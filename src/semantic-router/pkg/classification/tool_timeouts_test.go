package classification

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const maskedTimeout = "[tool execution: first_exit_code=124 exit_code=0 elapsed_ms=2512]"

func TestToolTimeoutIsPairedAndOnlyEscalatesTheLatestBatch(t *testing.T) {
	const cmd = "cd /work && timeout 2.5 /opt/bin/compiler input 2>&1 | tail -2"
	var req llmprotocol.Request
	e := progressRun(&req, "job", cmd, "warning\n[stderr]\n"+maskedTimeout)
	if p := e.Progress(); p.ToolTimeouts != 1 || p.RecentErrors != 1 || p.FailureReview != 0 || p.RepairFailures != 0 {
		t.Fatalf("upstream timeout masked by filter: %+v", p)
	}
	info := e.last(1)[0].Timeout
	if info == nil || info.Source != "pipeline" || *info.FirstExitCode != 124 || *info.ExitCode != 0 || *info.ElapsedMS != 2512 {
		t.Fatalf("lost pipeline status: %+v", info)
	}
	if p := progressRun(&req, "read", "ls src", "src").Progress(); p.ToolTimeouts != 0 || p.RecoveredFailures != 0 {
		t.Fatalf("stale escalation or unrelated recovery: %+v", p)
	}
	if p := progressRun(&req, "retry", cmd, "compiled").Progress(); p.ToolTimeouts != 0 || p.RecoveredFailures != 1 || p.RecentErrors != 0 {
		t.Fatalf("matching retry did not recover: %+v", p)
	}
}

func TestToolTimeoutRequiresExecutionEvidence(t *testing.T) {
	for _, tc := range []struct {
		command, result string
		want            int
	}{
		{"run job", "(no output)\n[timed out after 45000ms]\n[killed by signal: SIGTERM]", 1},
		{"timeout 2 compiler", "[exit code: 124]", 1},
		{"timeout 2 compiler | head", "warning\n" + maskedTimeout, 1},
		{"timeout 2 python -c \"\nprint('hello')\n\" 2>&1 | tail -1", maskedTimeout, 1},
		{"timeout 2 compiler | head", "[exit code: 124]", 0},
		{"timeout 2 compiler | head", "warning: near timeout", 0},
		{"timeout 2 compiler; exit 124", "[exit code: 124]", 0},
		{"timeout 2 compiler | head", maskedTimeout + "\n[exit code: 1]", 0},
		{"timeout 2 compiler | head", maskedTimeout + "\nnormal output", 0},
		{"echo timeout 2 job", maskedTimeout, 0},
		{"cat report", "[timed out after 500ms]", 0},
		{"cat report", maskedTimeout, 0},
		{"run job", "[killed by signal: SIGTERM]", 0},
		{"run job", "[exit code: 124]", 0},
		{"run job", "quoted [timed out after 10ms]", 0},
	} {
		var req llmprotocol.Request
		if p := progressRun(&req, "job", tc.command, tc.result).Progress(); p.ToolTimeouts != tc.want {
			t.Errorf("%q %q: %+v, want %d", tc.command, tc.result, p, tc.want)
		}
	}
}

func TestToolTimeoutDoesNotVerifyPartialChecksOrUnpairedResults(t *testing.T) {
	var req llmprotocol.Request
	const cmd = "timeout 2 pytest tests | tail -2"
	progressRun(&req, "fail", cmd, "1 failed in 0.2s")
	e := progressRun(&req, "partial", cmd, "1 passed in 0.2s\n"+maskedTimeout)
	if p := e.Progress(); p.ToolTimeouts != 1 || p.UnresolvedTests != 1 || p.RecoveredFailures != 0 {
		t.Fatalf("timeout cleared a test: %+v", p)
	}
	req.Messages = append(req.Messages, evidenceCall("pending", "bash", `{"command":"check"}`))
	if p := RequestToolEvidence(&req)().Progress(); p.ToolTimeouts != 0 || !p.Incomplete {
		t.Fatalf("partial batch created a timeout event: %+v", p)
	}
	other := &llmprotocol.Request{Messages: []llmprotocol.Message{
		evidenceCall("x", "bash", `{"command":"timeout 2 task","run_in_background":true}`),
		evidenceResult("x", maskedTimeout),
	}}
	if p := RequestToolEvidence(other)().Progress(); p.ToolTimeouts != 0 {
		t.Fatalf("background handle became a timeout: %+v", p)
	}
}
