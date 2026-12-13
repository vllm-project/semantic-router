package classification

import (
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestNamedChecksRecoverOnlyTheVerifiedTests(t *testing.T) {
	const script = "cd /work && timeout 600 /env/bin/python -W ignore - <<'PY'\nimport project.tests.test_math as t\nfor name in names:\n    getattr(t, name)()\nPY"
	var req llmprotocol.Request
	got := progressRun(&req, "fail", script, "FAIL test_a AssertionError wrong value\nFAIL test_b TypeError bad input\nFAIL test_expected XFail test_expected\n")
	if got.Progress().UnresolvedTests != 2 {
		t.Fatalf("expected failure counted as product defect: %+v", got.Progress())
	}
	got = progressRun(&req, "partial", script, "PASS test_a\nPASS test_other\nFAIL test_b XFail test_b\n")
	if got.Progress().UnresolvedTests != 1 || !strings.HasSuffix(got.active[0].Target, "::test_b") {
		t.Fatalf("partial pass cleared unrelated failure: %+v", got.active)
	}
	got = progressRun(&req, "environment", strings.Replace(script, "/env/bin/python", "/other/bin/python", 1), "PASS test_b")
	if got.Progress().UnresolvedTests != 1 {
		t.Fatal("different interpreter cleared failure")
	}
	got = progressRun(&req, "timeout", script, "PASS test_b\n[timed out after 60000ms]")
	if got.Progress().UnresolvedTests != 1 {
		t.Fatal("incomplete invocation cleared failure")
	}
	got = progressRun(&req, "pass", strings.Replace(script, "600", "900", 1), "PASS test_b")
	if got.Progress().UnresolvedTests != 0 || got.last(1)[0].Outcome != "checks_passed" {
		t.Fatalf("matching check did not recover: %+v", got)
	}
}

func TestNamedChecksDoNotReadPrintedLogsAsVerification(t *testing.T) {
	for _, command := range []string{"cat test.log", "python -c 'print(\"PASS test_a\")'", "pytest tests/a.py"} {
		if got := namedChecks(command, "PASS test_a\nFAIL test_b XFail test_b"); len(got) != 0 {
			t.Fatalf("%q: %+v", command, got)
		}
	}
	const command = "python - <<'PY'\nimport project.tests.test_math as t\nfor name, f in vars(t).items():\n    f()\nPY"
	got := namedChecks(command, "FAIL test_a AssertionError wrong\nPASS test_a\nFAIL test_b XFail test_b")
	if len(got) != 2 || got[0].Outcome != "failed" || got[1].Outcome != "expected_failure" {
		t.Fatalf("conflicting or expected results: %+v", got)
	}
}

func TestNamedCheckDisplayLimitDoesNotLoseFailuresOrRecovery(t *testing.T) {
	const command = "python - <<'PY'\nimport project.tests.test_math as t\nfor name in names:\n    getattr(t, name)()\nPY"
	var output strings.Builder
	for i := range 30 {
		fmt.Fprintf(&output, "PASS test_%02d\n", i)
	}
	output.WriteString("FAIL test_z AssertionError wrong\nFAIL test_expected XFail expected\n")
	var req llmprotocol.Request
	evidence := progressRun(&req, "checks", command, output.String())
	view := evidence.last(1)[0]
	if len(view.Checks) != 16 || view.OmittedChecks != 16 || !view.incomplete {
		t.Fatalf("unbounded or unmarked check view: %+v", view)
	}
	if view.Checks[0].Outcome != "failed" || view.Checks[1].Outcome != "expected_failure" || view.CheckCounts["passed"] != 30 {
		t.Fatalf("important check evidence lost: %+v", view)
	}
	if evidence.Progress().UnresolvedTests != 1 {
		t.Fatal("display limit changed failure accounting")
	}
	evidence = progressRun(&req, "retry", command, "PASS test_z")
	if evidence.Progress().UnresolvedTests != 0 {
		t.Fatal("display limit prevented scoped recovery")
	}
}
