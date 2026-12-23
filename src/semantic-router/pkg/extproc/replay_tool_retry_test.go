package extproc

import "testing"

func TestReplayToolFailureCandidatePreservesIndependentFailures(t *testing.T) {
	const blocked = `Error: {"error":{"status":"UNAUTHENTICATED"}}`
	if d := patternReplay(t, "tool_failure_event", 0)("first", blocked); d.Action != "open" {
		t.Fatalf("existing event changed: %+v", d)
	}
	step := patternReplay(t, "tool_failure_candidate", 0)
	if d := step("first", blocked); d.Action != "evaluate" {
		t.Fatalf("blocked result opened a window: %+v", d)
	}
	if d := step("second", `Error: {"error":{"status":"INVALID_ARGUMENT"}}`); d.Action != "open" {
		t.Fatalf("argument error did not open a window: %+v", d)
	}
}

func TestReplayTimeoutNeedsAnObservedFailure(t *testing.T) {
	step := patternReplay(t, "tool_timeout", 0)
	if d := step("read", `{"timed_out":true}`); d.Action != "evaluate" {
		t.Fatalf("ordinary data triggered a timeout: %+v", d)
	}
	if d := step("next", `{"ok":false,"timed_out":true}`); d.Action != "open" {
		t.Fatalf("paired timeout did not open a window: %+v", d)
	}
}

func TestReplayToolRetryBoundAndRelease(t *testing.T) {
	const fail = "1 failed in 0.2s"
	for _, tc := range []struct {
		name, opening, next, retry string
		reserve                    int
		extend                     bool
	}{
		{"disabled", fail, "read", "data", 0, false},
		{"single error", "Error: missing", "read", "data", 2, false},
		{"timeout", "[timed out after 5000ms]", "check", "[timed out after 5000ms]", 2, false},
		{"structured deadline", `{"ok":false,"error":{"status":"DEADLINE_EXCEEDED"}}`, "check", "done", 2, false},
		{"retry timed out", fail, "check", "[timed out after 5000ms]", 2, false},
		{"unrelated failure", fail, "other", "Error: unavailable", 2, false},
		{"fresh retry", "Error: missing", "check", "Error: still missing", 2, false},
		{"test", fail, "read", "data", 2, true},
		{"recovered", fail, "check", "1 passed in 0.1s", 2, false},
		{"unrelated pass", fail, "other", "1 passed in 0.1s", 2, true},
		{"partial pass", fail, "check", "1 skipped, 1 passed in 0.1s", 2, true},
		{"silent", fail, "other", " ", 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step := patternReplay(t, "tool_failure_event", tc.reserve)
			if d := step("check", tc.opening); d.Action != "open" || d.Limit != 1 {
				t.Fatalf("opening: %+v", d)
			}
			if d := step("inspect", "info"); d.Action != "hold" || d.Step != 1 || d.Limit != 1 {
				t.Fatalf("base: %+v", d)
			}
			d := step(tc.next, tc.retry)
			if d.RetryPending != tc.extend || (d.Action == "hold") != tc.extend {
				t.Fatalf("reserve: %+v", d)
			}
			if !tc.extend {
				return
			}
			if d.Step != 2 || d.Limit != 3 {
				t.Fatalf("incorrect reserve: %+v", d)
			}
			if d = step("check", "1 passed in 0.1s"); d.Action != "evaluate" || d.Exit != "retry_end" {
				t.Fatalf("did not release: %+v", d)
			}
		})
	}
}

func TestReplayToolRetryCannotRenewOrBorrow(t *testing.T) {
	step := patternReplay(t, "tool_failure_event", 1)
	step("check", "1 failed in 0.2s")
	step("read", "info")
	if d := step("inspect", "data"); d.Action != "hold" || d.Limit != 2 {
		t.Fatalf("missing reserve: %+v", d)
	}
	if d := step("inspect", "more"); d.Action != "evaluate" || d.Exit != "limit" {
		t.Fatalf("renewed reserve: %+v", d)
	}
	step("fetch", "Error: missing")
	step("read", "info")
	if d := step("other", "result"); d.Action != "evaluate" || d.RetryPending {
		t.Fatalf("borrowed a stale failure: %+v", d)
	}
}

func TestReplayToolRetryRequiresConfirmationWithinWindow(t *testing.T) {
	step := patternReplay(t, "tool_repair_failure", 2)
	step("fetch", "Error: missing")
	if d := step("fetch", "Error: missing"); d.Action != "open" {
		t.Fatalf("missing retry window: %+v", d)
	}
	step("read", "new evidence")
	if d := step("inspect", "other evidence"); d.Action != "evaluate" || d.RetryPending {
		t.Fatalf("counted a pre-window failure twice: %+v", d)
	}
}

func TestReplayToolRetryReservesConfirmedErrorsOnly(t *testing.T) {
	for _, tc := range []struct{ operation, result string }{
		{"check", "Error: missing"},
		{"inspect", "details"},
	} {
		step := patternReplay(t, "tool_failure_event", 2)
		step("check", "Error: missing")
		step("check", "Error: missing")
		if d := step(tc.operation, tc.result); d.Action != "hold" || !d.RetryPending || d.Limit != 3 {
			t.Fatalf("missing confirmed retry reserve: %+v", d)
		}
	}
}
