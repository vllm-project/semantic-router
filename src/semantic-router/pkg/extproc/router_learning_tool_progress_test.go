package extproc

import (
	"strings"
	"testing"
)

func TestToolWindowProgressTracksRecoveryAndRecurrence(t *testing.T) {
	cfg := strings.Replace(toolTurnWindowConfig(2, "progress"), "repeated_tool_result", "tool_failure_recurred", 1)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "wwwppww",
		bashFailed, bashPassed, readPassed, bashFailed, editApplied, bashPassed, readPassed)
}

func TestToolWindowProgressDoesNotReleaseOnUnrelatedSuccessAfterTimeout(t *testing.T) {
	timeout := claudeCodeStep{"Lookup", map[string]any{"query": "one"}, map[string]any{"content": "[timed out after 50ms]"}}
	unknown := claudeCodeStep{"Lookup", timeout.input, map[string]any{"is_error": false, "content": "available"}}
	fixed := claudeCodeStep{"Lookup", timeout.input, map[string]any{"content": "1 passed in 0.1s"}}
	cfg := strings.Replace(toolTurnWindowConfig(2, "progress"), "repeated_tool_result", "tool_timeout", 1)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "ppw", timeout, bashPassed, fixed)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "ppw", timeout, unknown, fixed)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "pppww", timeout, bashPassed, editApplied, readPassed, readPassed)
}

func TestToolWindowProgressDistinguishesOutputFromIdentity(t *testing.T) {
	other := claudeCodeStep{"Search", map[string]any{"scope": "other"}, readPassed.result}
	noise := claudeCodeStep{"Read", readPassed.input, map[string]any{"content": "another value"}}
	partial := claudeCodeStep{"Check", map[string]any{}, map[string]any{"content": "1 passed, 1 skipped in 0.1s"}}
	checkWindowRoutes(t, toolTurnWindowRouter(t, 6, "progress"), "wppppw",
		readPassed, readPassed, other, noise, partial, editApplied)
	checkWindowRoutes(t, toolTurnWindowRouter(t, 3, "progress"), "wpw",
		readPassed, readPassed, editApplied)
	checkWindowRoutes(t, toolTurnWindowRouter(t, 3, "progress"), "wpppw",
		readPassed, readPassed, bashFailed, editApplied, bashPassed)
	checkWindowRoutes(t, toolTurnWindowRouter(t, 1, "progress"), "wppwww",
		readPassed, readPassed, readPassed, readPassed, readPassed, readPassed)
}

func TestToolWindowRevisitIsOnlyRecorded(t *testing.T) {
	r := toolTurnWindowRouter(t, 2, "progress")
	steps := []claudeCodeStep{readPassed, editApplied, readPassed, readPassed}
	var last string
	for i := range steps {
		ctx := evaluateWindowPrefix(t, r, steps[:i+1]...)
		if err := commitAgenticSessionDecision(ctx); err != nil {
			t.Fatal(err)
		}
		d := replayToolWindow(ctx)
		if d.ParentBatch != last || d.Revisited != (i == 2) || (d.Action == "open") != (i == 3) {
			t.Fatalf("step %d: %+v", i, d)
		}
		last = d.Batch
	}
}
