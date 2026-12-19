package extproc

import (
	"strings"
	"testing"
)

func TestToolWindowRecoveryFollowsFailedOperations(t *testing.T) {
	pwd := claudeCodeStep{"Bash", map[string]any{"command": "pwd"}, bashPassed.result}
	ls := claudeCodeStep{"Bash", map[string]any{"command": "ls"}, bashPassed.result}
	for _, mode := range []string{"failure_clear", "repair"} {
		t.Run(mode, func(t *testing.T) {
			cfg := strings.Replace(toolTurnWindowFailureConfig(6), "failure_clear", mode, 1)
			checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "ppppww",
				bashFailed, pwd, ls, readPassed, bashPassed, readPassed)
			// The recovery of one of two different failed commands leaves
			// the other one open even after both leave the recent view.
			second := claudeCodeStep{"Bash", ls.input, bashFailed.result}
			checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "pppppw",
				bashFailed, second, pwd, pwd, bashPassed, ls)
		})
	}
}

func TestToolWindowTimeoutCannotReplaceFailedOperation(t *testing.T) {
	timeout := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"content": "[timed out after 50ms]"}}
	other := claudeCodeStep{"Bash", map[string]any{"command": "other"}, bashPassed.result}
	silent := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"is_error": false, "content": ""}}
	checkWindowRoutes(t, toolTurnWindowFailureRouter(t, 6), "pppppw",
		bashFailed, timeout, other, other, silent, bashPassed)
}

func TestToolWindowVerifiesTheOriginalCheck(t *testing.T) {
	failed := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"is_error": true, "content": "1 failed in 0.1s"}}
	partial := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"is_error": false, "content": "1 passed, 1 skipped in 0.1s"}}
	passed := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"is_error": false, "content": "2 passed in 0.1s"}}
	other := claudeCodeStep{"Bash", map[string]any{"command": "other"}, passed.result}
	checkWindowRoutes(t, toolTurnWindowFailureRouter(t, 6), "pppppw",
		failed, editApplied, other, bashPassed, partial, passed)
}

func TestToolWindowStallNeedsChangedFeedback(t *testing.T) {
	waiting := claudeCodeStep{"Read", readPassed.input, map[string]any{"content": ""}}
	changed := claudeCodeStep{"Read", readPassed.input, map[string]any{"content": "different"}}
	checkWindowRoutes(t, toolTurnWindowRouter(t, 6, "failure_clear"), "wppppww",
		readPassed, readPassed, readPassed, waiting, bashBackground, changed, readPassed)
	checkWindowRoutes(t, toolTurnWindowRouter(t, 2, "repair"), "wpppw",
		readPassed, readPassed, changed, bashPassed, readPassed)
}

func TestToolWindowTimeoutCanChangeStrategy(t *testing.T) {
	timeout := claudeCodeStep{"Bash", map[string]any{"command": "query"}, map[string]any{"content": "[timed out after 50ms]"}}
	cfg := strings.Replace(toolTurnWindowConfig(6, "failure_clear"), "repeated_tool_result", "tool_timeout", 1)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "pppww",
		timeout, readPassed, editApplied, bashPassed, readPassed)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, strings.Replace(cfg, "failure_clear", "repair", 1)), "ppppw",
		timeout, readPassed, editApplied, bashPassed, claudeCodeStep{"Bash", timeout.input, bashPassed.result})
}

func TestToolWindowUnrelatedHistoricalFailureDoesNotOwnStall(t *testing.T) {
	checkWindowRoutes(t, toolTurnWindowRouter(t, 6, "failure_clear"), "wwppw",
		bashFailed, readPassed, readPassed, readPassed, editApplied)
}
