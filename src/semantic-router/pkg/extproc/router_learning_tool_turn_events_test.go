package extproc

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Exercise the actual selector and dispatch commit. Each successive prefix
// carries a fresh tool call ID, even for exactly the same operation.
func checkWindowRoutes(t *testing.T, r *OpenAIRouter, want string, steps ...claudeCodeStep) {
	t.Helper()
	var got strings.Builder
	for i := range steps {
		switch model := routeWindowLoop(t, r, steps[:i+1]...); model {
		case "worker":
			got.WriteByte('w')
		case "premium":
			got.WriteByte('p')
		default:
			t.Fatalf("unexpected model %q", model)
		}
	}
	if got.String() != want {
		t.Errorf("routes = %s, want %s (w=worker, p=premium)", got.String(), want)
	}
}

func TestToolWindowConsumesOneContinuousRun(t *testing.T) {
	for _, tc := range []struct {
		source    string
		threshold string
		step      claudeCodeStep
		want      string
	}{
		{"repeated_tool_result", "1", readPassed, "wppwwwwwwww"},
		{"repeated_tool_result", "2", readPassed, "wwppwwwwwww"},
		{"repeated_assistant_reply", "1", readPassed, "wppwwwwwwww"},
		{"tool_repair_failure", "1", bashFailed, "wppwwwwwwww"},
		{"tool_failure_event", "1", bashFailed, "ppwwwwwwwww"},
		{"failed_tool_result", "1", bashFailed, "ppwwwwwwwww"},
	} {
		t.Run(tc.source+tc.threshold, func(t *testing.T) {
			cfg := strings.Replace(toolTurnWindowConfig(1, "failure_clear"), "repeated_tool_result", tc.source, 1)
			cfg = strings.Replace(cfg, "gte: 1", "gte: "+tc.threshold, 1)
			steps := make([]claudeCodeStep, len(tc.want))
			for i := range steps {
				steps[i] = tc.step
			}
			checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), tc.want, steps...)
		})
	}
}

func TestToolWindowUsesOneBudgetAcrossLongRuns(t *testing.T) {
	for _, exit := range []string{"failure_clear", "repair"} {
		checkWindowRoutes(t, toolTurnWindowRouter(t, 6, exit), "wpppppppwww",
			readPassed, readPassed, readPassed, readPassed, readPassed, readPassed,
			readPassed, readPassed, readPassed, readPassed, readPassed)
	}
}

func TestToolWindowAllowsNewRunsAndNewEvidence(t *testing.T) {
	changed := claudeCodeStep{"Read", readPassed.input, map[string]any{"content": "new information"}}
	checkWindowRoutes(t, toolTurnWindowRouter(t, 1, "repair"), "wppwwppwwp",
		readPassed, readPassed, readPassed, readPassed, changed, changed, changed, changed, readPassed, readPassed)
	other := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"is_error": true, "content": "another error"}}
	checkWindowRoutes(t, toolTurnWindowFailureRouter(t, 1), "ppwppwp",
		bashFailed, bashFailed, bashFailed, other, other, other, readMissing)
	// The changed result first appeared during the hold. Its first
	// threshold crossing after the hold still deserves a fresh decision.
	cfg := strings.Replace(toolTurnWindowConfig(1, "repair"), "gte: 1", "gte: 2", 1)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "wwppwpp",
		readPassed, readPassed, readPassed, changed, changed, changed, changed)
}

func TestToolWindowFirstFailedRetryAfterTheBound(t *testing.T) {
	// The first failure of a different operation used the last held step.
	// Its first failed retry is new evidence, even with identical output.
	cfg := strings.Replace(toolTurnWindowConfig(1, "repair"), "repeated_tool_result", "tool_repair_failure", 1)
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "wppppw",
		bashFailed, bashFailed, readMissing, readMissing, readMissing, readMissing)
	// A fresh diagnosis of the original failed operation during the hold
	// already counted as a failed retry. Its next copy adds nothing.
	other := claudeCodeStep{"Bash", bashFailed.input, map[string]any{"is_error": true, "content": "different error"}}
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "wppww",
		bashFailed, bashFailed, other, other, other)
}

func TestToolWindowRepeatDoesNotSwallowNewTimeout(t *testing.T) {
	cfg := strings.Replace(toolTurnWindowConfig(1, "repair"), "    decisions:", `        - name: deadline
          feature: {type: exists, source: {type: tool_timeout}}
    decisions:`, 1)
	cfg = strings.Replace(cfg, "          type: conversation\n          name: repeated_reads", `          operator: OR
          conditions:
            - {type: conversation, name: repeated_reads}
            - {type: conversation, name: deadline}`, 1)
	deadline := claudeCodeStep{"lookup", map[string]any{"query": "books"}, map[string]any{"content": "[timed out after 50ms]"}}
	checkWindowRoutes(t, toolTurnWindowRouterFromConfig(t, cfg), "wppwppw",
		readPassed, readPassed, readPassed, readPassed, deadline, deadline, deadline)
}

func TestToolWindowRetainsNonEventConditions(t *testing.T) {
	repeat := config.RuleNode{Type: config.SignalTypeConversation, Name: "repeat"}
	other := config.RuleNode{Type: config.SignalTypeConversation, Name: "other"}
	for _, op := range []string{"AND", "OR", "NOT"} {
		node := config.RuleNode{Operator: op, Conditions: []config.RuleNode{repeat, other}}
		if op == "NOT" {
			node.Conditions = node.Conditions[:1]
		}
		got, keep := freshToolRule(node, map[string]bool{"conversation:repeat": true})
		if keep != (op != "AND") || (op == "OR" && (len(got.Conditions) != 1 || got.Conditions[0].Name != "other")) ||
			(op == "NOT" && (len(got.Conditions) != 1 || got.Conditions[0].Name != "repeat")) {
			t.Errorf("%s: keep=%v node=%+v", op, keep, got)
		}
	}
}
