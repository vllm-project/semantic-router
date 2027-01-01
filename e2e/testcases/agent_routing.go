package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetAgentDecision is the decision configured to route on the
// explore_subagent agent rule (see e2e/profiles/signal-routing/values.yaml).
const targetAgentDecision = "explore_subagent_routing"

func init() {
	pkgtestcases.Register("agent-routing", pkgtestcases.TestCase{
		Description: "Test agent signal rule matching and routing from harness headers",
		Tags:        []string{"kubernetes", "routing", "agent"},
		Fn:          testAgentRouting,
	})
}

func testAgentRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/agent_routing_cases.json",
		SignalType:     "agent",
		TargetDecision: targetAgentDecision,
		ResultsTitle:   "AGENT ROUTING TEST RESULTS",
		LogLabel:       "Agent",
		Entrypoint:     "vllm-sr/agent",
	})
}
