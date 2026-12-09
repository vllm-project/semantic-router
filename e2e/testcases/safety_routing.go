package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetSafetyDecision is the decision configured to route on the
// unsafe_request safety rule (see e2e/profiles/signal-routing/values.yaml).
const targetSafetyDecision = "unsafe_request_guard"

func init() {
	pkgtestcases.Register("safety-routing", pkgtestcases.TestCase{
		Description: "Test safety signal rule matching and routing",
		Tags:        []string{"kubernetes", "routing", "safety"},
		Fn:          testSafetyRouting,
	})
}

func testSafetyRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/safety_routing_cases.json",
		SignalType:     "safety",
		TargetDecision: targetSafetyDecision,
		ResultsTitle:   "SAFETY ROUTING TEST RESULTS",
		LogLabel:       "Safety",
		Entrypoint:     "vllm-sr/safety",
	})
}
