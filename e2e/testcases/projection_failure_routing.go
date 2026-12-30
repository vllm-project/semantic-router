package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetProjectionFailureDecision is the decision of the low-risk output,
// which a failed input read as 0 would select (see
// e2e/profiles/signal-routing/values.yaml).
const targetProjectionFailureDecision = "risk_low_routing"

func init() {
	pkgtestcases.Register("projection-failure-routing", pkgtestcases.TestCase{
		Description: "A projection score whose input signal failed emits no output and is not read as 0, so the decision's on_unknown policy applies",
		Tags:        []string{"kubernetes", "routing", "projection"},
		Fn:          testProjectionFailureRouting,
	})
}

func testProjectionFailureRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/projection_failure_routing_cases.json",
		SignalType:     "projection",
		TargetDecision: targetProjectionFailureDecision,
		ResultsTitle:   "PROJECTION FAILURE ROUTING TEST RESULTS",
		LogLabel:       "Projection failure",
		Entrypoint:     "vllm-sr/projection-failure",
		RequireTrace:   true,
	})
}
