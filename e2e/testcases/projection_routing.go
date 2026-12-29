package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetProjectionDecision is one of the decisions a projection output routes
// to (see e2e/profiles/signal-routing/values.yaml). Every negative case names
// the fallback decision it expects, so none relies on this one alone.
const targetProjectionDecision = "escalation_high_routing"

func init() {
	pkgtestcases.Register("projection-routing", pkgtestcases.TestCase{
		Description: "Weighted sums of keyword signals, one of which reads another, emit the first threshold band they reach, every match under multi_emit, or nothing",
		Tags:        []string{"kubernetes", "routing", "projection"},
		Fn:          testProjectionRouting,
	})
}

func testProjectionRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/projection_routing_cases.json",
		SignalType:     "projection",
		TargetDecision: targetProjectionDecision,
		ResultsTitle:   "PROJECTION ROUTING TEST RESULTS",
		LogLabel:       "Projection",
		Entrypoint:     "vllm-sr/projection",
		RequireTrace:   true,
	})
}
