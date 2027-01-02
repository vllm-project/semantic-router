package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetProjectionValueSourceDecision is one of the recipe's decisions (see
// e2e/profiles/signal-routing/values.yaml). Every negative case names the
// fallback decision it expects, so none relies on this one alone.
const targetProjectionValueSourceDecision = "follow_up_routing"

func init() {
	pkgtestcases.Register("projection-value-source-routing", pkgtestcases.TestCase{
		Description: "A projection score reads each input as its value_source says (confidence, raw, or binary with match and miss), and a mapping's calibration sets the confidence of its output",
		Tags:        []string{"kubernetes", "routing", "projection"},
		Fn:          testProjectionValueSourceRouting,
	})
}

// The trace lists no scores or confidences, so the recipe maps each value to
// an output that a wrong value would not select.
func testProjectionValueSourceRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/projection_value_source_routing_cases.json",
		SignalType:     "projection",
		TargetDecision: targetProjectionValueSourceDecision,
		ResultsTitle:   "PROJECTION VALUE SOURCE ROUTING TEST RESULTS",
		LogLabel:       "Projection value source",
		Entrypoint:     "vllm-sr/projection-values",
		RequireTrace:   true,
	})
}
