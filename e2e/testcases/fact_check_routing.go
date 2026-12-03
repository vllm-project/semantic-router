package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetFactCheckDecision is the decision configured to route on the
// needs_fact_check rule (see the fact_check recipe in
// e2e/profiles/signal-routing/values.yaml). An answered request matches one of
// the two complementary rules; only an unanswered one matches neither.
const targetFactCheckDecision = "grounded_answer"

func init() {
	pkgtestcases.Register("fact-check-routing", pkgtestcases.TestCase{
		Description: "Test fact_check signal rule matching and routing",
		Tags:        []string{"kubernetes", "routing", "fact_check"},
		Fn:          testFactCheckRouting,
	})
}

func testFactCheckRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/fact_check_routing_cases.json",
		SignalType:     "fact_check",
		TargetDecision: targetFactCheckDecision,
		ResultsTitle:   "FACT CHECK ROUTING TEST RESULTS",
		LogLabel:       "Fact check",
		Entrypoint:     "vllm-sr/fact-check",
	})
}
