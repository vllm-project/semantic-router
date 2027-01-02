package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetProjectionPartitionDecision is the decision of the partition's default
// member (see e2e/profiles/signal-routing/values.yaml). The negative case
// names the fallback decision it expects, so it does not rely on this one
// alone.
const targetProjectionPartitionDecision = "general_routing"

func init() {
	pkgtestcases.Register("projection-partition-routing", pkgtestcases.TestCase{
		Description: "A partition keeps one of the domain rules that matched, adds its default when none did, and adds nothing when the domain signal failed",
		Tags:        []string{"kubernetes", "routing", "projection", "domain"},
		Fn:          testProjectionPartitionRouting,
	})
}

// A partition has no output of its own: it changes which domain rules the
// trace lists, so the cases assert those.
func testProjectionPartitionRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/projection_partition_routing_cases.json",
		SignalType:     "domain",
		TargetDecision: targetProjectionPartitionDecision,
		ResultsTitle:   "PROJECTION PARTITION ROUTING TEST RESULTS",
		LogLabel:       "Projection partition",
		Entrypoint:     "vllm-sr/projection-partition",
		RequireTrace:   true,
	})
}
