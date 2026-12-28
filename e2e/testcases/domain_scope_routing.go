package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetDomainScopeDecision is one of the decisions a domain rule routes to
// (see e2e/profiles/signal-routing/values.yaml). Every negative case names the
// fallback decision it expects, so none relies on this one alone.
const targetDomainScopeDecision = "law_routing"

func init() {
	pkgtestcases.Register("domain-scope-routing", pkgtestcases.TestCase{
		Description: "A domain a recipe declares routes to its rule's decision, and one it does not declare matches no rule",
		Tags:        []string{"kubernetes", "routing", "domain"},
		Fn:          testDomainScopeRouting,
	})
}

func testDomainScopeRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/domain_scope_routing_cases.json",
		SignalType:     "domain",
		TargetDecision: targetDomainScopeDecision,
		ResultsTitle:   "DOMAIN SCOPE ROUTING TEST RESULTS",
		LogLabel:       "Domain scope",
		Entrypoint:     "vllm-sr/domain",
		RequireTrace:   true,
	})
}
