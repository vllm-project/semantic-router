package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetUserFeedbackDecision is the decision configured to route on the
// wrong_answer user_feedback rule (see e2e/profiles/signal-routing/values.yaml).
const targetUserFeedbackDecision = "wrong_answer_escalation"

func init() {
	pkgtestcases.Register("user-feedback-routing", pkgtestcases.TestCase{
		Description: "Test user_feedback signal rule matching and routing",
		Tags:        []string{"kubernetes", "routing", "user_feedback"},
		Fn:          testUserFeedbackRouting,
	})
}

func testUserFeedbackRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/user_feedback_routing_cases.json",
		SignalType:     "user_feedback",
		TargetDecision: targetUserFeedbackDecision,
		ResultsTitle:   "USER FEEDBACK ROUTING TEST RESULTS",
		LogLabel:       "User feedback",
		Entrypoint:     "vllm-sr/user-feedback",
	})
}
