package testcases

import (
	"context"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// targetTextStateDecision is the decision the text_state recipe routes to when
// its systemone rule, which reads the previous instruction and answer as one
// text, answers follow_up (see e2e/profiles/signal-routing/values.yaml).
const targetTextStateDecision = "follow_up_route"

func init() {
	pkgtestcases.Register("systemone-text-state-routing", pkgtestcases.TestCase{
		Description: "A systemone rule with input history_turns: 1 and render: text reads the previous instruction and the answer the current one replies to as one text, which a deployment that takes text states only answers, and reads no earlier instruction",
		Tags:        []string{"kubernetes", "routing", "systemone"},
		Fn:          testSystemOneTextStateRouting,
	})
}

func testSystemOneTextStateRouting(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	return runSignalRoutingTest(ctx, client, opts, signalRoutingConfig{
		TestDataPath:   "e2e/testcases/testdata/systemone_text_state_cases.json",
		SignalType:     "systemone",
		TargetDecision: targetTextStateDecision,
		ResultsTitle:   "SYSTEMONE TEXT STATE ROUTING TEST RESULTS",
		LogLabel:       "SystemOne text state",
		Entrypoint:     "vllm-sr/text-state",
	})
}
