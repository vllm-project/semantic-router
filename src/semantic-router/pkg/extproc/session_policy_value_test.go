package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A decision's own value_usd scores the instructions it matches; the policy's
// stays the default for the others. A negative value is refused.
func TestADecisionsValueOverridesThePolicys(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	overridden := strings.Replace(observedPolicyConfig(t), "        retention: {move: keep}\n",
		"        retention: {move: keep}\n        session_policy: {value_usd: 3}\n", 1)
	cfg, err := config.ParseYAMLBytes([]byte(overridden))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(&scriptedSessionAnswers{script: [][2]string{{"new", "neutral"}, {"continues", "negative-explicit"}}})
	router := &OpenAIRouter{Config: cfg, Classifier: classifier}

	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 30000, 0)
	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
	trace := answered(t, router, session, messages, 32000, 29000).ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.Equal(t, 3.0, trace.ValueUSD)
	keep := trace.Actions[sessionpolicy.ActionKeep]
	require.InDelta(t, 3*keep.P, keep.Quality, 1e-6, "quality is the decision's value times the chance")

	_, err = config.ParseYAMLBytes([]byte(strings.Replace(overridden, "value_usd: 3", "value_usd: -1", 1)))
	require.ErrorContains(t, err, "decision 'session' session_policy: value_usd cannot be negative")
}
