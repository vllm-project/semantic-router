package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// The trace says why an instruction's answers fell back: the decision call
// failed, the decision model left a question it was asked unanswered, or a
// cue stood in where no question was asked.
func TestTheTraceSaysWhyTheAnswersFellBack(t *testing.T) {
	for name, check := range map[string]struct {
		questions bool
		decider   modelservice.Decider
		cause     string
	}{
		"the decision call failed":     {true, failingDecisionModel{}, sessionpolicy.FallbackUnavailable},
		"a question left unanswered":   {true, silentDecisionModel{}, sessionpolicy.FallbackUnanswered},
		"a cue where nothing is asked": {false, silentDecisionModel{}, sessionpolicy.FallbackCue},
	} {
		t.Run(name, func(t *testing.T) {
			router := cueRouter(t, check.questions, check.decider)
			session := t.Name()
			messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
			answered(t, router, session, messages, 30000, 0)
			messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
			second := answered(t, router, session, messages, 32000, 29000)

			trace := second.ctx.routingMemory.trace
			require.NotNil(t, trace)
			require.True(t, trace.Fallback)
			require.Equal(t, check.cause, trace.FallbackCause)
			require.Equal(t, check.cause, sessionPolicyTraceForReplay(second.ctx)["fallback_cause"])
		})
	}
}
