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

// modedPolicyRouter routes observedPolicyConfig with the session policy's
// global mode and the session decision's own, either empty for the default.
func modedPolicyRouter(t *testing.T, global, decision string, script ...[2]string) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	document := observedPolicyConfig(t)
	if global != "" {
		document = strings.Replace(document, "session_policy: {enabled: true}", "session_policy: {enabled: true, mode: "+global+"}", 1)
	}
	if decision != "" {
		document = strings.Replace(document, "        retention: {move: keep}\n", "        retention: {move: keep}\n        session_policy: {mode: "+decision+"}\n", 1)
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(&scriptedSessionAnswers{script: script})
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// complainedTurns routes a session's first instruction, then a confident
// "that's wrong", which the policy answers with a move up from fast.
func complainedTurns(t *testing.T, router *OpenAIRouter, session string) (agentTurn, agentTurn) {
	t.Helper()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	first := answered(t, router, session, messages, 30000, 0)
	messages = append(messages, agentAssistantText("Here is the module."), agentUserText("That's wrong: the entry never expires."))
	second := answered(t, router, session, messages, 32000, 29000)
	return first, second
}

// On a decision in apply mode the policy's choice routes the instruction: the
// move up from fast to sonnet, which observe mode only records. Replay and
// the memory say it applied.
func TestADecisionInApplyModeRoutesThePolicysChoice(t *testing.T) {
	script := [][2]string{{"new", "neutral"}, {"continues", "negative-explicit"}}
	first, second := complainedTurns(t, modedPolicyRouter(t, "", config.SessionPolicyModeApply, script...), t.Name()+"-apply")
	require.Equal(t, "fast", first.model, "a session that holds no step keeps the decision's own choice")
	trace := second.ctx.routingMemory.trace
	require.NotNil(t, trace)
	require.Equal(t, sessionpolicy.ActionModelUp, trace.Chosen, "actions %+v", trace.Actions)
	require.Equal(t, "sonnet", second.model)
	require.Equal(t, selectionMethodSessionPolicy, second.ctx.VSRSelectionMethod)
	require.True(t, trace.Applied)
	require.Equal(t, config.SessionPolicyModeApply, trace.Mode)

	utility, ok := sessionPolicyMapForReplay(second.ctx)["utility"].(map[string]interface{})
	require.True(t, ok)
	require.Equal(t, "apply", utility["mode"])
	require.Equal(t, true, utility["applied"])
	require.Equal(t, sessionpolicy.ActionModelUp, storedRoutingMemory(t, second).Records[1].Chosen)

	_, observed := complainedTurns(t, modedPolicyRouter(t, "", "", script...), t.Name()+"-observe")
	require.Equal(t, "fast", observed.model, "observe mode records the move and routes none")
	require.Equal(t, sessionpolicy.ActionModelUp, observed.ctx.routingMemory.trace.Chosen)
	require.False(t, observed.ctx.routingMemory.trace.Applied)
}

// A decision's mode overrides the policy's: under a global apply, a decision
// in observe mode routes nothing.
func TestADecisionsModeOverridesThePolicys(t *testing.T) {
	script := [][2]string{{"new", "neutral"}, {"continues", "negative-explicit"}}
	_, applied := complainedTurns(t, modedPolicyRouter(t, config.SessionPolicyModeApply, "", script...), t.Name()+"-global")
	require.Equal(t, "sonnet", applied.model, "the global apply routes the move")
	_, observed := complainedTurns(t, modedPolicyRouter(t, config.SessionPolicyModeApply, config.SessionPolicyModeObserve, script...), t.Name()+"-override")
	require.Equal(t, "fast", observed.model, "the decision's observe overrides it")
	require.Equal(t, config.SessionPolicyModeObserve, observed.ctx.routingMemory.trace.Mode)
}

// The policy's and a decision's modes are checked.
func TestTheSessionPolicyModesAreChecked(t *testing.T) {
	for policy, want := range map[string]string{
		"{enabled: true, mode: apply}":   "",
		"{enabled: true, mode: observe}": "",
		"{enabled: true, mode: route}":   `session_policy.mode must be "observe" or "apply", got "route"`,
	} {
		_, err := config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, policy)))
		if want == "" {
			require.NoError(t, err, policy)
			continue
		}
		require.ErrorContains(t, err, want, policy)
	}
	document := strings.Replace(observedPolicyConfig(t), "        retention: {move: keep}\n", "        retention: {move: keep}\n        session_policy: {mode: route}\n", 1)
	_, err := config.ParseYAMLBytes([]byte(document))
	require.ErrorContains(t, err, `decision 'session' session_policy.mode must be "observe" or "apply", got "route"`)
}
