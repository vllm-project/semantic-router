package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A request that names no session keeps no protection key, unless
// identity.synthesize keys it on its conversation: then its tool turns are
// held as a named session's are, the key is marked synthesized in Replay,
// and another conversation gets another key.
func TestASessionlessConversationIsHeldOnlyWhenSynthesized(t *testing.T) {
	plan := []map[string]any{agentUserText("Plan the cache migration.")}
	loop := append(append([]map[string]any(nil), plan...), agentToolCall("r1", "Read"), agentToolResult("r1", "package cache"))
	for _, tc := range []struct {
		name       string
		protection string
		held       bool
	}{
		{"unset", "{enabled: true, hold_decision_on_tool_turns: true}", false},
		{"synthesized", "{enabled: true, hold_decision_on_tool_turns: true, identity: {synthesize: conversation_start}}", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}", tc.protection), "plan", "implement")
			routeAgentTurn(t, router, "", plan)
			turn := routeAgentTurn(t, router, "", loop)
			held := turn.ctx.VSRSelectionMethod == selectionMethodHoldDecision
			require.Equal(t, tc.held, held, "tool turn method %q", turn.ctx.VSRSelectionMethod)
			identity, ok := router.protectionIdentity(turn.ctx, router.Config.RouterLearning.Protection)
			require.Equal(t, tc.held, ok)
			if !tc.held {
				require.Equal(t, 2, decider.calls(), "an unheld tool turn is decided again")
				return
			}
			require.Equal(t, 1, decider.calls(), "a held tool turn asks nothing")
			replay := sessionPolicyMapForReplay(turn.ctx)
			recorded, _ := replay["identity"].(map[string]interface{})
			require.Equal(t, "synthesized", recorded["identity_source"], "Replay identity %v", replay)

			other := routeAgentTurn(t, router, "", []map[string]any{agentUserText("Write the release notes.")})
			otherIdentity, ok := router.protectionIdentity(other.ctx, router.Config.RouterLearning.Protection)
			require.True(t, ok)
			require.NotEqual(t, identity.memoryKey, otherIdentity.memoryKey, "another conversation shares the key")
		})
	}
}

// identity.synthesize takes only conversation_start.
func TestIdentitySynthesizeIsChecked(t *testing.T) {
	_, err := config.ParseYAMLBytes([]byte(agentSessionConfig("{previous_turns: 2}", "{enabled: true, identity: {synthesize: request_id}}")))
	require.ErrorContains(t, err, `identity.synthesize must be "none" or "conversation_start"`)
	_, err = config.ParseYAMLBytes([]byte(agentSessionConfig("{previous_turns: 2}", "{enabled: true, identity: {synthesize: none}}")))
	require.NoError(t, err)
}
