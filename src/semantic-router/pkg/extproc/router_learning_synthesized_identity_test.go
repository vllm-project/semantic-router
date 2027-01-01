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

// A client that names its conversation and no session keeps that conversation
// as its session with identity.synthesize set too: a tool turn is held although
// the client rewrote how the conversation starts, and another conversation that
// starts alike gets another key.
func TestSynthesizeKeepsTheConversationAClientNames(t *testing.T) {
	for _, scope := range []string{config.RouterLearningScopeConversation, config.RouterLearningScopeSession} {
		t.Run(scope, func(t *testing.T) {
			router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
				"{enabled: true, hold_decision_on_tool_turns: true, scope: "+scope+", identity: {synthesize: conversation_start}}"), "plan", "implement")
			chat := func(id string) harnessClient {
				return harnessClient{headers: map[string]string{"x-conversation-id": id}, system: "You are a helpful assistant."}
			}
			start := []map[string]any{chatUser("Plan the cache migration.")}
			require.Equal(t, "strong", routeHarnessTurn(t, router, chat("chat-1"), start).model)

			turn := routeHarnessTurn(t, router, chat("chat-1"), []map[string]any{
				chatUser("Summary of the chat so far: plan the cache migration."), chatToolCall("r1"), chatToolResult("r1"),
			})
			require.Equal(t, selectionMethodHoldDecision, turn.ctx.VSRSelectionMethod)
			require.Equal(t, "strong", turn.model)
			require.Equal(t, 1, decider.calls(), "a held tool turn asks nothing")
			identity, ok := router.protectionIdentity(turn.ctx, router.Config.RouterLearning.Protection)
			require.True(t, ok)
			require.Equal(t, "chat-1", identity.sessionID)
			require.False(t, identity.sessionSynthesized)

			first := routeHarnessTurn(t, router, chat("chat-2"), start)
			second := routeHarnessTurn(t, router, chat("chat-3"), start)
			firstIdentity, _ := router.protectionIdentity(first.ctx, router.Config.RouterLearning.Protection)
			secondIdentity, _ := router.protectionIdentity(second.ctx, router.Config.RouterLearning.Protection)
			require.NotEqual(t, firstIdentity.memoryKey, secondIdentity.memoryKey, "two conversations that start alike share the key")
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
