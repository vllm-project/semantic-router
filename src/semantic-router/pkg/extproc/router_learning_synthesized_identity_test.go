package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func headerlessChatContext(t *testing.T, user, tenant, messages string) *RequestContext {
	t.Helper()
	body := []byte(`{"model":"vllm-sr/auto","messages":` + messages + `}`)
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
	require.NoError(t, err)
	return &RequestContext{
		TraceContext: t.Context(),
		Headers: map[string]string{
			headers.AuthzUserID:   user,
			headers.AuthzTenantID: tenant,
		},
		SemanticRequest: &request,
		SourceFormat:    llmprotocol.OpenAIChatV1,
	}
}

const chatInstruction = `{"role":"user","content":"Plan the cache migration."}`

func TestSynthesizedProtectionHoldsHeaderlessChatToolTurn(t *testing.T) {
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "test-secret")
	for _, enabled := range []bool{false, true} {
		name, identity := "disabled", ""
		if enabled {
			name, identity = "enabled", ", identity: {synthesize: conversation_start}"
		}
		t.Run(name, func(t *testing.T) {
			router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
				"{enabled: true, hold_decision_on_tool_turns: true"+identity+"}"), "plan", "implement")
			run := func(messages string) (*RequestContext, string) {
				t.Helper()
				ctx := headerlessChatContext(t, "alice", "tenant", messages)
				decision, _, _, _, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(ctx.SemanticRequest), ctx)
				require.NoError(t, err)
				require.NoError(t, commitAgenticSessionDecision(ctx))
				return ctx, decision
			}
			_, first := run("[" + chatInstruction + "]")
			ctx, next := run("[" + chatInstruction + `,
				{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]},
				{"role":"tool","tool_call_id":"call_1","content":"package cache"}]`)
			require.Equal(t, "plan", first)
			policy := sessionPolicyMapForReplay(ctx)
			replay := buildReplayLearningDiagnostics(ctx)
			trace := learningTraceOf(t, ctx)
			if !enabled {
				require.Equal(t, "implement", next)
				require.Equal(t, 2, decider.calls())
				require.NotContains(t, policy, "identity_source")
				require.NotContains(t, trace, "identity_source")
				return
			}
			require.Equal(t, "plan", next)
			require.Equal(t, 1, decider.calls())
			require.Equal(t, toolTurnHoldReason, replay.Protection.Reason)
			require.Equal(t, "synthesized", replay.Protection.IdentitySource)
			require.Equal(t, "synthesized", policy["identity_source"])
			require.Contains(t, trace, "identity_source=synthesized")
			require.NotContains(t, trace, "cc-start-")
		})
	}
}

func TestSynthesizedProtectionIdentityScope(t *testing.T) {
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "test-secret")
	cfg := config.RouterLearningProtectionConfig{
		Identity: config.RouterLearningIdentityConfig{Synthesize: config.RouterLearningIdentityConversationStart},
	}
	newContext := func(user, tenant string) *RequestContext {
		return headerlessChatContext(t, user, tenant, "["+chatInstruction+"]")
	}
	alice, ok := resolveProtectionIdentity(newContext("alice", "one"), cfg)
	require.True(t, ok)
	require.True(t, alice.synthesized)
	for _, ctx := range []*RequestContext{newContext("bob", "one"), newContext("alice", "two")} {
		other, ok := resolveProtectionIdentity(ctx, cfg)
		require.True(t, ok)
		require.NotEqual(t, alice.memoryKey, other.memoryKey)
	}
	for _, header := range []string{headers.VSRSessionID, headers.XConversationID} {
		ctx := newContext("alice", "one")
		ctx.Headers[header] = alice.sessionID
		explicit, ok := resolveProtectionIdentity(ctx, cfg)
		require.True(t, ok)
		require.False(t, explicit.synthesized)
		require.NotEqual(t, alice.memoryKey, explicit.memoryKey)
	}
	_, ok = resolveProtectionIdentity(newContext("", "one"), cfg)
	require.False(t, ok)
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "")
	require.ErrorContains(t, validateSynthesizedProtectionSecret(cfg), "USER_SCOPE_NAMESPACE_SECRET")
	_, ok = resolveProtectionIdentity(newContext("alice", "one"), cfg)
	require.False(t, ok)
}

func TestSynthesizedProtectionOpensRoutingMemoryWithPerRequestIDs(t *testing.T) {
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "test-secret")
	router, _ := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, session_policy: {enabled: true}, identity: {synthesize: conversation_start}}"), "plan")
	var firstKey sessionMemoKey
	for i, id := range []string{"request-one", "request-two"} {
		ctx := headerlessChatContext(t, "alice", "tenant", "["+chatInstruction+"]")
		ctx.SessionID, ctx.SessionProvenance = id, SessionProvenanceRequestID
		router.openRoutingMemory(ctx, extractSignalConversationHistory(ctx.SemanticRequest), nil)
		require.NotNil(t, ctx.routingMemory)
		require.Equal(t, id, ctx.SessionID)
		require.Equal(t, SessionProvenanceRequestID, ctx.SessionProvenance)
		if i == 0 {
			firstKey = ctx.routingMemory.key
		} else {
			require.Equal(t, firstKey, ctx.routingMemory.key)
		}
	}
}
