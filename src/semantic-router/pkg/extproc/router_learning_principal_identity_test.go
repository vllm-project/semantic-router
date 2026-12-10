package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func principalIdentityRouter(body string) *OpenAIRouter {
	cfg := &config.RouterConfig{}
	cfg.RouterLearning.Protection.Scope = config.RouterLearningScopeSession
	cfg.RouterLearning.Protection.Identity.Body = body
	return &OpenAIRouter{Config: cfg}
}

// codexContext is a Codex Responses request from user (none when empty). It
// carries its ids in the session-id and thread-id headers, or only in the
// body's client_metadata.
func codexContext(user string, inHeaders bool, ignoreBody bool) *RequestContext {
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, Headers: map[string]string{}}
	body := []byte(`{"client_metadata":{"session_id":"cx-session","thread_id":"cx-child","turn_id":"turn-1"}}`)
	if inHeaders {
		ctx.Headers[headers.CodexSessionID] = "cx-session"
		ctx.Headers[headers.CodexThreadID] = "cx-child"
		body = nil
	}
	if user != "" {
		ctx.Headers["x-authz-user-id"] = user
	}
	observeAgentTurn(ctx, body, ignoreBody)
	return ctx
}

// Two authenticated users that send the same Codex ids, through headers or
// only through client_metadata, hold separate session state; one user's
// repeated requests keep theirs; a request without an authenticated user
// keeps the key it has today.
func TestProtectionKeysAreNamespacedByTheAuthenticatedUser(t *testing.T) {
	r := principalIdentityRouter("")
	protection := r.Config.RouterLearning.Protection
	unscoped := sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "cx-session", "agent", "cx-child")
	for name, inHeaders := range map[string]bool{"headers": true, "client_metadata": false} {
		t.Run(name, func(t *testing.T) {
			key := func(user string) string {
				t.Helper()
				identity, ok := r.protectionIdentity(codexContext(user, inHeaders, false), protection)
				require.True(t, ok, "user %q resolved no identity", user)
				require.Equal(t, "cx-session", identity.sessionID)
				require.Equal(t, "cx-child", identity.agentID)
				return identity.memoryKey
			}
			alice, bob := key("alice"), key("bob")
			require.NotEqual(t, alice, bob)
			require.Equal(t, alice, key("alice"))
			require.NotEqual(t, unscoped, alice)
			require.Equal(t, unscoped, key(""))
		})
	}
}

// With identity.body: ignore, ids carried only in client_metadata or in the
// turn metadata header give no session, while the session-id header still
// does; what started the thread is still read.
func TestIgnoredBodyIdentityReadsOnlyTheHeaders(t *testing.T) {
	r := principalIdentityRouter(config.RouterLearningIdentityBodyIgnore)
	protection := r.Config.RouterLearning.Protection

	inBody := codexContext("alice", false, true)
	require.Empty(t, inBody.AgentTurn.SessionID)
	require.Empty(t, inBody.AgentTurn.ThreadID)
	require.Empty(t, inBody.AgentTurn.TurnID)
	if identity, ok := r.protectionIdentity(inBody, protection); ok {
		t.Fatalf("ids only in client_metadata resolved %+v", identity)
	}

	inMetadataHeader := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, Headers: map[string]string{
		headers.XCodexTurnMetadata: `{"session_id":"cx-session","thread_id":"cx-child","turn_id":"turn-1","thread_source":"thread_title"}`,
	}}
	observeAgentTurn(inMetadataHeader, nil, true)
	require.Equal(t, "thread_title", inMetadataHeader.AgentTurn.ThreadSource)
	if identity, ok := r.protectionIdentity(inMetadataHeader, protection); ok {
		t.Fatalf("ids only in the turn metadata header resolved %+v", identity)
	}

	identity, ok := r.protectionIdentity(codexContext("alice", true, true), protection)
	require.True(t, ok)
	require.Equal(t, "cx-session", identity.sessionID)
	require.Equal(t, "cx-child", identity.agentID)

	trusting := principalIdentityRouter(config.RouterLearningIdentityBodyTrust)
	identity, ok = trusting.protectionIdentity(codexContext("alice", false, false), trusting.Config.RouterLearning.Protection)
	require.True(t, ok)
	require.Equal(t, "cx-session", identity.sessionID)
}

// Every session key the Router derives, not only protection's, is per user:
// routing and selection state, and a client's prompt_cache_key.
func TestSessionKeysAreNamespacedByTheAuthenticatedUser(t *testing.T) {
	as := func(user string) *RequestContext {
		return &RequestContext{Headers: map[string]string{"x-authz-user-id": user}}
	}
	plain := sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "shared")
	alice, again := sessionKey(as("alice"), config.DefaultRecipeName, "shared"), sessionKey(as("alice"), config.DefaultRecipeName, "shared")
	require.NotEqual(t, alice, sessionKey(as("bob"), config.DefaultRecipeName, "shared"))
	require.Equal(t, alice, again)
	require.Equal(t, plain, sessionKey(&RequestContext{}, config.DefaultRecipeName, "shared"))
	require.Empty(t, sessionKey(as("alice"), config.DefaultRecipeName, ""), "a request without a session got a key")
}
