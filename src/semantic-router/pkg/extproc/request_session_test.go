package extproc

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// sessionOfEachState is what each part of the Router's state keeps the request's
// session under.
func sessionOfEachState(t *testing.T, router *OpenAIRouter, ctx *RequestContext) map[string]string {
	t.Helper()
	states := map[string]string{
		"the session itself":   ctx.SessionID,
		"calls and signatures": sessionMemoScope(ctx),
		"the breaker":          breakerSessionKey(ctx),
		"masking":              requestMaskingScope(ctx).RootSession,
		"sticky tools":         ResolveStickyToolIdentity(ctx, "agent", "policy").StorageKey,
	}
	if identity, ok := router.protectionIdentity(ctx, ctx.protection); ok {
		states["protection"] = identity.sessionID
		require.Equal(t, identity.sessionID, ctx.SessionID, "protection and the rest of the Router's state name one session")
	}
	if session, _, _, err := extractMemoryInfo(ctx); err == nil {
		states["memory"] = session
	}
	record := store.Record{SessionID: ctx.SessionID}
	router.populateReplayIdentity(&record, ctx)
	states["Replay"] = record.SessionID
	return states
}

// Whatever a harness names its session in, everything the Router keeps for one
// of its requests is kept under that session: the same for every request of the
// session, another for any other.
func TestEveryStateIsKeptUnderTheSessionARequestNames(t *testing.T) {
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "secret")
	router := &OpenAIRouter{Config: &config.RouterConfig{}, ResponseAPIFilter: NewResponseAPIFilter(NewMockResponseStore())}
	for _, recording := range loadHarnessRecordings(t) {
		t.Run(recording.name, func(t *testing.T) {
			format := recordedWireFormats[recording.endpoint()]
			seen, routed := map[string]map[string]string{}, map[string]string{}
			for index, call := range recording.Requests {
				ctx := call.context(t, format)
				ctx.SourceFormat, ctx.RequestID = format, fmt.Sprintf("request-%d", index)
				ctx.Headers["x-authz-user-id"] = "user"
				if format == llmprotocol.OpenAIResponsesV1 {
					state, err := router.prepareResponseObjectState(ctx, *ctx.SemanticRequest, call.Body)
					require.NoError(t, err)
					ctx.ResponseObjectState = state
				}
				populateSessionTransitionFields(ctx)
				if call.Expect.Session == "" {
					continue
				}
				for state, session := range sessionOfEachState(t, router, ctx) {
					if seen[state] == nil {
						seen[state] = map[string]string{}
					}
					requireSameIdentity(t, seen[state], call.Expect.Session, session, fmt.Sprintf("request %d, %s", index, state))
				}
				requireSameIdentity(t, routed, call.Expect.Session+"/"+call.Expect.Agent, routingSessionStateKey(ctx), fmt.Sprintf("request %d, its model", index))
			}
			require.NotEmpty(t, seen)
		})
	}
}

// The header an operator names for the session names it for all state. Protection
// waits for that header, and the rest goes by the session a request names
// otherwise.
func TestTheConfiguredSessionHeaderNamesTheSession(t *testing.T) {
	header := "x-tenant-thread"
	protection := config.RouterLearningProtectionConfig{}
	protection.Identity.Headers.Session = &header
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	for name, test := range map[string]struct {
		headers           map[string]string
		session, provider string
		held              bool
	}{
		"both":           {map[string]string{header: "thread", "x-session-id": "client"}, "thread", header, true},
		"only the other": {map[string]string{"x-session-id": "client"}, "client", "x-session-id", false},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := &RequestContext{Headers: test.headers, SemanticRequest: userRequest("Fix the build."), protection: protection}
			populateSessionTransitionFields(ctx)
			require.Equal(t, test.session, ctx.SessionID)
			require.Equal(t, test.provider, ctx.SessionIDHeader)
			identity, held := router.protectionIdentity(ctx, protection)
			require.Equal(t, test.held, held)
			if held {
				require.Equal(t, test.session, identity.sessionID)
			}
		})
	}
}

func userRequest(text string) *llmprotocol.Request {
	return &llmprotocol.Request{Messages: []llmprotocol.Message{{
		Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}},
	}}}
}

// A Responses client that names no session goes on by sending its conversation
// again or by the id of the stored response. The provider's id behind a short
// one comes back either way, and in no other conversation.
func TestACallComesBackToAResponsesClientWithoutASession(t *testing.T) {
	stored, unstored := true, false
	for name, test := range map[string]struct {
		store        *bool
		again, chain bool
	}{
		"store unset": {nil, true, true}, "store true": {&stored, false, true}, "store false": {&unstored, true, false},
	} {
		t.Run(name, func(t *testing.T) {
			resetToolCallIDsForTesting()
			t.Cleanup(resetToolCallIDsForTesting)
			router := &OpenAIRouter{ResponseAPIFilter: NewResponseAPIFilter(NewMockResponseStore())}
			request := func(text, previous string) *RequestContext {
				asked := userRequest(text)
				asked.Store = test.store
				ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, Headers: map[string]string{}, SemanticRequest: asked, TraceContext: t.Context()}
				state, err := router.prepareResponseObjectState(ctx, *asked, nil)
				require.NoError(t, err)
				if previous != "" {
					state.PreviousResponseID, state.ConversationHistory = previous, []*responseapi.StoredResponse{{ID: previous}}
					state.SessionTrackingID = determineSessionTrackingID("", state.ConversationHistory, state.GeneratedResponseID)
				}
				ctx.ResponseObjectState = state
				populateSessionTransitionFields(ctx)
				return ctx
			}
			first := request("Price the deal.", "")
			short := router.toolCallIDShortener(first, func() string { return "gemini" })(gatewaySignedToolCallID)
			require.NotEqual(t, gatewaySignedToolCallID, short)
			comesBack := func(ctx *RequestContext) bool {
				history := llmprotocol.Request{Messages: []llmprotocol.Message{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
					Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: short, Name: "read"},
				}}}}}
				return router.projectToolCallIDs(ctx, history, "gemini").Messages[0].Content[0].ToolCall.ID == gatewaySignedToolCallID
			}
			require.Equal(t, test.again, comesBack(request("Price the deal.", "")), "the conversation again")
			require.Equal(t, test.chain, comesBack(request("list price 120", first.ResponseObjectState.GeneratedResponseID)), "the response's id")
			require.False(t, comesBack(request("Another deal.", "")))
			require.False(t, comesBack(request("list price 120", "resp_another")))
		})
	}
}
