package extproc

import (
	"net/http"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

var routersCacheName = regexp.MustCompile(`^vsr-[0-9a-f]{32}$`)

// cacheName is the prompt_cache_key a backend got.
func cacheName(body map[string]any) string {
	name, _ := body[promptCacheKeyField].(string)
	return name
}

// Whatever API the client speaks, a provider with a place for it gets one name
// for the session: on another model, after a new version of the recipe, and when
// the client begins its history anew. A subagent, another session and another
// person have names of their own. The client hears nothing of it.
func TestASessionKeepsOneNameInTheProvidersCache(t *testing.T) {
	alice, bob := routing.HeaderField{Name: "x-authz-user-id", Value: "alice"}, routing.HeaderField{Name: "x-authz-user-id", Value: "bob"}
	for _, client := range []llmprotocol.WireFormat{llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1} {
		t.Run(string(client), func(t *testing.T) {
			agent := newLoopAgent(t, client, withLoopModels("chat-a", "gpt-a"))
			agent.extra = []routing.HeaderField{alice}
			first := agent.instruct(t, "WORK through the files")
			require.Equal(t, []string{"chat-a"}, first.called)
			name := cacheName(first.bodies[0])
			require.Regexp(t, routersCacheName, name)
			require.NotContains(t, first.header.Get("x-vsr-warnings"), promptCacheKeyField)
			require.Equal(t, name, cacheName(agent.toolTurn(t, "package a").bodies[0]))

			agent.h.load(t, withOnly(t, "gpt-a"))
			moved := agent.toolTurn(t, "package b")
			require.Equal(t, []string{"gpt-a"}, moved.called, string(moved.body))
			require.Equal(t, name, cacheName(moved.bodies[0]), "on another model, by another version of the recipe")
			agent.answer("package c")
			agent.shorten("A summary of the WORK so far.")
			require.Equal(t, name, cacheName(agent.send(t).bodies[0]), "after a compaction")

			nameOf := func(session string, headers ...routing.HeaderField) string {
				other := &loopAgent{h: agent.h, client: client, session: session, extra: headers, maxTokens: 256}
				return cacheName(other.instruct(t, "WORK on something else").bodies[0])
			}
			require.Equal(t, name, nameOf(agent.session, alice), "the session's other calls")
			names := []string{
				name, nameOf(agent.session, bob), nameOf("another session", alice),
				nameOf(agent.session, alice, routing.HeaderField{Name: "x-claude-code-agent-id", Value: "agent-1"}),
			}
			for index, other := range names {
				require.Regexp(t, routersCacheName, other)
				require.NotContains(t, names[:index], other)
			}
		})
	}
}

// A client's own name goes as it is, or as its hash when it is longer than OpenAI
// takes.
func TestAClientsOwnCacheNameStays(t *testing.T) {
	h := newServedModelHarness(t, withLoopModels("chat-a"))
	sent := func(name string) string {
		call := h.send(t, "/v1/chat/completions", chatBody("WORK on it", `,"prompt_cache_key":"`+name+`"`), routing.HeaderField{Name: "x-vsr-session-id", Value: t.Name()})
		require.Equal(t, http.StatusOK, call.status, string(call.body))
		return cacheName(call.bodies[0])
	}
	for _, name := range []string{"mine", strings.Repeat("k", longestPromptCacheKey), strings.Repeat("ü", longestPromptCacheKey)} {
		require.Equal(t, name, sent(name))
	}
	long := sent(strings.Repeat("k", longestPromptCacheKey+1))
	require.Regexp(t, routersCacheName, long)
	require.Equal(t, long, sent(strings.Repeat("k", longestPromptCacheKey+1)))
	require.NotEqual(t, long, sent(strings.Repeat("k", longestPromptCacheKey+2)))
}

// No name goes to a backend that has no place for it or is said to refuse it, for
// a decision that blocks the field, or for a session that the Router derives
// from what its first message says.
func TestWhoGetsNoCacheName(t *testing.T) {
	for name, tc := range map[string]struct {
		model  string
		edit   func(string) string
		client func(*loopAgent)
	}{
		"a Messages backend": {model: "claude-a"},
		"a backend that refuses it": {model: "chat-a", edit: replacing(t, "    - name: chat-a\n",
			"    - name: chat-a\n      unsupported_capabilities: [prompt_cache_key]\n")},
		"a decision that blocks it": {model: "chat-a", edit: replacing(t, "        modelRefs: [",
			"        plugins: [{type: request_params, configuration: {blocked_params: [prompt_cache_key]}}]\n        modelRefs: [")},
		"a client that names no session": {model: "chat-a", client: func(agent *loopAgent) { agent.session = "" }},
	} {
		t.Run(name, func(t *testing.T) {
			edits := []func(string) string{withLoopModels(tc.model)}
			if tc.edit != nil {
				edits = append(edits, tc.edit)
			}
			agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, edits...)
			if tc.client != nil {
				tc.client(agent)
			}
			for _, call := range []servedCall{agent.instruct(t, "WORK through the files"), agent.toolTurn(t, "package a")} {
				require.Equal(t, []string{tc.model}, call.called)
				require.NotContains(t, call.bodies[0], promptCacheKeyField)
				require.NotContains(t, call.header.Get("x-vsr-warnings"), promptCacheKeyField)
			}
		})
	}
}

// A session has a name when its client says which one it is, in a header or in the
// request, and none when the Router has only derived it.
func TestWhichSessionsHaveACacheName(t *testing.T) {
	for provenance, named := range map[SessionProvenance]bool{
		SessionProvenanceHeader: true, SessionProvenanceHarness: true,
		SessionProvenanceNone: false, SessionProvenanceMessageHash: false, SessionProvenanceRequestID: false, SessionProvenanceResponseAPI: false,
		SessionProvenanceResponseChain: false, SessionProvenanceAnthropicPromptCache: false,
	} {
		ctx := &RequestContext{SessionID: "session", SessionProvenance: provenance, SemanticRequest: testNeutralRequest("model", "Read on.")}
		require.Equal(t, named, sessionPromptCacheName(ctx) != "", "%q", provenance)
	}
}

// The name is in the body the backend gets alone: nothing that reads the client's
// own, such as the cache affinity of the selection, finds it. A request the
// Router has nothing to change in keeps its bytes beside it.
func TestTheRoutersCacheNameIsInTheBodyAlone(t *testing.T) {
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	body := `{ "messages": [{"role": "user", "content": "Read on."}],  "model": "` + model + `"}`
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, []byte(body))
	require.NoError(t, err)
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
	ctx.ProtocolEnvelope, ctx.RequestModel, ctx.SessionID, ctx.SessionProvenance = envelope, model, "session", SessionProvenanceHeader
	dispatch, err := router.resolveProviderDispatch(model, "", false)
	require.NoError(t, err)
	prepared, err := router.materializePreparedProviderRequest(dispatch, ctx)
	require.NoError(t, err)
	require.Equal(t, strings.TrimSuffix(body, "}")+`,"prompt_cache_key":"`+sessionPromptCacheName(ctx)+`"}`, string(prepared.body))
	require.Regexp(t, routersCacheName, sessionPromptCacheName(ctx))
	require.Empty(t, ctx.SemanticRequest.PromptCacheKey)
	require.Empty(t, promptCacheKeyStateKey(ctx))
}

// refusesCacheName has every backend refuse a request that names its session.
// What the Router notes of that ends with the test, since the next one's backend
// may listen on the same port.
func (agent *loopAgent) refusesCacheName(t *testing.T, status int, says string) {
	t.Cleanup(promptCacheRefusals.Clear)
	answers := agent.h.backend.answer
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, request map[string]any) bool {
		if cacheName(request) == "" {
			return answers(w, r, request)
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(says))
		return true
	}
}

// How APIs refuse a member they don't define.
var cacheNameRefusals = map[string]struct {
	status int
	says   string
}{
	"Groq":    {http.StatusBadRequest, `{"error":{"message":"property 'prompt_cache_key' is unsupported","type":"invalid_request_error"}}`},
	"Gemini":  {http.StatusBadRequest, `[{"error":{"code":400,"message":"Invalid JSON payload received. Unknown name \"prompt_cache_key\": Cannot find field.","status":"INVALID_ARGUMENT"}}]`},
	"Mistral": {http.StatusUnprocessableEntity, `{"detail":[{"type":"extra_forbidden","loc":["body","prompt_cache_key"],"msg":"Extra inputs are not permitted"}]}`},
}

// A provider that refuses the name gets the request again at once without it, and
// none from then on. It is no failure: the loop has its model, with or without
// another in its decision, and no fallback hears of it.
func TestARefusedCacheNameEndsNothing(t *testing.T) {
	for provider, refusal := range cacheNameRefusals {
		for name, models := range map[string][]string{"alone": {"chat-a"}, "with another": {"chat-a", "claude-a"}} {
			t.Run(provider+"/"+name, func(t *testing.T) {
				agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withRetry(t, models...)...)
				agent.refusesCacheName(t, refusal.status, refusal.says)
				first := agent.instruct(t, "WORK through the files")
				require.Equal(t, http.StatusOK, first.status, string(first.body))
				require.Equal(t, []string{"chat-a", "chat-a"}, first.called)
				require.NotContains(t, first.bodies[1], promptCacheKeyField)
				delete(first.bodies[0], promptCacheKeyField)
				require.Equal(t, first.bodies[0], first.bodies[1], "the same request otherwise")
				require.Nil(t, fallbackOf(first.record))
				require.NotContains(t, first.header.Get("x-vsr-warnings"), promptCacheKeyField)
				require.Equal(t, []string{"chat-a"}, agent.toolTurn(t, "package a").called)
			})
		}
	}
}

// A fallback's candidate that refuses the name gets the same second try, and is
// the one that gets none from then on.
func TestACandidateThatRefusesTheCacheNameServes(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withRetry(t, "claude-a", "chat-a")...)
	refusal := cacheNameRefusals["Groq"]
	agent.refusesCacheName(t, refusal.status, refusal.says)
	agent.fails("claude-a", nil, unreachable, http.StatusGatewayTimeout)
	served := agent.instruct(t, "WORK through the files")
	require.Equal(t, http.StatusOK, served.status, string(served.body))
	require.Equal(t, []string{"claude-a", "chat-a", "chat-a"}, served.called)
	require.NotContains(t, served.bodies[2], promptCacheKeyField)
	require.Equal(t, []string{"chat-a"}, agent.toolTurn(t, "package a").called)
}

// A refusal of anything else is the client's, and the session keeps its name.
func TestAnotherRefusalLeavesTheCacheName(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels("chat-a"))
	agent.fails("chat-a", nil, `{"error":{"message":"Invalid schema for function 'read'","type":"invalid_request_error"}}`, http.StatusBadRequest)
	agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
	refused := agent.exchange(t)
	require.Equal(t, http.StatusBadRequest, refused.status)
	require.Equal(t, []string{"chat-a"}, refused.called)
	require.Regexp(t, routersCacheName, cacheName(agent.send(t).bodies[0]))
}

// Behind Envoy the client has the refusal before the Router can read it. The next
// request goes without the name.
func TestARefusedCacheNameBehindEnvoy(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("chat-a"))
	agent.h.engine = routing.NewEngine(agent.h.router, routing.DefaultOptions)
	refusal := cacheNameRefusals["Groq"]
	agent.refusesCacheName(t, refusal.status, refusal.says)
	agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
	require.Equal(t, http.StatusBadRequest, agent.exchange(t).status)
	again := agent.send(t)
	require.Equal(t, http.StatusOK, again.status, string(again.body))
	require.NotContains(t, again.bodies[0], promptCacheKeyField)
}

// The refusal of a client's own name is the client's to read, and says nothing of
// the Router's.
func TestARefusedCacheNameOfTheClientsIsItsOwn(t *testing.T) {
	for _, gateway := range []string{"standalone", "behind Envoy"} {
		t.Run(gateway, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels("chat-a"))
			if gateway == "behind Envoy" {
				agent.h.engine = routing.NewEngine(agent.h.router, routing.DefaultOptions)
			}
			refusal := cacheNameRefusals["Groq"]
			agent.refusesCacheName(t, refusal.status, refusal.says)
			refused := agent.h.exchange(t, "/v1/chat/completions", chatBody("WORK on it", `,"prompt_cache_key":"mine"`), agent.headers()...)
			require.Equal(t, http.StatusBadRequest, refused.status)
			require.Equal(t, []string{"chat-a"}, refused.called)
			agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
			require.Regexp(t, routersCacheName, cacheName(agent.exchange(t).bodies[0]), "the Router's own is still tried")
		})
	}
}
