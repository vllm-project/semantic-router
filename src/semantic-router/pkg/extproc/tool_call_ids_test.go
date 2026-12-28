package extproc

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// gatewaySignedToolCallID has the shape of the id a gateway gives a Gemini
// tool call, "call_" and the call's thought signature in 441 characters, with
// the base64 characters "+", "/" and "=" clients rewrite. The signature is a
// fixed pattern, not a real one.
var gatewaySignedToolCallID = "call_" + strings.Repeat("CiQBjz1rX+9yT/v2", 28)[:434] + "=="

// gatewayLongSignedToolCallID carries a longer signature, as Gemini gives
// after more thought: over the 1,024 bytes the Router allows other ids.
var gatewayLongSignedToolCallID = "call_" + strings.Repeat("CiQBjz1rX+9yT/v2", 256)[:4094] + "=="

var gatewaySignedToolCallIDs = []string{gatewaySignedToolCallID, gatewayLongSignedToolCallID}

// gatewayMissingSignature is the error the gateway answers a tool call whose
// id lost its thought signature with.
const gatewayMissingSignature = "Function call is missing a thought_signature in functionCall parts"

func gatewayChatReply(id string) []byte {
	return []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"read","arguments":"{\"path\":\"deal.md\"}"}}]}}],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}`)
}

func gatewayChatStream(id string) []byte {
	return []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"` + id + `","type":"function","function":{"name":"read","arguments":"{\"path\":"}}]},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"deal.md\"}"}}]},"finish_reason":"tool_calls"}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"gemini-3.8-flash","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}

data: [DONE]

`)
}

// gatewayCheck answers a request forwarded to the gateway as it does: a tool
// call or result whose id is not one the gateway gave has lost its thought
// signature.
func gatewayCheck(t *testing.T, body []byte) error {
	t.Helper()
	ids := map[string]bool{}
	var walk func(any)
	walk = func(value any) {
		switch value := value.(type) {
		case map[string]any:
			for key, member := range value {
				if text, ok := member.(string); ok && (key == "tool_call_id" || key == "id" && value["function"] != nil) {
					ids[text] = true
				}
				walk(member)
			}
		case []any:
			for _, member := range value {
				walk(member)
			}
		}
	}
	var decoded any
	require.NoError(t, json.Unmarshal(body, &decoded))
	walk(decoded)
	require.NotEmpty(t, ids, string(body))
	for id := range ids {
		if !slices.Contains(gatewaySignedToolCallIDs, id) {
			return fmt.Errorf("400 invalid_request: %s", gatewayMissingSignature)
		}
	}
	return nil
}

// clientRewritesToolCallID rewrites an id the way agent harnesses that keep
// ids within their own limits do: characters outside letters, digits, "_"
// and "-" become "_", and the id is cut to 64 characters.
func clientRewritesToolCallID(id string) string {
	rewritten := strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-' {
			return r
		}
		return '_'
	}, id)
	return rewritten[:min(len(rewritten), toolCallIDMaxLength)]
}

// openClawRewritesToolCallID rewrites an id as OpenClaw 2026.12.1 does, which
// also strips every "_".
func openClawRewritesToolCallID(id string) string {
	return strings.ReplaceAll(clientRewritesToolCallID(id), "_", "")
}

func toolCallIDContext(t *testing.T, client llmprotocol.WireFormat) *RequestContext {
	t.Helper()
	ctx := &RequestContext{
		SourceFormat: client, TargetFormat: llmprotocol.OpenAIChatV1,
		RequestModel: "gemini", VSRSelectedModel: "gemini", TraceContext: t.Context(),
		SessionID: "openclaw-session-1", SessionProvenance: SessionProvenanceHeader,
		SemanticRequest: &llmprotocol.Request{
			Generation: 2,
			Tools:      []llmprotocol.Tool{{Name: "read", InputSchema: json.RawMessage(`{"type":"object"}`)}},
		},
	}
	if client == llmprotocol.OpenAIResponsesV1 {
		ctx.ResponseObjectState = &ResponseObjectState{GeneratedResponseID: "resp_router_owned"}
	}
	return ctx
}

// clientFollowUp is the client's next request in its own format: the tool
// call it was given, under the id it holds, and the call's result.
func clientFollowUp(client llmprotocol.WireFormat, id string) []byte {
	switch client {
	case llmprotocol.AnthropicMessagesV1:
		return []byte(`{"model":"vllm-sr/auto","max_tokens":256,"tools":[{"name":"read","input_schema":{"type":"object"}}],"messages":[
			{"role":"user","content":"Price the deal."},
			{"role":"assistant","content":[{"type":"tool_use","id":"` + id + `","name":"read","input":{"path":"deal.md"}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"` + id + `","content":"list price 120"}]}]}`)
	case llmprotocol.OpenAIResponsesV1:
		return []byte(`{"model":"vllm-sr/auto","store":false,"tools":[{"type":"function","name":"read","parameters":{"type":"object"}}],"input":[
			{"type":"message","role":"user","content":[{"type":"input_text","text":"Price the deal."}]},
			{"type":"function_call","call_id":"` + id + `","name":"read","arguments":"{\"path\":\"deal.md\"}"},
			{"type":"function_call_output","call_id":"` + id + `","output":"list price 120"}]}`)
	default:
		return []byte(`{"model":"vllm-sr/auto","tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}],"messages":[
			{"role":"user","content":"Price the deal."},
			{"role":"assistant","content":null,"tool_calls":[{"id":"` + id + `","type":"function","function":{"name":"read","arguments":"{\"path\":\"deal.md\"}"}}]},
			{"role":"tool","tool_call_id":"` + id + `","content":"list price 120"}]}`)
	}
}

// dispatchFollowUp encodes the client's next request for model, as the
// Router sends it to the gateway.
func dispatchFollowUp(t *testing.T, router *OpenAIRouter, client llmprotocol.WireFormat, id, model string) []byte {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(client, clientFollowUp(client, id))
	require.NoError(t, err)
	request.Sampling.MaxOutputTokens = llmprotocol.Int64(256)
	ctx := toolCallIDContext(t, client)
	ctx.RequestModel, ctx.VSRSelectedModel = model, model
	ctx.SemanticRequest, ctx.ProtocolEnvelope = &request, envelope
	dispatched, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	return dispatched
}

var toolCallIDClients = []llmprotocol.WireFormat{
	llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1,
}

func TestToolCallIDsClientsCannotKeepAreShortened(t *testing.T) {
	require.Len(t, gatewaySignedToolCallID, 441)
	require.Greater(t, len(gatewayLongSignedToolCallID), llmprotocol.DefaultPolicy().Limits.IdentifierBytes)
	for _, id := range []string{gatewaySignedToolCallID, gatewayLongSignedToolCallID, "call_" + strings.Repeat("a", 60), "call.1", "call:1", "call/1"} {
		require.True(t, toolCallIDNeedsShortID(id), id)
	}
	for _, id := range []string{"call_1", "toolu_01ABC", "chatcmpl-tool-" + strings.Repeat("f", 32), strings.Repeat("a", 64)} {
		require.False(t, toolCallIDNeedsShortID(id), id)
	}
	short := shortToolCallID(gatewaySignedToolCallID, llmprotocol.OpenAIChatV1)
	require.Regexp(t, `^call[0-9a-f]{24}$`, short)
	require.Equal(t, short, clientRewritesToolCallID(short), "a client keeps the short id as it is")
	require.Equal(t, short, openClawRewritesToolCallID(short), "so does one that strips every \"_\"")
	require.Regexp(t, `^toolu_[0-9a-f]{24}$`, shortToolCallID(gatewaySignedToolCallID, llmprotocol.AnthropicMessagesV1))
}

// forEachSignedToolCallID runs test for a client of every format and each
// signed id the gateway gives.
func forEachSignedToolCallID(t *testing.T, test func(t *testing.T, client llmprotocol.WireFormat, signed string)) {
	for _, signed := range gatewaySignedToolCallIDs {
		for _, client := range toolCallIDClients {
			t.Run(fmt.Sprintf("%s/%d", client, len(signed)), func(t *testing.T) {
				resetToolCallIDsForTesting()
				t.Cleanup(resetToolCallIDsForTesting)
				test(t, client, signed)
			})
		}
	}
}

// The gateway's reply reaches a client of every format with a short id, the
// client sends that id back, and the gateway receives its own id again: in the
// call and in its result.
func TestASignedToolCallIDSurvivesTheRoundTripBuffered(t *testing.T) {
	forEachSignedToolCallID(t, func(t *testing.T, client llmprotocol.WireFormat, signed string) {
		router := &OpenAIRouter{}
		ctx := toolCallIDContext(t, client)
		response := router.handleNonStreamingResponseBody(gatewayChatReply(signed), ctx, 0, false)
		body := string(response.GetResponseBody().GetResponse().GetBodyMutation().GetBody())
		short := shortToolCallID(signed, client)
		require.Contains(t, body, short)
		require.NotContains(t, body, "CiQBjz1rX", "the client must not receive the signed id")
		require.Equal(t, short, ctx.SemanticResponse.Output[0].Content[0].ToolCall.ID)

		dispatched := dispatchFollowUp(t, router, client, openClawRewritesToolCallID(short), "gemini")
		require.NoError(t, gatewayCheck(t, dispatched))
		require.Equal(t, 2, strings.Count(string(dispatched), signed), string(dispatched))
	})
}

// A short id comes back as the Router issued it, with the "_" of an earlier
// build that a proxy still restores, or for a Messages client stripped of its
// "_"; each reaches the gateway as its own id. An id that only looks like a
// short one goes as the client sent it.
func TestAShortToolCallIDComesBackInTheFormsClientsSend(t *testing.T) {
	resetToolCallIDsForTesting()
	t.Cleanup(resetToolCallIDsForTesting)
	router := &OpenAIRouter{}
	for client, forms := range map[llmprotocol.WireFormat]func(short string) []string{
		llmprotocol.OpenAIChatV1:        func(short string) []string { return []string{short, "call_" + short[len("call"):]} },
		llmprotocol.AnthropicMessagesV1: func(short string) []string { return []string{short, "toolu" + short[len("toolu_"):]} },
	} {
		short := router.toolCallIDShortener(toolCallIDContext(t, client), func() string { return "gemini" })(gatewaySignedToolCallID)
		for _, form := range forms(short) {
			require.NoError(t, gatewayCheck(t, dispatchFollowUp(t, router, client, form, "gemini")), "%s as %s", short, form)
		}
	}
	lookalike := "call_" + strings.Repeat("0", 24)
	require.Contains(t, string(dispatchFollowUp(t, router, llmprotocol.OpenAIChatV1, lookalike, "gemini")), lookalike)
}

func TestASignedToolCallIDSurvivesTheRoundTripStreamed(t *testing.T) {
	forEachSignedToolCallID(t, func(t *testing.T, client llmprotocol.WireFormat, signed string) {
		router := &OpenAIRouter{}
		ctx := toolCallIDContext(t, client)
		response := router.handleSemanticStreamingResponseBody(gatewayChatStream(signed), true, ctx)
		body := string(response.GetResponseBody().GetResponse().GetBodyMutation().GetBody())
		short := shortToolCallID(signed, client)
		require.Contains(t, body, short)
		require.NotContains(t, body, "CiQBjz1rX", "the client must not receive the signed id")
		require.NotContains(t, body, "stream_tool_identity_limit")

		dispatched := dispatchFollowUp(t, router, client, short, "gemini")
		require.NoError(t, gatewayCheck(t, dispatched))
		require.Equal(t, 2, strings.Count(string(dispatched), signed), string(dispatched))
	})
}

// What bench reproduced: a client that rewrites the signed id it was given
// sends the gateway an id without the signature, and the gateway refuses the
// turn. A request without a session to keep ids for still gets the signed id,
// as before.
func TestARewrittenSignedIDLosesItsSignature(t *testing.T) {
	for _, signed := range gatewaySignedToolCallIDs {
		t.Run(fmt.Sprint(len(signed)), func(t *testing.T) {
			resetToolCallIDsForTesting()
			t.Cleanup(resetToolCallIDsForTesting)
			router := &OpenAIRouter{}
			ctx := toolCallIDContext(t, llmprotocol.OpenAIChatV1)
			ctx.SessionProvenance = SessionProvenanceRequestID
			response := router.handleNonStreamingResponseBody(gatewayChatReply(signed), ctx, 0, false)
			require.Empty(t, response.GetResponseBody().GetResponse().GetBodyMutation().GetBody(), "the provider's bytes pass")
			require.Equal(t, signed, ctx.SemanticResponse.Output[0].Content[0].ToolCall.ID)

			require.NoError(t, gatewayCheck(t, dispatchFollowUp(t, router, llmprotocol.OpenAIChatV1, signed, "gemini")),
				"echoing the signed id works")
			err := gatewayCheck(t, dispatchFollowUp(t, router, llmprotocol.OpenAIChatV1, clientRewritesToolCallID(signed), "gemini"))
			require.ErrorContains(t, err, gatewayMissingSignature)
		})
	}
}

// Only the model that gave an id gets it back: a failover candidate, or any
// other model a later turn goes to, gets the short id. Ids the session does
// not know pass as they are, and a short id that outlived the session is one.
func TestAShortToolCallIDIsRestoredOnlyForItsModel(t *testing.T) {
	resetToolCallIDsForTesting()
	t.Cleanup(resetToolCallIDsForTesting)
	router := &OpenAIRouter{}
	ctx := toolCallIDContext(t, llmprotocol.OpenAIChatV1)
	shorten := router.toolCallIDShortener(ctx, func() string { return "gemini-fallback" })
	response := llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{{
		Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: gatewaySignedToolCallID, Name: "read"},
	}}}}}
	require.True(t, shortenResponseToolCallIDs(&response, shorten))
	short := response.Output[0].Content[0].ToolCall.ID

	require.Contains(t, string(dispatchFollowUp(t, router, llmprotocol.OpenAIChatV1, short, "gemini-fallback")), gatewaySignedToolCallID)
	other := string(dispatchFollowUp(t, router, llmprotocol.OpenAIChatV1, short, "claude"))
	require.NotContains(t, other, gatewaySignedToolCallID)
	require.Contains(t, other, short)
	unknown := string(dispatchFollowUp(t, router, llmprotocol.OpenAIChatV1, "call_unknown", "gemini-fallback"))
	require.Contains(t, unknown, "call_unknown")

	elsewhere := toolCallIDContext(t, llmprotocol.OpenAIChatV1)
	elsewhere.SessionID = "another-session"
	request := llmprotocol.Request{Messages: []llmprotocol.Message{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
		Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: short, Name: "read"},
	}}}}}
	require.Equal(t, short, router.projectToolCallIDs(elsewhere, request, "gemini-fallback").Messages[0].Content[0].ToolCall.ID,
		"another session never receives this session's ids")
}

// longToolLoop is a history of calls tool calls under the ids id gives.
func longToolLoop(calls int, id func(int) string) llmprotocol.Request {
	messages := []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Go through the files."}}}}
	for index := range calls {
		messages = append(messages,
			llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
				Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: id(index), Name: "read"},
			}}},
			llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{
				Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: id(index)},
			}}})
	}
	return llmprotocol.Request{Messages: messages}
}

// Every request projects its whole history once for each candidate, so a long
// tool loop must not cost a read of the shared store for each of its calls:
// none for the ids providers give their own calls, and one, the first time,
// for an id in the form of the Router's that no Router issued, as the codec
// derives for a Messages client.
func TestALongToolLoopDoesNotAskTheStoreForEveryCall(t *testing.T) {
	server := publishSharedMemoStore(t)
	resetToolCallIDsForTesting()
	t.Cleanup(resetToolCallIDsForTesting)
	router, ctx := &OpenAIRouter{}, toolCallIDContext(t, llmprotocol.AnthropicMessagesV1)
	routerToolCallIDs.get(sessionMemoKey{scope: "warm-up"}, time.Minute, time.Now()) // the client's first use greets the server
	const calls = 300
	project := func(request llmprotocol.Request) int {
		before := server.CommandCount()
		projected := router.projectToolCallIDs(ctx, request, "claude")
		require.Equal(t, request, projected, "every id goes as the client sent it")
		return server.CommandCount() - before
	}

	for name, id := range map[string]func(int) string{
		"anthropic": func(index int) string { return fmt.Sprintf("toolu_01VqTnR8sK3mZxWb4cYh%04d", index) },
		"openai":    func(index int) string { return fmt.Sprintf("call_9fA2kLmQ7rXw3ZtB5nHv%04d", index) },
	} {
		require.Zero(t, project(longToolLoop(calls, id)), name)
	}

	derived := longToolLoop(calls, func(index int) string {
		return shortToolCallID(fmt.Sprintf("call_of_another_backend_%d", index), llmprotocol.AnthropicMessagesV1)
	})
	require.LessOrEqual(t, project(derived), calls+2, "the first time each call is asked for once")
	require.LessOrEqual(t, project(derived), 2, "then only the newest reply's")
}

// A session keeps its ids while it is in use, protection's idle timeout after
// each use, and the store keeps the most recently used ids within its bound.
func TestToolCallIDStoreKeepsIDsWhileTheSessionIsInUse(t *testing.T) {
	store := newSessionMemo("test", 2, sessionMemoBytes)
	start := time.Unix(1_700_000_000, 0)
	ttl := 30 * time.Minute
	first := sessionMemoKey{scope: "s", id: "call_a"}
	store.put(first, "signed-a", "gemini", ttl, start)
	entry, ok := store.get(first, ttl, start.Add(29*time.Minute))
	require.True(t, ok)
	require.Equal(t, "signed-a", entry.value)
	_, ok = store.get(first, ttl, start.Add(58*time.Minute))
	require.True(t, ok, "each use keeps the id for another idle timeout")
	_, ok = store.get(first, ttl, start.Add(89*time.Minute))
	require.False(t, ok, "an id unused for the idle timeout is gone")

	store.put(sessionMemoKey{scope: "s", id: "call_b"}, "signed-b", "gemini", ttl, start)
	store.put(sessionMemoKey{scope: "s", id: "call_c"}, "signed-c", "gemini", ttl, start)
	store.put(sessionMemoKey{scope: "s", id: "call_d"}, "signed-d", "gemini", ttl, start)
	_, ok = store.get(sessionMemoKey{scope: "s", id: "call_b"}, ttl, start)
	require.False(t, ok, "the least recently used id goes first")
	_, ok = store.get(sessionMemoKey{scope: "s", id: "call_d"}, ttl, start)
	require.True(t, ok)
}

// Long ids count by their size: the store drops the least recently used ids
// to stay within its bytes, and replacing an id counts the difference.
func TestToolCallIDStoreKeepsWithinItsBytes(t *testing.T) {
	signed := func(fill byte) string { return strings.Repeat(string(fill), 4000) }
	entrySize := len("s") + len("call_a") + 4000 + len("gemini")
	store := newSessionMemo("test", 16, 2*entrySize)
	now, ttl := time.Unix(1_700_000_000, 0), 30*time.Minute
	key := func(id string) sessionMemoKey { return sessionMemoKey{scope: "s", id: id} }
	store.put(key("call_a"), signed('a'), "gemini", ttl, now)
	store.put(key("call_b"), signed('b'), "gemini", ttl, now)
	store.put(key("call_b"), signed('c'), "gemini", ttl, now)
	require.Equal(t, 2*entrySize, store.bytes)
	_, ok := store.get(key("call_a"), ttl, now)
	require.True(t, ok, "both ids fit")

	store.put(key("call_c"), signed('c'), "gemini", ttl, now)
	_, ok = store.get(key("call_b"), ttl, now)
	require.False(t, ok, "the least recently used id goes first")
	_, ok = store.get(key("call_a"), ttl, now)
	require.True(t, ok)
	require.Equal(t, 2*entrySize, store.bytes)
}

func TestToolCallIDsLiveAsLongAsProtectionIdleTimeout(t *testing.T) {
	router := &OpenAIRouter{Config: routerLearningProtectionOnlyTestConfig("conversation")}
	idle := 1800
	router.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds = &idle
	require.Equal(t, 30*time.Minute, router.sessionMemoTTL())
	never := 0
	router.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds = &never
	require.Equal(t, sessionMemoTTLWithoutIdleTimeout, router.sessionMemoTTL())
	require.Equal(t, 300*time.Second, (&OpenAIRouter{}).sessionMemoTTL())
}

// A reply whose ids clients keep as they are is not re-encoded: a client of
// the backend's format still receives the provider's bytes.
func TestAReplyWithShortToolCallIDsKeepsItsBytes(t *testing.T) {
	resetToolCallIDsForTesting()
	t.Cleanup(resetToolCallIDsForTesting)
	ctx := toolCallIDContext(t, llmprotocol.OpenAIChatV1)
	response := (&OpenAIRouter{}).handleNonStreamingResponseBody(gatewayChatReply("call_1"), ctx, 0, false)
	require.Empty(t, response.GetResponseBody().GetResponse().GetBodyMutation().GetBody())
	require.Equal(t, "call_1", ctx.SemanticResponse.Output[0].Content[0].ToolCall.ID)
}
