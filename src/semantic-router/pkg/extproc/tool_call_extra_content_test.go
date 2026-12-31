package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// geminiThoughtSignature has the shape of a thought signature, base64 with
// "+", "/" and "=". It is a fixed pattern, not a real one.
const (
	geminiThoughtSignature = "EqQBCqEBAVjVB3s7+Asl1GDnPwrtAZKNkri8rDTEdh/BeM+3xN2RhgTWFOXS=="
	geminiExtraContent     = `{"google":{"thought_signature":"` + geminiThoughtSignature + `"}}`
	geminiSignedCallID     = "call_5051723961708335007"
	geminiUnsignedCallID   = "call_5051723961708331786"
)

// Gemini signs the first call of a parallel turn only.
func geminiToolCalls(signedID string) string {
	return `[{"index":0,"extra_content":` + geminiExtraContent + `,"id":"` + signedID + `","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\"}"}},` +
		`{"index":1,"id":"` + geminiUnsignedCallID + `","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Tokyo\"}"}}]`
}

func geminiToolReply(signedID string, streamed bool) []byte {
	const usage = `"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}`
	if !streamed {
		return []byte(`{"id":"g1","object":"chat.completion","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":` +
			geminiToolCalls(signedID) + `}}],` + usage + `}`)
	}
	chunk := func(delta, finish string) string {
		return `data: {"id":"g1","object":"chat.completion.chunk","created":1,"model":"gemini-3.8-flash","choices":[{"index":0,"delta":` + delta + `,"finish_reason":` + finish + `}]}` + "\n\n"
	}
	var body strings.Builder
	for _, call := range gjson.Parse(geminiToolCalls(signedID)).Array() {
		body.WriteString(chunk(`{"role":"assistant","tool_calls":[`+call.Raw+`]}`, "null"))
	}
	body.WriteString(chunk(`{}`, `"tool_calls"`) + "data: [DONE]\n\n")
	return []byte(body.String())
}

// extraContentRouter serves one model per backend kind a history can move to.
func extraContentRouter() *OpenAIRouter {
	cfg := &config.RouterConfig{BackendModels: config.BackendModels{
		DefaultModel: "gemini",
		ModelConfig:  map[string]config.ModelParams{}, ProviderProfiles: map[string]config.ProviderProfile{},
	}}
	for port, backend := range []struct{ model, provider, format string }{
		{"gemini", "gemini", config.APIFormatOpenAI},
		{"vertex", "vertex-ai", config.APIFormatOpenAI},
		{"gateway", "openai-compatible", config.APIFormatOpenAI},
		{"gpt", "openai", config.APIFormatOpenAI},
		{"qwen", "vllm", config.APIFormatOpenAI},
		{"claude", "anthropic", config.APIFormatAnthropic},
		{"gpt-responses", "openai", config.APIFormatResponses},
	} {
		cfg.ModelConfig[backend.model] = config.ModelParams{
			PreferredEndpoints: []string{backend.model}, APIFormat: backend.format,
			ThoughtSignatures: backend.model == "gemini" || backend.model == "vertex",
		}
		cfg.VLLMEndpoints = append(cfg.VLLMEndpoints, config.VLLMEndpoint{
			Name: backend.model, Address: "127.0.0.1", Port: 8001 + port, ProviderProfileName: backend.model,
		})
		cfg.ProviderProfiles[backend.model] = config.ProviderProfile{Type: backend.provider, BaseURL: fmt.Sprintf("http://127.0.0.1:%d/v1", 8001+port)}
	}
	return &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg)}
}

func extraContentContext(t *testing.T, client llmprotocol.WireFormat, model string) *RequestContext {
	t.Helper()
	ctx := toolCallIDContext(t, client)
	ctx.SessionID, ctx.RequestModel, ctx.VSRSelectedModel = t.Name(), model, model
	return ctx
}

// extraContentReply runs the reply of model through the Router and returns
// what the client receives.
func extraContentReply(t *testing.T, router *OpenAIRouter, client llmprotocol.WireFormat, model, signedID string, streamed bool) string {
	t.Helper()
	ctx, body := extraContentContext(t, client, model), geminiToolReply(signedID, streamed)
	mutated := func() []byte {
		if streamed {
			return router.handleSemanticStreamingResponseBody(body, true, ctx).GetResponseBody().GetResponse().GetBodyMutation().GetBody()
		}
		return router.handleNonStreamingResponseBody(body, ctx, 0, false).GetResponseBody().GetResponse().GetBodyMutation().GetBody()
	}()
	if len(mutated) == 0 {
		return string(body)
	}
	return string(mutated)
}

// receivedChatCalls are the tool calls a Chat client assembles from a reply,
// as the openai SDK does from a stream.
func receivedChatCalls(t *testing.T, body string, streamed bool) string {
	t.Helper()
	if !streamed {
		return gjson.Get(body, "choices.0.message.tool_calls").Raw
	}
	var calls []string
	for _, line := range strings.Split(body, "\n") {
		if data, ok := strings.CutPrefix(line, "data: "); ok {
			for _, call := range gjson.Get(data, "choices.0.delta.tool_calls").Array() {
				calls = append(calls, call.Raw)
			}
		}
	}
	return "[" + strings.Join(calls, ",") + "]"
}

func chatFollowUp(calls string) []byte {
	var results strings.Builder
	for _, call := range gjson.Parse(calls).Array() {
		results.WriteString(`,{"role":"tool","tool_call_id":"` + call.Get("id").String() + `","content":"sunny"}`)
	}
	return []byte(`{"model":"vllm-sr/auto","tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],"messages":[` +
		`{"role":"user","content":"Weather in Paris and Tokyo?"},{"role":"assistant","content":null,"tool_calls":` + calls + `}` + results.String() + `]}`)
}

func withoutExtraContent(t *testing.T, calls string) string {
	t.Helper()
	var decoded []map[string]any
	require.NoError(t, json.Unmarshal([]byte(calls), &decoded))
	for _, call := range decoded {
		delete(call, "extra_content")
	}
	encoded, err := json.Marshal(decoded)
	require.NoError(t, err)
	return string(encoded)
}

func dispatchExtraContent(t *testing.T, router *OpenAIRouter, client llmprotocol.WireFormat, body []byte, model string) (string, *RequestContext) {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(client, body)
	require.NoError(t, err)
	request.Sampling.MaxOutputTokens = llmprotocol.Int64(256)
	ctx := extraContentContext(t, client, model)
	ctx.SemanticRequest, ctx.ProtocolEnvelope = &request, envelope
	switch router.Config.ModelConfig[model].APIFormat {
	case config.APIFormatAnthropic:
		ctx.TargetFormat = llmprotocol.AnthropicMessagesV1
	case config.APIFormatResponses:
		ctx.TargetFormat = llmprotocol.OpenAIResponsesV1
	}
	dispatched, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	return string(dispatched), ctx
}

// requireGeminiAccepts checks what the Gemini API does: the signature is back
// on the call it came with, and only there.
func requireGeminiAccepts(t *testing.T, dispatched string) {
	t.Helper()
	calls := gjson.Get(dispatched, `messages.#(role=="assistant").tool_calls`)
	require.Len(t, calls.Array(), 2, dispatched)
	require.JSONEq(t, geminiExtraContent, cmpRaw(calls.Get("0.extra_content")), dispatched)
	require.False(t, calls.Get("1.extra_content").Exists(), dispatched)
}

func cmpRaw(value gjson.Result) string {
	if !value.Exists() {
		return "null"
	}
	return value.Raw
}

func forBufferedAndStreamed(t *testing.T, test func(t *testing.T, streamed bool)) {
	t.Run("buffered", func(t *testing.T) { test(t, false) })
	t.Run("streamed", func(t *testing.T) { test(t, true) })
}

// A Chat client receives extra_content on the call that carries it and Gemini
// gets it back unchanged, whether the client keeps the field, drops it, or
// keeps an empty object that came before it.
func TestChatToolCallExtraContentReturnsToGemini(t *testing.T) {
	for _, id := range []string{geminiSignedCallID, gatewaySignedToolCallID} {
		for _, keeps := range []string{geminiExtraContent, "", `{"google":{}}`} {
			t.Run(fmt.Sprintf("id=%d/clientKeeps=%s", len(id), keeps), func(t *testing.T) {
				forBufferedAndStreamed(t, func(t *testing.T, streamed bool) {
					router := extraContentRouter()
					calls := receivedChatCalls(t, extraContentReply(t, router, llmprotocol.OpenAIChatV1, "gemini", id, streamed), streamed)
					require.JSONEq(t, geminiExtraContent, cmpRaw(gjson.Get(calls, "0.extra_content")), calls)
					require.False(t, gjson.Get(calls, "1.extra_content").Exists(), calls)
					switch keeps {
					case "":
						calls = withoutExtraContent(t, calls)
					case geminiExtraContent:
					default:
						kept, err := sjson.SetRaw(calls, "0.extra_content", keeps)
						require.NoError(t, err)
						calls = kept
					}
					dispatched, ctx := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(calls), "gemini")
					requireGeminiAccepts(t, dispatched)
					require.Empty(t, ctx.ProtocolDiagnostics)
				})
			})
		}
	}
}

func TestSemanticStreamRecordsFinalSignatures(t *testing.T) {
	for _, mode := range []string{"replaced", "decoded replacement", "ordinary", "aborted"} {
		t.Run(mode, func(t *testing.T) {
			router := extraContentRouter()
			ctx := extraContentContext(t, llmprotocol.OpenAIChatV1, "gemini")
			original := &semanticStreamItem{
				role: llmprotocol.RoleAssistant, completed: true,
				reasoningParts: map[int]*llmprotocol.Content{0: {Kind: llmprotocol.ContentReasoning, Signature: "original-reasoning"}},
			}
			ctx.SemanticStreamState = &semanticResponseStreamState{
				terminal: true, stop: llmprotocol.StopContentFilter,
				items: map[int]*semanticStreamItem{0: original}, order: []int{0},
			}
			call := &llmprotocol.ToolCall{ID: geminiSignedCallID, Name: "weather", Arguments: `{}`, ExtraContent: json.RawMessage(geminiExtraContent)}
			replacement := &llmprotocol.Response{StopReason: llmprotocol.StopToolCall, Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{
				{Kind: llmprotocol.ContentReasoning, Signature: "replacement-reasoning"},
				{Kind: llmprotocol.ContentToolCall, ToolCall: call},
			}}}}
			scope := sessionMemoScope(ctx)
			replace := func(*llmprotocol.Response) *llmprotocol.Response {
				if mode == "decoded replacement" {
					body := strings.Replace(string(geminiToolReply(call.ID, false)), `"content":null`,
						`"content":null,"reasoning_details":[{"type":"reasoning.text","text":"Checking","signature":"replacement-reasoning","id":"r1","format":"anthropic-claude-v1","index":0}]`, 1)
					decoded, err := router.decodeClientResponse([]byte(body), ctx)
					require.NoError(t, err)
					now := time.Now()
					_, found := routerToolCallExtraContent.peekLocal(sessionMemoKey{scope: scope, id: issuedShortToolCallID(call.ID)}, now)
					require.False(t, found, "decoding a replacement must defer recording until settlement")
					_, found = routerReasoningSigners.peekLocal(sessionMemoKey{scope: scope, id: reasoningSignatureKey("replacement-reasoning")}, now)
					require.False(t, found, "decoding a replacement must defer recording until settlement")
					return decoded
				}
				ctx.SemanticResponse = replacement
				return replacement
			}
			wantSignature := "replacement-reasoning"
			if mode == "ordinary" || mode == "aborted" {
				original.toolCall = call
				ctx.SemanticStreamState.stop = llmprotocol.StopToolCall
				wantSignature = "original-reasoning"
				if mode == "ordinary" {
					replace = nil
				} else {
					ctx.StreamingAborted = true
				}
			}

			answer := router.completeSemanticStreamWith(ctx, nil, replace)
			require.NotNil(t, answer)
			require.Same(t, ctx.SemanticResponse, answer)
			require.Equal(t, mode == "aborted", ctx.StreamingAborted)
			now := time.Now()
			callKey := sessionMemoKey{scope: scope, id: issuedShortToolCallID(call.ID)}
			signerKey := sessionMemoKey{scope: scope, id: reasoningSignatureKey(wantSignature)}
			extra, found := routerToolCallExtraContent.peekLocal(callKey, now)
			require.True(t, found, "the final call must be remembered")
			require.JSONEq(t, geminiExtraContent, extra.value)
			require.Equal(t, "gemini", extra.model)
			signer, found := routerReasoningSigners.peekLocal(signerKey, now)
			require.True(t, found, "the final reasoning must be remembered")
			require.Equal(t, "gemini", signer.model)
			discarded := "replacement-reasoning"
			if mode == "replaced" || mode == "decoded replacement" {
				discarded = "original-reasoning"
			}
			_, found = routerReasoningSigners.peekLocal(sessionMemoKey{scope: scope, id: reasoningSignatureKey(discarded)}, now)
			require.False(t, found, "discarded reasoning must not be remembered")

			require.Nil(t, router.completeSemanticStreamWith(ctx, nil, replace))
			again, found := routerToolCallExtraContent.peekLocal(callKey, time.Now())
			require.True(t, found)
			require.Equal(t, extra, again)
			again, found = routerReasoningSigners.peekLocal(signerKey, time.Now())
			require.True(t, found)
			require.Equal(t, signer, again)

			calls := withoutExtraContent(t, geminiToolCalls(call.ID))
			dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(calls), "gemini")
			requireGeminiAccepts(t, dispatched)
		})
	}
}

// Responses and Messages have no such field: the Router keeps it for them.
func TestToolCallExtraContentReturnsToGeminiForOtherClients(t *testing.T) {
	results := `{"city":"Paris"}`
	for client, ids := range map[llmprotocol.WireFormat]string{
		llmprotocol.OpenAIResponsesV1: "call_id", llmprotocol.AnthropicMessagesV1: "id",
	} {
		t.Run(string(client), func(t *testing.T) {
			forBufferedAndStreamed(t, func(t *testing.T, streamed bool) {
				router := extraContentRouter()
				body := extraContentReply(t, router, client, "gemini", geminiSignedCallID, streamed)
				require.NotContains(t, body, geminiThoughtSignature)
				var held []string
				for _, part := range strings.Split(body, `"`+ids+`":"`)[1:] {
					id, _, _ := strings.Cut(part, `"`)
					if (strings.HasPrefix(id, "call_") || strings.HasPrefix(id, "toolu_")) && !strings.Contains(strings.Join(held, " "), id) {
						held = append(held, id)
					}
				}
				require.Len(t, held, 2, body)
				var followUp string
				if client == llmprotocol.AnthropicMessagesV1 {
					followUp = fmt.Sprintf(`{"model":"auto","max_tokens":256,"tools":[{"name":"weather","input_schema":{"type":"object"}}],"messages":[
						{"role":"user","content":"Weather?"},
						{"role":"assistant","content":[{"type":"tool_use","id":%q,"name":"weather","input":%s},{"type":"tool_use","id":%q,"name":"weather","input":{}}]},
						{"role":"user","content":[{"type":"tool_result","tool_use_id":%q,"content":"sunny"},{"type":"tool_result","tool_use_id":%q,"content":"rain"}]}]}`,
						held[0], results, held[1], held[0], held[1])
				} else {
					followUp = fmt.Sprintf(`{"model":"auto","store":false,"tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}],"input":[
						{"type":"message","role":"user","content":[{"type":"input_text","text":"Weather?"}]},
						{"type":"function_call","call_id":%q,"name":"weather","arguments":"{}"},{"type":"function_call","call_id":%q,"name":"weather","arguments":"{}"},
						{"type":"function_call_output","call_id":%q,"output":"sunny"},{"type":"function_call_output","call_id":%q,"output":"rain"}]}`,
						held[0], held[1], held[0], held[1])
				}
				dispatched, _ := dispatchExtraContent(t, router, client, []byte(followUp), "gemini")
				requireGeminiAccepts(t, dispatched)
			})
		})
	}
}

// A backend that never gave extra_content may refuse it, so a history that
// moves to one goes without it, reported once, and Gemini still gets it when
// the history moves back.
func TestToolCallExtraContentStaysOutOfOtherBackends(t *testing.T) {
	router := extraContentRouter()
	calls := receivedChatCalls(t, extraContentReply(t, router, llmprotocol.OpenAIChatV1, "gemini", geminiSignedCallID, false), false)
	for _, model := range []string{"gateway", "gpt", "qwen", "claude", "gpt-responses"} {
		dispatched, ctx := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(calls), model)
		require.Contains(t, dispatched, "Paris", model)
		require.NotContains(t, dispatched, "extra_content", model)
		require.NotContains(t, dispatched, geminiThoughtSignature, model)
		dropped := 0
		for _, diagnostic := range ctx.ProtocolDiagnostics {
			require.NotContains(t, fmt.Sprintf("%+v", diagnostic), geminiThoughtSignature)
			if diagnostic.Field == "tool_calls.extra_content" {
				dropped++
			}
		}
		require.Equal(t, 1, dropped, model)
		require.JSONEq(t, geminiExtraContent, gjson.Get(calls, "0.extra_content").Raw)

		dispatched, _ = dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(withoutExtraContent(t, calls)), model)
		require.NotContains(t, dispatched, "extra_content", model)
	}
	for _, model := range []string{"gemini", "vertex"} {
		dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(calls), model)
		requireGeminiAccepts(t, dispatched)
	}
}

// Gemini behind a gateway of another provider type gets back what it gave.
func TestToolCallExtraContentReturnsToTheGatewayThatGaveIt(t *testing.T) {
	router := extraContentRouter()
	calls := receivedChatCalls(t, extraContentReply(t, router, llmprotocol.OpenAIChatV1, "gateway", geminiSignedCallID, false), false)
	for _, held := range []string{calls, withoutExtraContent(t, calls)} {
		dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(held), "gateway")
		requireGeminiAccepts(t, dispatched)
		dispatched, _ = dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(held), "gpt")
		require.NotContains(t, dispatched, "extra_content")
	}
}

// A conversation left overnight goes on at another Router: the shared state
// store still has the object the client dropped.
func TestToolCallExtraContentOutlastsTheIdleTimeout(t *testing.T) {
	server := publishSharedMemoStore(t)
	forget := func() {
		routerToolCallExtraContent = newSessionMemo("tool-call-extra-content", sessionMemoLimit, sessionMemoBytes)
	}
	t.Cleanup(forget)
	router := extraContentRouter()
	calls := receivedChatCalls(t, extraContentReply(t, router, llmprotocol.OpenAIChatV1, "gemini", geminiSignedCallID, false), false)
	require.Eventually(t, func() bool {
		return strings.Contains(strings.Join(server.Keys(), " "), "tool-call-extra-content")
	}, time.Second, time.Millisecond)

	server.FastForward(23 * time.Hour)
	forget()
	dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(withoutExtraContent(t, calls)), "gemini")
	requireGeminiAccepts(t, dispatched)
}

// A long tool loop at a model that knows no extra_content does not ask the
// shared state store for each call of its history in every request.
func TestToolCallExtraContentAsksTheStoreForACallOnce(t *testing.T) {
	server := publishSharedMemoStore(t)
	router := extraContentRouter()
	history := strings.TrimSuffix(string(chatFollowUp(withoutExtraContent(t, geminiToolCalls("call_of_another_model")))), "]}") +
		`,{"role":"assistant","content":"Sunny in both."},{"role":"user","content":"Thanks. And Rome?"}]}`
	dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, []byte(history), "gpt")
	asked := server.CommandCount()
	dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, []byte(history), "gpt")
	require.Equal(t, asked, server.CommandCount())
}

// The field is provider state, not part of the conversation: the cache
// identity, what the cache and Replay store of the request, and the size
// compression measures are those of the same request without it. A fallback
// candidate still needs it.
func TestToolCallExtraContentIsNoPartOfTheConversation(t *testing.T) {
	calls := geminiToolCalls(geminiSignedCallID)
	decode := func(calls string) *llmprotocol.Request {
		request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIChatV1, chatFollowUp(calls))
		require.NoError(t, err)
		return &request
	}
	signed, plain := decode(calls), decode(withoutExtraContent(t, calls))
	measure := func(request *llmprotocol.Request) (cache.RequestIdentity, string, int, int) {
		identity, err := cache.BuildSemanticRequestIdentity(*request)
		require.NoError(t, err)
		stored, err := cache.MarshalSemanticRequest(*request)
		require.NoError(t, err)
		tokens, _ := contextcompression.HeuristicTokenCounter{}.CountRequest("gemini", &contextcompression.RequestIR{Semantic: request})
		return identity, string(stored), tokens, estimateCountTokens(request)
	}
	signedIdentity, signedStored, signedTokens, signedEstimate := measure(signed)
	plainIdentity, plainStored, plainTokens, plainEstimate := measure(plain)
	require.Equal(t, plainIdentity, signedIdentity)
	require.Equal(t, plainStored, signedStored)
	require.Equal(t, plainTokens, signedTokens)
	require.Equal(t, plainEstimate, signedEstimate)

	snapshot, err := cloneSemanticRequestForReplay(signed)
	require.NoError(t, err)
	ctx := extraContentContext(t, llmprotocol.OpenAIChatV1, "gemini")
	ctx.SemanticRequest = snapshot
	dispatched, err := extraContentRouter().encodeDispatchRequest(ctx)
	require.NoError(t, err)
	requireGeminiAccepts(t, string(dispatched))
}

// A fallback candidate receives the signature the failed model did not, and
// the signature of its own reply is remembered.
func TestToolCallExtraContentSurvivesAFallback(t *testing.T) {
	forBufferedAndStreamed(t, func(t *testing.T, streamed bool) {
		router := extraContentRouter()
		policy := fallback.DefaultEnabledPolicy()
		router.FallbackOrchestrator = fallback.NewOrchestrator(policy, fallback.NewBackendCircuitBreaker(policy.CircuitBreaker))
		request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(
			llmprotocol.OpenAIChatV1, chatFollowUp(geminiToolCalls("call_earlier")))
		require.NoError(t, err)
		request.Stream = streamed
		ctx := extraContentContext(t, llmprotocol.OpenAIChatV1, "gpt")
		ctx.RequestID, ctx.SemanticRequest, ctx.ProtocolEnvelope = "req-fallback", &request, envelope
		ctx.VSREligibleModelRefs = []config.ModelRef{{Model: "gpt"}, {Model: "gemini"}}
		ctx.UpstreamStatusCode, ctx.ExpectStreamingResponse = http.StatusServiceUnavailable, streamed
		router.fallbackCaller = func(_ context.Context, model string, body []byte, _ map[string]string) ([]byte, int, error) {
			require.Equal(t, "gemini", model)
			requireGeminiAccepts(t, string(body))
			return geminiToolReply(geminiSignedCallID, false), http.StatusOK, nil
		}
		reply := router.handleUpstreamTransportError([]byte(`{"error":{"message":"unavailable","type":"server_error"}}`), ctx).GetImmediateResponse()
		require.Equal(t, http.StatusOK, int(reply.GetStatus().GetCode()), string(reply.GetBody()))
		calls := receivedChatCalls(t, string(reply.GetBody()), streamed)
		require.JSONEq(t, geminiExtraContent, cmpRaw(gjson.Get(calls, "0.extra_content")), string(reply.GetBody()))

		dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(withoutExtraContent(t, calls)), "gemini")
		requireGeminiAccepts(t, dispatched)
	})
}

// A cached answer carries the signature to a session that never spoke to
// Gemini, and that session can continue.
func TestToolCallExtraContentComesWithACacheHit(t *testing.T) {
	forBufferedAndStreamed(t, func(t *testing.T, streamed bool) {
		router := extraContentRouter()
		miss := extraContentContext(t, llmprotocol.OpenAIChatV1, "gemini")
		miss.SessionID = "another session"
		body := geminiToolReply(geminiSignedCallID, false)
		response, err := router.decodeClientResponse(body, miss)
		require.NoError(t, err)
		cached := router.cacheableClientResponse(body, false, *response, miss)

		hit := extraContentContext(t, llmprotocol.OpenAIChatV1, "gemini")
		hit.CacheSelectedModel, hit.ExpectStreamingResponse = "gemini", streamed
		reply := string(router.createCacheHitResponse(hit, cached).GetImmediateResponse().GetBody())
		calls := receivedChatCalls(t, reply, streamed)
		require.JSONEq(t, geminiExtraContent, cmpRaw(gjson.Get(calls, "0.extra_content")), reply)
		dispatched, _ := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, chatFollowUp(withoutExtraContent(t, calls)), "gemini")
		requireGeminiAccepts(t, dispatched)
	})
}

// A Responses or Messages reply has no field for the signature, so a cached
// one would give another session a call that Gemini refuses.
func TestSignedToolCallIsCachedForChatOnly(t *testing.T) {
	unsigned := func(body []byte) []byte {
		return []byte(strings.ReplaceAll(string(body), `"extra_content":`+geminiExtraContent+`,`, ""))
	}
	for _, client := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		for _, signed := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s signed=%v", client, signed), func(t *testing.T) {
				forBufferedAndStreamed(t, func(t *testing.T, streamed bool) {
					mockCache, router, decision := statusCacheRouter()
					ctx := withSelectedDecision(extraContentContext(t, client, "gemini"), decision)
					ctx.RequestID, ctx.RequestQuery, ctx.UpstreamStatusCode = "req-signed", "weather", http.StatusOK
					ctx.SemanticRequest, ctx.TargetFormat = testNeutralRequest("gemini", "weather"), llmprotocol.OpenAIChatV1
					body := geminiToolReply(geminiSignedCallID, streamed)
					if !signed {
						body = unsigned(body)
					}
					if streamed {
						ctx.ExpectStreamingResponse = true
						require.NoError(t, router.ensureSemanticResponseStream(ctx))
						router.handleSemanticStreamingResponseBody(body, true, ctx)
					} else {
						router.handleNonStreamingResponseBody(body, ctx, 0, false)
					}
					require.Equal(t, !signed || client == llmprotocol.OpenAIChatV1, mockCache.addEntryCalled)
				})
			})
		}
	}
}

// Each shadow gets the history its own provider accepts.
func TestToolCallExtraContentFollowsTheShadowsProvider(t *testing.T) {
	router := extraContentRouter()
	engine := protocolcodec.NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIChatV1, chatFollowUp(geminiToolCalls(geminiSignedCallID)))
	require.NoError(t, err)
	ctx := extraContentContext(t, llmprotocol.OpenAIChatV1, "gpt")
	ctx.ProtocolEnvelope = envelope
	encode := router.shadowRequestEncoder(ctx, &providerDispatch{}, engine)
	for model, gemini := range map[string]bool{"gemini": true, "qwen": false} {
		profile := router.Config.ProviderProfiles[model]
		body, err := encode(request, &shadowTarget{logicalModel: model, upstreamModel: model, profile: &profile, format: llmprotocol.OpenAIChatV1})
		require.NoError(t, err)
		if gemini {
			requireGeminiAccepts(t, string(body))
		} else {
			require.NotContains(t, string(body), "extra_content")
		}
	}
}

// A history no signature belongs to reaches a Chat backend with the bytes
// the client sent, and any other without the field.
func TestToolCallsWithoutExtraContentKeepTheirBytes(t *testing.T) {
	router := extraContentRouter()
	body := chatFollowUp(withoutExtraContent(t, geminiToolCalls(geminiSignedCallID)))
	for model := range router.Config.ModelConfig {
		dispatched, ctx := dispatchExtraContent(t, router, llmprotocol.OpenAIChatV1, body, model)
		require.Empty(t, ctx.ProtocolDiagnostics, model)
		if ctx.TargetFormat == "" || ctx.TargetFormat == llmprotocol.OpenAIChatV1 {
			require.Equal(t, string(body), dispatched, model)
		} else {
			require.NotContains(t, dispatched, "extra_content", model)
		}
	}
}

func TestToolCallExtraContentFollowsPreviousResponseWithoutSessionHeader(t *testing.T) {
	router := extraContentRouter()
	router.ResponseAPIFilter = NewResponseAPIFilter(NewMockResponseStore())
	turn := func(id string) *RequestContext {
		return &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, RequestID: id, TraceContext: t.Context()}
	}
	first := turn("turn-1")
	dispatchTestTurn(t, router, "gemini", first, `{"model":"gemini","input":"Weather?"}`)
	reply := router.handleNonStreamingResponseBody(geminiToolReply(geminiSignedCallID, false), first, 0, false)
	require.Nil(t, reply.GetImmediateResponse())
	body := fmt.Sprintf(`{"model":"gemini","previous_response_id":%q,"input":[
		{"type":"function_call_output","call_id":%q,"output":"sunny"},
		{"type":"function_call_output","call_id":%q,"output":"rain"}]}`,
		first.ResponseObjectState.GeneratedResponseID, geminiSignedCallID, geminiUnsignedCallID)
	requireGeminiAccepts(t, string(dispatchTestTurn(t, router, "gemini", turn("turn-2"), body)))
}

func TestUnsignedToolCallsSkipSharedExtraContentLookup(t *testing.T) {
	server := publishSharedMemoStore(t)
	router := extraContentRouter()
	ctx := extraContentContext(t, llmprotocol.OpenAIChatV1, "gpt")
	body := chatFollowUp(withoutExtraContent(t, geminiToolCalls(geminiSignedCallID)))
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(ctx.SourceFormat, body)
	require.NoError(t, err)
	before := server.CommandCount()
	router.projectToolCallExtraContent(ctx, request, "gpt", llmprotocol.OpenAIChatV1)
	require.Equal(t, before, server.CommandCount())
}
