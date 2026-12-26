package extproc

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// The reported deployment: an entrypoint whose decision mixes a 135,168-token
// model, listed first, with a 1,048,576-token one. The models name no
// tokenizer, so the Router counts with the proxy tokenizer and its band.
const mixedContextTierConfig = `version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: kimi}
  models:
    - name: kimi
      context_window_size: 135168
      backend_refs: [{name: kimi, endpoint: "%s", protocol: http, provider: vllm}]
    - name: deepseek
      context_window_size: 1048576
      backend_refs: [{name: deepseek, endpoint: "%s", protocol: http, provider: vllm}]
recipes:
  - name: default
    decisions:
      - name: system2
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: kimi}, {model: deepseek}]
        algorithm: {type: static}
entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}]
`

const (
	reportedInputTokens  = 17_916
	reportedOutputTokens = 128_000
	kimiWindow           = 135_168
)

type mixedTierGateway struct {
	handler        http.Handler
	kimi, deepseek *umbrellaBackend

	mu sync.Mutex
	// beforeDeepseek, when set, runs before the 1M backend answers a call.
	beforeDeepseek func()
}

func newMixedTierGateway(t *testing.T, adapter func(*OpenAIRouter) routing.Engine, customize func(string) string) *mixedTierGateway {
	t.Helper()
	g := &mixedTierGateway{}
	kimi, kimiServer := newUmbrellaBackend(t, llmprotocol.OpenAIChatV1)
	deepseek := &umbrellaBackend{t: t, format: llmprotocol.OpenAIChatV1}
	deepseekServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		g.mu.Lock()
		before := g.beforeDeepseek
		g.mu.Unlock()
		if before != nil {
			before()
		}
		deepseek.ServeHTTP(w, r)
	}))
	t.Cleanup(deepseekServer.Close)
	document := fmt.Sprintf(mixedContextTierConfig,
		strings.TrimPrefix(kimiServer.URL, "http://"), strings.TrimPrefix(deepseekServer.URL, "http://"))
	if customize != nil {
		document = customize(document)
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	router := newParityRouter(t, cfg)
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	handler, err := gateway.NewHandler(gateway.Options{Listener: "public", Serving: gateway.Static(gateway.Serving{
		Engine: adapter(router), Upstream: pools, TrustIdentity: gateway.IdentityTrust{Headers: true},
	})})
	require.NoError(t, err)
	g.handler, g.kimi, g.deepseek = handler, kimi, deepseek
	return g
}

func (g *mixedTierGateway) holdDeepseek(before func()) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.beforeDeepseek = before
}

func (g *mixedTierGateway) post(path, body string, headers map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for name, value := range headers {
		req.Header.Set(name, value)
	}
	recorder := httptest.NewRecorder()
	g.handler.ServeHTTP(recorder, req)
	return recorder
}

// served is the one model that answered since the last call, or "" when no
// backend was called.
func (g *mixedTierGateway) served(t *testing.T) string {
	t.Helper()
	kimi, deepseek := g.kimi.ownCalls(), g.deepseek.ownCalls()
	require.LessOrEqual(t, len(kimi)+len(deepseek), 1, "one backend call per request")
	switch {
	case len(kimi) == 1:
		return "kimi"
	case len(deepseek) == 1:
		return "deepseek"
	}
	return ""
}

// agentWire is one client protocol of a coding-agent turn: its path, and a
// body with the agent's prompt, its output limit and, in a tool loop, the
// tool call and result the turn continues from.
type agentWire struct {
	name   string
	path   string
	format llmprotocol.WireFormat
	body   func(prompt string, limit string, toolLoop bool) string
}

var agentWires = []agentWire{
	{"chat", "/v1/chat/completions", llmprotocol.OpenAIChatV1, func(prompt, limit string, toolLoop bool) string {
		messages := fmt.Sprintf(`[{"role":"user","content":%q}]`, prompt)
		tools := ""
		if toolLoop {
			messages = fmt.Sprintf(`[{"role":"user","content":%q},`+
				`{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"main.go\"}"}}]},`+
				`{"role":"tool","tool_call_id":"call_1","content":"package main"}]`, prompt)
			tools = `,"tools":[{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]`
		}
		return fmt.Sprintf(`{"model":"vllm-sr/auto"%s%s,"messages":%s}`, limit, tools, messages)
	}},
	{"responses", "/v1/responses", llmprotocol.OpenAIResponsesV1, func(prompt, limit string, toolLoop bool) string {
		input := fmt.Sprintf(`[{"role":"user","content":%q}]`, prompt)
		tools := ""
		if toolLoop {
			input = fmt.Sprintf(`[{"role":"user","content":%q},`+
				`{"type":"function_call","call_id":"call_1","name":"read_file","arguments":"{\"path\":\"main.go\"}"},`+
				`{"type":"function_call_output","call_id":"call_1","output":"package main"}]`, prompt)
			tools = `,"tools":[{"type":"function","name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}]`
		}
		return fmt.Sprintf(`{"model":"vllm-sr/auto"%s%s,"input":%s}`, strings.Replace(limit, "max_tokens", "max_output_tokens", 1), tools, input)
	}},
	{"messages", "/v1/messages", llmprotocol.AnthropicMessagesV1, func(prompt, limit string, toolLoop bool) string {
		messages := fmt.Sprintf(`[{"role":"user","content":%q}]`, prompt)
		tools := ""
		if toolLoop {
			messages = fmt.Sprintf(`[{"role":"user","content":%q},`+
				`{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"read_file","input":{"path":"main.go"}}]},`+
				`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"package main"}]}]`, prompt)
			tools = `,"tools":[{"name":"read_file","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}]`
		}
		return fmt.Sprintf(`{"model":"vllm-sr/auto"%s%s,"messages":%s}`, limit, tools, messages)
	}},
}

func outputLimit(tokens int) string {
	return fmt.Sprintf(`,"max_tokens":%d`, tokens)
}

// agentBody is wire's body whose prompt makes the Router count it, with the
// proxy tokenizer, at exactly tokens.
func agentBody(t *testing.T, wire agentWire, tokens int, limit string, toolLoop bool) string {
	t.Helper()
	return countedBody(t, wire, tokens, func(prompt string) string { return wire.body(prompt, limit, toolLoop) })
}

// countedBody is body of the text that makes the Router count it, with the
// proxy tokenizer, at exactly tokens: prose padded with " a", one token each.
func countedBody(t *testing.T, wire agentWire, tokens int, body func(text string) string) string {
	t.Helper()
	proxy, err := tokencount.Builtin(tokencount.O200kBase)
	require.NoError(t, err)
	engine := protocolcodec.NewBuiltinEngine()
	count := func(text string) int {
		request, _, _, decodeErr := engine.DecodeRequest(wire.format, []byte(body(text)))
		require.NoError(t, decodeErr)
		return countPromptTokens(proxy, &request)
	}
	framing := count(promptOfTokens(t, 100)) - 100
	text := promptOfTokens(t, tokens-framing)
	text += strings.Repeat(" a", tokens-count(text))
	require.Equal(t, tokens, count(text))
	return body(text)
}

// The reported request: 17,916 counted input tokens and a 128,000-token
// output limit, 145,916 tokens in all, in a decision whose first candidate
// has a 135,168-token window and whose second a 1,048,576-token one. The
// small window cannot hold the request, so it is never sent there: the 1M
// model serves it, in or out of a tool loop, on every client protocol and
// both routing adapters.
func TestOutputLimitKeepsRequestOffAWindowTooSmallForIt(t *testing.T) {
	for mode, adapter := range looperAdapters {
		for _, wire := range agentWires {
			for _, toolLoop := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/tool_loop=%t", mode, wire.name, toolLoop), func(t *testing.T) {
					g := newMixedTierGateway(t, adapter, nil)
					body := agentBody(t, wire, reportedInputTokens, outputLimit(reportedOutputTokens), toolLoop)
					resp := g.post(wire.path, body, nil)
					require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
					require.Equal(t, "deepseek", g.served(t))
				})
			}
		}
	}
}

// The limit the client sets is the limit the backend receives: the Router
// moves the request to a window that holds it rather than lowering it to the
// small one's. A request without a limit, or with one the small window holds,
// stays on the decision's first candidate; a decision's own request_params
// cap is applied as configured.
func TestOutputLimitIsSentAsTheClientSetIt(t *testing.T) {
	for _, tc := range []struct {
		name      string
		limit     string
		customize func(string) string
		served    string
		sent      *int64
	}{
		{"no limit", "", nil, "kimi", nil},
		{"a limit the small window holds", outputLimit(8_192), nil, "kimi", llmprotocol.Int64(8_192)},
		{"the reported limit", outputLimit(reportedOutputTokens), nil, "deepseek", llmprotocol.Int64(reportedOutputTokens)},
		{"a decision cap the small window holds", outputLimit(reportedOutputTokens), func(document string) string {
			return strings.Replace(document, "        algorithm: {type: static}\n", "        algorithm: {type: static}\n"+
				"        plugins:\n          - type: request_params\n            configuration: {max_tokens_limit: 8192}\n", 1)
		}, "kimi", llmprotocol.Int64(8_192)},
		{"an unknown small window", outputLimit(reportedOutputTokens), func(document string) string {
			return strings.Replace(document, "      context_window_size: 135168\n", "", 1)
		}, "kimi", llmprotocol.Int64(reportedOutputTokens)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := newMixedTierGateway(t, looperAdapters["sessions"], tc.customize)
			resp := g.post("/v1/chat/completions", agentBody(t, agentWires[0], reportedInputTokens, tc.limit, true), nil)
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			calls := map[string][]llmprotocol.Request{"kimi": g.kimi.ownCalls(), "deepseek": g.deepseek.ownCalls()}
			require.Len(t, calls[tc.served], 1)
			require.Equal(t, 1, len(calls["kimi"])+len(calls["deepseek"]))
			sent := calls[tc.served][0].Sampling.MaxOutputTokens
			if tc.sent == nil {
				require.Nil(t, sent)
				return
			}
			require.NotNil(t, sent)
			require.Equal(t, *tc.sent, *sent)
		})
	}
}

// When no candidate's window holds the output limit, the request is refused
// as before, naming the limit as sent, without a backend call: a limit the
// check refuses is not lowered, and no backend gets a request it must refuse.
// An overflowing limit is refused the same way, and so is the limit in a
// decision whose one candidate cannot hold it.
func TestOutputLimitNoWindowHoldsIsRefusedUnchanged(t *testing.T) {
	smallPool := func(document string) string {
		return strings.Replace(document, "context_window_size: 1048576", "context_window_size: 140000", 1)
	}
	singleCandidate := func(document string) string {
		return strings.Replace(document, "modelRefs: [{model: kimi}, {model: deepseek}]", "modelRefs: [{model: kimi}]", 1)
	}
	for _, tc := range []struct {
		name      string
		customize func(string) string
		limit     int64
	}{
		{"the reported limit", smallPool, reportedOutputTokens},
		{"the largest limit", smallPool, math.MaxInt64},
		{"a single candidate", singleCandidate, reportedOutputTokens},
	} {
		for _, toolLoop := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/tool_loop=%t", tc.name, toolLoop), func(t *testing.T) {
				g := newMixedTierGateway(t, looperAdapters["sessions"], tc.customize)
				body := agentBody(t, agentWires[0], reportedInputTokens, fmt.Sprintf(`,"max_tokens":%d`, tc.limit), toolLoop)
				resp := g.post("/v1/chat/completions", body, nil)
				require.Equal(t, http.StatusBadRequest, resp.Code, resp.Body.String())
				require.Contains(t, resp.Body.String(), "context_length_exceeded")
				if tc.limit == reportedOutputTokens {
					require.Contains(t, resp.Body.String(), "with 128000 reserved for output")
				}
				require.Empty(t, g.served(t))
			})
		}
	}
}

// A limit the client's protocol does not allow is refused at the codec,
// before routing, without a backend call. A zero limit reserves nothing: the
// request is routed on its prompt alone and the limit is sent as it came.
func TestOutputLimitOutsideTheProtocolIsNotRouted(t *testing.T) {
	g := newMixedTierGateway(t, looperAdapters["sessions"], nil)
	prompt := promptOfTokens(t, reportedInputTokens)
	for _, tc := range []struct {
		wire, limit, code string
	}{
		{"chat", `,"max_tokens":-1`, "invalid_chat_max_output_tokens"},
		{"responses", `,"max_output_tokens":15`, "invalid_responses_max_output_tokens"},
		{"messages", `,"max_tokens":-1`, "max output tokens cannot be negative"},
	} {
		t.Run(tc.wire+tc.limit, func(t *testing.T) {
			wire := agentWireNamed(t, tc.wire)
			resp := g.post(wire.path, wire.body(prompt, strings.Replace(tc.limit, "max_output_tokens", "max_tokens", 1), false), nil)
			require.Equal(t, http.StatusBadRequest, resp.Code, resp.Body.String())
			require.Contains(t, resp.Body.String(), tc.code)
			require.Empty(t, g.served(t))
		})
	}
	t.Run("zero", func(t *testing.T) {
		resp := g.post("/v1/chat/completions", agentWires[0].body(prompt, `,"max_tokens":0`, false), nil)
		require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
		calls := g.kimi.ownCalls()
		require.Len(t, calls, 1)
		require.Empty(t, g.deepseek.ownCalls())
		require.NotNil(t, calls[0].Sampling.MaxOutputTokens)
		require.Zero(t, *calls[0].Sampling.MaxOutputTokens)
	})
}

func agentWireNamed(t *testing.T, name string) agentWire {
	t.Helper()
	for _, wire := range agentWires {
		if wire.name == name {
			return wire
		}
	}
	t.Fatalf("no agent wire %q", name)
	return agentWire{}
}

// A request no candidate can serve fails as it did before the output limit
// was checked: a Responses request that lets the backend truncate its input
// needs conversation state, which neither Chat backend has, and the client
// is told so with a 400, not that no model was eligible.
func TestOutputLimitLeavesACapabilityRefusalAlone(t *testing.T) {
	wire := agentWireNamed(t, "responses")
	for _, toolLoop := range []bool{false, true} {
		t.Run(fmt.Sprintf("tool_loop=%t", toolLoop), func(t *testing.T) {
			g := newMixedTierGateway(t, looperAdapters["sessions"], nil)
			body := agentBody(t, wire, reportedInputTokens,
				fmt.Sprintf(`,"max_output_tokens":%d,"truncation":"auto"`, reportedOutputTokens), toolLoop)
			resp := g.post(wire.path, body, nil)
			require.Equal(t, http.StatusBadRequest, resp.Code, resp.Body.String())
			require.Contains(t, resp.Body.String(), "unsupported_capability")
			require.Contains(t, resp.Body.String(), "conversation_state")
			require.Empty(t, g.kimi.ownCalls())
			require.Empty(t, g.deepseek.ownCalls())
		})
	}
}

// With the decision's context compression set to truncate the current
// prompt, the window that holds the request as sent is still preferred: the
// 1M model receives the prompt whole, with the output limit as sent, instead
// of the small window receiving it truncated to fit beside the limit.
func TestOutputLimitPrefersAWindowThatNeedsNoTruncation(t *testing.T) {
	for _, toolLoop := range []bool{false, true} {
		t.Run(fmt.Sprintf("tool_loop=%t", toolLoop), func(t *testing.T) {
			g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
				document = strings.Replace(document, "      context_window_size: 135168\n", "      context_window_size: 135168\n      max_output_tokens: 131072\n", 1)
				document = strings.Replace(document, "      context_window_size: 1048576\n", "      context_window_size: 1048576\n      max_output_tokens: 131072\n", 1)
				return strings.Replace(document, "        algorithm: {type: static}\n", `        algorithm: {type: static}
        plugins:
          - type: context
            configuration:
              enabled: true
              compress:
                match: {recall: {method: bm25, top_k: 3}}
                targets: {current_user: {mode: truncate}}
`, 1)
			})
			body := agentBody(t, agentWires[0], reportedInputTokens, outputLimit(reportedOutputTokens), toolLoop)
			sent, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, []byte(body))
			require.NoError(t, err)
			resp := g.post("/v1/chat/completions", body, nil)
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			require.Empty(t, g.kimi.ownCalls())
			calls := g.deepseek.ownCalls()
			require.Len(t, calls, 1)
			require.EqualValues(t, reportedOutputTokens, *calls[0].Sampling.MaxOutputTokens)
			require.Equal(t, sent.Messages[0].Content[0].Text, calls[0].Messages[0].Content[0].Text, "the prompt arrives whole")
		})
	}
}

// withDebugTrace lets every caller ask for x-vsr-trace.
func withDebugTrace(document string) string {
	if strings.Contains(document, "global:\n  router:\n") {
		return strings.Replace(document, "global:\n  router:\n", "global:\n  router:\n    headers: {debug: any}\n", 1)
	}
	return document + "global:\n  router:\n    headers: {debug: any}\n"
}

// The Router says why it chose: the request the small window cannot hold is
// logged as filtered by its output limit, and the trace names the decision's
// own algorithm, which chose among the candidates left.
func TestOutputLimitFilterIsObservable(t *testing.T) {
	logs := observeRouterEvents(t)
	g := newMixedTierGateway(t, looperAdapters["sessions"], withDebugTrace)
	body := agentBody(t, agentWires[0], reportedInputTokens, outputLimit(reportedOutputTokens), true)
	resp := g.post("/v1/chat/completions", body, map[string]string{headers.VSRDebug: "true"})
	require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
	require.Equal(t, "deepseek", g.served(t))
	require.Equal(t, "static", traceMembersOf(t, resp.Header().Get(headers.VSRTrace))[headers.TraceAlgorithm])
	filtered := logs.FilterMessage("decision_models_output_reserve_filtered").All()
	require.Len(t, filtered, 1)
	fields := filtered[0].ContextMap()
	require.Equal(t, "system2", fields["decision"])
	require.EqualValues(t, reportedOutputTokens, fields["output_reserve_tokens"])
	require.EqualValues(t, 1, fields["excluded_candidates"])
	require.EqualValues(t, 1, fields["eligible_candidates"])
	require.Equal(t, true, fields["applied"])
}
