package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// The requests count about 17,940 input tokens. Beside a 128,000-token output
// limit, tiny cannot hold the input, narrow and mid hold only the input, band
// holds both once final admission lowers the limit, and the wide models hold
// both. No decision lists outsider, the default model.
var routeLimitModels = []struct{ name, fields string }{
	{"outsider", "context_window_size: 4194304"},
	{"tiny", "context_window_size: 8192"},
	{"narrow", "context_window_size: 135168, max_output_tokens: 131072, capabilities: [chat, tools, vision]"},
	{"mid", "context_window_size: 140000"},
	{"band", "context_window_size: 146000"},
	{"wide", "context_window_size: 1048576, max_output_tokens: 131072, capabilities: [chat, tools, vision]"},
	{"wider", "context_window_size: 2097152"},
	{"chat-only", "context_window_size: 1048576, max_output_tokens: 131072, capabilities: [chat]"},
	{"undeclared", ""},
	{"responses", "context_window_size: 135168, api_format: responses"},
}

const routeLimitRecipe = `global:
  model_catalog:
    deployments:
      hosted-guard: {provider: systemone, schema: vllm-sr/4.0, endpoint: "GUARD/v1/systemone", model: d3, auth: {api_key_env: ROUTE_LIMIT_KEY}, timeout_ms: 5000}
entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}]
recipes:
  - name: default
    candidate_requirements: {REQUIREMENTS}
    signals: {jailbreak: [{name: prompt_attack, deployment: hosted-guard}]}
    decisions:
      - name: attack
        priority: 100
        rules: {operator: AND, conditions: [{type: jailbreak, name: prompt_attack}]}
        action: {type: route, destination: DESTINATION}
        modelRefs: [REFS]
        plugins: [PLUGINS]
        fallback: {enabled: true, max_attempts: 3}
      - name: work
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: narrow}, {model: wide}]
        fallback: {enabled: true, max_attempts: 3}
`

// routeLimitAction is the attack decision under test.
type routeLimitAction struct {
	destination           string
	refs                  []string
	plugins, requirements string
}

type routeLimitGateway struct {
	handler  http.Handler
	backends map[string]*umbrellaBackend
}

func newRouteLimitGateway(t *testing.T, adapter string, action routeLimitAction) *routeLimitGateway {
	t.Helper()
	t.Setenv("ROUTE_LIMIT_KEY", "test-only")
	g := &routeLimitGateway{backends: map[string]*umbrellaBackend{}}
	var document strings.Builder
	document.WriteString("version: v0.5\nlisteners: [{name: public, address: 127.0.0.1, port: 8899}]\nproviders:\n  defaults: {model: outsider}\n  models:\n")
	for _, model := range routeLimitModels {
		format := llmprotocol.OpenAIChatV1
		if model.name == "responses" {
			format = llmprotocol.OpenAIResponsesV1
		}
		backend, server := newUmbrellaBackend(t, format)
		g.backends[model.name] = backend
		fields := model.fields
		if fields != "" {
			fields += ", "
		}
		fmt.Fprintf(&document, "    - {name: %s, tokenizer: o200k_base, %sbackend_refs: [{name: %s, endpoint: %q, protocol: http, provider: vllm}]}\n",
			model.name, fields, model.name, strings.TrimPrefix(server.URL, "http://"))
	}
	guard := httptest.NewServer(&windowedGuard{})
	t.Cleanup(guard.Close)
	refs := make([]string, len(action.refs))
	for i, ref := range action.refs {
		refs[i] = "{model: " + ref + "}"
	}
	document.WriteString(strings.NewReplacer("GUARD", guard.URL, "DESTINATION", action.destination, "REFS", strings.Join(refs, ", "),
		"PLUGINS", action.plugins, "REQUIREMENTS", action.requirements).Replace(routeLimitRecipe))
	cfg, err := config.ParseYAMLBytes([]byte(document.String()))
	require.NoError(t, err)
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	g.handler, err = gateway.NewHandler(gateway.Options{Listener: "public", Serving: gateway.Static(gateway.Serving{
		Engine: looperAdapters[adapter](newLooperRouter(t, cfg)), Upstream: pools, TrustIdentity: gateway.IdentityTrust{Headers: true},
	})})
	require.NoError(t, err)
	return g
}

// send posts body and returns the reply and each backend call as
// "model:output limit", in the order of routeLimitModels.
func (g *routeLimitGateway) send(path string, body map[string]any) (*httptest.ResponseRecorder, []string) {
	encoded, _ := json.Marshal(body)
	request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(string(encoded)))
	request.Header.Set("Content-Type", "application/json")
	reply := httptest.NewRecorder()
	g.handler.ServeHTTP(reply, request)
	calls := []string{}
	for _, model := range routeLimitModels {
		for _, call := range g.backends[model.name].ownCalls() {
			limit := "none"
			if call.Sampling.MaxOutputTokens != nil {
				limit = fmt.Sprint(*call.Sampling.MaxOutputTokens)
			}
			calls = append(calls, model.name+":"+limit)
		}
	}
	return reply, calls
}

var routeLimitPrompt = toolInjection + strings.Repeat(" a", 17_900)

func routeLimitChat(limit int) map[string]any {
	body := map[string]any{"model": "vllm-sr/auto", "messages": []any{map[string]any{"role": "user", "content": routeLimitPrompt}}}
	if limit > 0 {
		body["max_tokens"] = limit
	}
	return body
}

func routeLimitImage(limit int) map[string]any {
	body := routeLimitChat(limit)
	body["messages"] = []any{map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": routeLimitPrompt},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": "https://example.invalid/image.png"}},
	}}}
	return body
}

func routeLimitToolLoop(limit int) map[string]any {
	body := routeLimitChat(limit)
	body["tools"] = []any{map[string]any{"type": "function", "function": map[string]any{"name": "read", "parameters": map[string]any{"type": "object"}}}}
	body["messages"] = append(body["messages"].([]any),
		map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": "call_1", "type": "function", "function": map[string]any{"name": "read", "arguments": "{}"}}}},
		map[string]any{"role": "tool", "tool_call_id": "call_1", "content": "package main"})
	return body
}

func TestRouteActionCountsTheOutputLimit(t *testing.T) {
	const huge, large, small = 140_000, 128_000, 8_192
	const declared = "capabilities: declared, context: known_limits"
	requestParams := func(fields string) string {
		return "{type: request_params, configuration: {" + fields + "}}"
	}
	for _, test := range []struct {
		name   string
		action routeLimitAction
		body   map[string]any
		// want is the one backend call, or empty for context_length_exceeded.
		want string
	}{
		{"destination holds input and output", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitChat(small), "narrow:8192"},
		{"destination holds only the input", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitChat(large), "wide:128000"},
		{"destination cannot hold the input", routeLimitAction{destination: "tiny", refs: []string{"wide"}}, routeLimitChat(large), "wide:128000"},
		{"first candidate holds only the input", routeLimitAction{destination: "tiny", refs: []string{"narrow", "wide"}}, routeLimitChat(large), "wide:128000"},
		{"last candidate holds only the input", routeLimitAction{destination: "tiny", refs: []string{"wide", "narrow"}}, routeLimitChat(large), "wide:128000"},
		{"no candidate before the last holds both", routeLimitAction{destination: "narrow", refs: []string{"tiny", "narrow", "mid", "wide"}}, routeLimitChat(large), "wide:128000"},
		{"first of two that hold both", routeLimitAction{destination: "narrow", refs: []string{"wider", "wide"}}, routeLimitChat(large), "wider:128000"},
		{"nothing holds both", routeLimitAction{destination: "narrow", refs: []string{"tiny", "mid"}}, routeLimitChat(large), ""},
		{"no other candidate", routeLimitAction{destination: "narrow", refs: []string{"narrow"}}, routeLimitChat(large), ""},
		{"no output limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitChat(0), "narrow:none"},
		{"destination without a declared window", routeLimitAction{destination: "undeclared", refs: []string{"wide"}}, routeLimitChat(large), "undeclared:128000"},
		{"candidate without a declared window", routeLimitAction{destination: "narrow", refs: []string{"undeclared", "wide"}}, routeLimitChat(large), "undeclared:128000"},
		{"tool loop", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitToolLoop(large), "wide:128000"},
		{"image above the destination's window", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitImage(huge), "wide:140000"},
		{"candidate that reads no images", routeLimitAction{destination: "narrow", refs: []string{"chat-only", "wide"}}, routeLimitImage(huge), "wide:140000"},
		{"no candidate reads images", routeLimitAction{destination: "narrow", refs: []string{"chat-only"}}, routeLimitImage(huge), ""},
		{"decision caps the limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}, plugins: requestParams("max_tokens_limit: 8192")}, routeLimitChat(large), "narrow:8192"},
		{"decision sets the limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}, plugins: requestParams("default_max_tokens: 128000")}, routeLimitChat(0), "wide:128000"},
		{"decision drops the limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}, plugins: requestParams("blocked_params: [max_tokens]")}, routeLimitChat(large), "narrow:none"},
		{"declared limits", routeLimitAction{destination: "narrow", refs: []string{"wide"}, requirements: declared}, routeLimitChat(large), "wide:128000"},
		{"declared limits, destination holds both", routeLimitAction{destination: "narrow", refs: []string{"wide"}, requirements: declared}, routeLimitChat(small), "narrow:8192"},
		{"declared limits, candidate without tools", routeLimitAction{destination: "narrow", refs: []string{"chat-only", "wide"}, requirements: declared}, routeLimitToolLoop(large), "wide:128000"},
	} {
		t.Run(test.name, func(t *testing.T) {
			reply, calls := newRouteLimitGateway(t, "sessions", test.action).send("/v1/chat/completions", test.body)
			if test.want == "" {
				require.Equal(t, http.StatusBadRequest, reply.Code, reply.Body.String())
				require.Contains(t, reply.Body.String(), "context_length_exceeded")
				require.Empty(t, calls)
				return
			}
			require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
			require.Equal(t, []string{test.want}, calls)
			require.Equal(t, "attack", reply.Header().Get(headers.VSRSelectedDecision))
			require.Equal(t, strings.Split(test.want, ":")[0], reply.Header().Get(headers.VSRSelectedModel))
			require.NotContains(t, reply.Header().Get(headers.VSRWarnings), "max_tokens")
		})
	}
}

// Every API is refused in its own error format and served by the candidate
// that holds the request, streamed or not.
func TestRouteActionCountsTheOutputLimitOnEveryAPI(t *testing.T) {
	messages := routeLimitChat(0)["messages"]
	for _, api := range []struct {
		name, path, limit, input string
		refusal                  string
	}{
		{"chat", "/v1/chat/completions", "max_tokens", "messages", "context_length_exceeded"},
		{"responses", "/v1/responses", "max_output_tokens", "input", "context_length_exceeded"},
		{"messages", "/v1/messages", "max_tokens", "messages", "invalid_request_error"},
	} {
		for adapter := range looperAdapters {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/stream=%t", api.name, adapter, stream), func(t *testing.T) {
					body := map[string]any{"model": "vllm-sr/auto", api.limit: 128_000, api.input: messages, "stream": stream}

					reply, calls := newRouteLimitGateway(t, adapter, routeLimitAction{destination: "narrow", refs: []string{"mid", "wide"}}).send(api.path, body)
					require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
					require.Equal(t, []string{"wide:128000"}, calls)
					require.Equal(t, stream, strings.HasPrefix(reply.Header().Get("Content-Type"), "text/event-stream"))

					reply, calls = newRouteLimitGateway(t, adapter, routeLimitAction{destination: "narrow", refs: []string{"mid"}}).send(api.path, body)
					require.Equal(t, http.StatusBadRequest, reply.Code, reply.Body.String())
					require.Contains(t, reply.Body.String(), api.refusal)
					require.Empty(t, calls)
				})
			}
		}
	}
}

// Requests final admission passes on the destination stay there: one whose
// limit it lowers into the window, one it cannot count, one the backend
// truncates, and one the decision compresses to fit.
func TestRouteActionKeepsADestinationFinalAdmissionPasses(t *testing.T) {
	t.Run("lowered limit", func(t *testing.T) {
		reply, calls := newRouteLimitGateway(t, "sessions", routeLimitAction{destination: "band", refs: []string{"wide"}}).
			send("/v1/chat/completions", routeLimitChat(128_000))
		require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
		require.Len(t, calls, 1)
		require.Contains(t, calls[0], "band:123")
		require.Contains(t, reply.Header().Get(headers.VSRWarnings), "max_tokens")
	})
	t.Run("media", func(t *testing.T) {
		reply, calls := newRouteLimitGateway(t, "sessions", routeLimitAction{destination: "narrow", refs: []string{"wide"}}).
			send("/v1/chat/completions", routeLimitImage(128_000))
		require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
		require.Equal(t, []string{"narrow:128000"}, calls)
	})
	t.Run("truncation", func(t *testing.T) {
		reply, calls := newRouteLimitGateway(t, "sessions", routeLimitAction{destination: "responses", refs: []string{"wide"}}).
			send("/v1/responses", map[string]any{"model": "vllm-sr/auto", "max_output_tokens": 128_000, "truncation": "auto", "input": routeLimitPrompt})
		require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
		require.Equal(t, []string{"responses:128000"}, calls)
	})
	t.Run("compression", func(t *testing.T) {
		reply, calls := newRouteLimitGateway(t, "sessions", routeLimitAction{
			destination: "narrow", refs: []string{"wide"},
			plugins: "{type: context, configuration: {enabled: true, compress: {match: {recall: {method: bm25, top_k: 3}}, targets: {current_user: {mode: truncate}}}}}",
		}).send("/v1/chat/completions", routeLimitChat(128_000))
		require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
		require.Equal(t, []string{"narrow:128000"}, calls)
	})
}

// A route action does not move to another candidate after a backend error,
// whether the destination or the candidate that replaced it was called. The
// work decision shows that the same fallback policy does move a request.
func TestRouteActionOutputLimitAddsNoBackendFallback(t *testing.T) {
	for adapter := range looperAdapters {
		t.Run(adapter, func(t *testing.T) {
			g := newRouteLimitGateway(t, adapter, routeLimitAction{destination: "narrow", refs: []string{"wide", "wider"}})
			g.backends["narrow"].status, g.backends["wide"].status = http.StatusServiceUnavailable, http.StatusServiceUnavailable

			reply, calls := g.send("/v1/chat/completions", routeLimitChat(8_192))
			require.Equal(t, http.StatusServiceUnavailable, reply.Code, reply.Body.String())
			require.Equal(t, []string{"narrow:8192"}, calls)

			reply, calls = g.send("/v1/chat/completions", routeLimitChat(128_000))
			require.Equal(t, http.StatusServiceUnavailable, reply.Code, reply.Body.String())
			require.Equal(t, []string{"wide:128000"}, calls)

			g.backends["wide"].status = 0
			reply, calls = g.send("/v1/chat/completions", map[string]any{
				"model": "vllm-sr/auto", "max_tokens": 16, "messages": []any{map[string]any{"role": "user", "content": "hello"}},
			})
			require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
			require.Equal(t, []string{"narrow:16", "wide:16"}, calls)
		})
	}
}
