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
// limit, tiny cannot hold the input, narrow and mid hold it with a lower limit,
// band holds both within the count's margin, and the wide models hold both. No
// decision lists outsider, the default model.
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
  plugins: [GLOBAL]
  model_catalog:
    deployments:
      hosted-guard: {provider: systemone, schema: vllm-sr/4.0, endpoint: "GUARD/v1/systemone", model: d3, auth: {api_key_env: ROUTE_LIMIT_KEY}, timeout_ms: 5000}
entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}]
recipes:
  - name: default
    candidate_requirements: {REQUIREMENTS}
    plugins: [INHERITED]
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
	// recipe and global are the plugins the decision inherits.
	recipe, global string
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
		"PLUGINS", action.plugins, "REQUIREMENTS", action.requirements, "INHERITED", action.recipe, "GLOBAL", action.global).Replace(routeLimitRecipe))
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

// send posts body with header, listed as names and values, and returns the
// reply and each backend call as "model:output limit", in the order of
// routeLimitModels.
func (g *routeLimitGateway) send(path string, body map[string]any, header ...string) (*httptest.ResponseRecorder, []string) {
	encoded, _ := json.Marshal(body)
	request := httptest.NewRequest(http.MethodPost, path, strings.NewReader(string(encoded)))
	request.Header.Set("Content-Type", "application/json")
	for i := 0; i+1 < len(header); i += 2 {
		request.Header.Set(header[i], header[i+1])
	}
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

// requireCall asserts the one backend call, or its start when want ends in an
// ellipsis: a limit that came down to what the window holds. Only a client that
// set the limit hears of that.
func requireCall(t *testing.T, want string, calls []string, body map[string]any, reply *httptest.ResponseRecorder) {
	t.Helper()
	require.Len(t, calls, 1)
	start, lowered := strings.CutSuffix(want, "…")
	if lowered {
		require.Contains(t, calls[0], start)
	} else {
		require.Equal(t, want, calls[0])
	}
	_, limited := body["max_tokens"]
	require.Equal(t, lowered && limited, strings.Contains(reply.Header().Get(headers.VSRWarnings), "max_tokens"))
}

var routeLimitPrompt = toolInjection + strings.Repeat(" a", 17_900)

func routeLimitChat(limit int) map[string]any {
	body := map[string]any{"model": "vllm-sr/auto", "messages": []any{map[string]any{"role": "user", "content": routeLimitPrompt}}}
	if limit > 0 {
		body["max_tokens"] = limit
	}
	return body
}

// routeLimitShort counts about 6,040 input tokens, which leave tiny more than an
// eighth of its window.
func routeLimitShort() map[string]any {
	body := routeLimitChat(0)
	body["messages"] = []any{map[string]any{"role": "user", "content": toolInjection + strings.Repeat(" a", 6_000)}}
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
		{"nothing holds both", routeLimitAction{destination: "narrow", refs: []string{"tiny", "mid"}}, routeLimitChat(large), "narrow:113…"},
		{"no other candidate", routeLimitAction{destination: "narrow", refs: []string{"narrow"}}, routeLimitChat(large), "narrow:113…"},
		{"nothing holds the input", routeLimitAction{destination: "tiny", refs: []string{"tiny"}}, routeLimitChat(large), ""},
		{"no output limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitChat(0), "narrow:none"},
		{"destination without a declared window", routeLimitAction{destination: "undeclared", refs: []string{"wide"}}, routeLimitChat(large), "undeclared:128000"},
		{"candidate without a declared window", routeLimitAction{destination: "narrow", refs: []string{"undeclared", "wide"}}, routeLimitChat(large), "undeclared:128000"},
		{"tool loop", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitToolLoop(large), "wide:128000"},
		{"image above the destination's window", routeLimitAction{destination: "narrow", refs: []string{"wide"}}, routeLimitImage(huge), "wide:140000"},
		{"candidate that reads no images", routeLimitAction{destination: "narrow", refs: []string{"chat-only", "wide"}}, routeLimitImage(huge), "wide:140000"},
		{"no candidate reads images", routeLimitAction{destination: "narrow", refs: []string{"chat-only"}}, routeLimitImage(huge), "narrow:101…"},
		{"decision caps the limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}, plugins: requestParams("max_tokens_limit: 8192")}, routeLimitChat(large), "narrow:8192"},
		{"decision sets the limit", routeLimitAction{destination: "narrow", refs: []string{"wide"}, plugins: requestParams("default_max_tokens: 128000")}, routeLimitChat(0), "narrow:113…"},
		{"decision sets the limit, small window", routeLimitAction{destination: "tiny", refs: []string{"wide"}, plugins: requestParams("default_max_tokens: 128000")}, routeLimitShort(), "tiny:1…"},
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
			requireCall(t, test.want, calls, test.body, reply)
			require.Equal(t, "attack", reply.Header().Get(headers.VSRSelectedDecision))
			require.Equal(t, strings.Split(test.want, ":")[0], reply.Header().Get(headers.VSRSelectedModel))
		})
	}
}

// Every API is served by the candidate that holds the request, or by the
// destination with a lower limit, and refused in its own error format, streamed
// or not.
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
					require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
					require.Len(t, calls, 1)
					require.Contains(t, calls[0], "narrow:113")
					require.Contains(t, reply.Header().Get(headers.VSRWarnings), fittedWarning(api.limit))

					reply, calls = newRouteLimitGateway(t, adapter, routeLimitAction{destination: "tiny", refs: []string{"tiny"}}).send(api.path, body)
					require.Equal(t, http.StatusBadRequest, reply.Code, reply.Body.String())
					require.Contains(t, reply.Body.String(), api.refusal)
					require.Empty(t, calls)
				})
			}
		}
	}
}

// Requests that fit the destination by the margin of the count stay there, and
// so do those it cannot count: one whose limit comes down into the window, one
// with an image, one the backend truncates, and one the decision compresses to
// fit.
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
		requireCall(t, "narrow:101…", calls, routeLimitImage(128_000), reply)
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

// Plugins of a decision that compresses. The first shortens the user's message
// to fit, the second only tool outputs.
const (
	routeLimitTruncates = "{type: context, configuration: {enabled: true, compress: {match: {recall: {method: bm25, top_k: 3}}, targets: {current_user: {mode: truncate}}, request_controls: {CONTROLS}}}}"
	routeLimitExtracts  = "{type: context, configuration: {enabled: true, compress: {match: {recall: {method: bm25, top_k: 3}}, request_controls: {CONTROLS}}}}"
)

func routeLimitCompression(plugin, controls string) string {
	return strings.Replace(plugin, "CONTROLS", controls, 1)
}

// routeLimitToolOutput is a tool loop whose length is in its tool output.
func routeLimitToolOutput(limit int) map[string]any {
	body := routeLimitToolLoop(limit)
	messages := body["messages"].([]any)
	messages[0].(map[string]any)["content"] = toolInjection
	var output strings.Builder
	for line := range 1_500 {
		fmt.Fprintf(&output, "Line %d of the build log reports no problem.\n", line)
	}
	messages[2].(map[string]any)["content"] = output.String()
	return body
}

// A decision that compresses keeps its destination only for a request it
// compresses. One whose client bypasses compression, as the plugin's
// request_controls allow, is dispatched at full length, so it needs a model
// that holds it.
func TestRouteActionCountsTheOutputLimitWhenCompressionIsBypassed(t *testing.T) {
	const large, small = 128_000, 8_192
	const control, allowed = headers.VSRCompressionControl, "enabled: true, allowed: [bypass]"
	bypass := []string{control, "bypass"}
	truncates, extracts := routeLimitCompression(routeLimitTruncates, allowed), routeLimitCompression(routeLimitExtracts, allowed)
	narrow := func(plugins string, refs ...string) routeLimitAction {
		return routeLimitAction{destination: "narrow", refs: refs, plugins: plugins}
	}
	for _, test := range []struct {
		name   string
		action routeLimitAction
		body   map[string]any
		header []string
		// want is the one backend call, or empty for context_length_exceeded.
		want string
	}{
		{"no compression", narrow("", "wide"), routeLimitChat(large), bypass, "wide:128000"},
		{"compressed", narrow(truncates, "wide"), routeLimitChat(large), nil, "narrow:128000"},
		{"compressed tool output", narrow(extracts, "wide"), routeLimitToolOutput(large), nil, "narrow:128000"},

		{"bypassed", narrow(truncates, "wide"), routeLimitChat(large), bypass, "wide:128000"},
		{"bypassed tool output", narrow(extracts, "wide"), routeLimitToolOutput(large), bypass, "wide:128000"},
		{"bypassed, destination holds both", narrow(truncates, "wide"), routeLimitChat(small), bypass, "narrow:8192"},
		{"bypassed, no output limit", narrow(truncates, "wide"), routeLimitChat(0), bypass, "narrow:none"},
		{"bypassed among other directives", narrow(truncates, "wide"), routeLimitChat(large), []string{control, "target=100, BYPASS"}, "wide:128000"},
		{"bypassed in the configured header", narrow(routeLimitCompression(routeLimitTruncates, allowed+", header: x-whole-prompt"), "wide"), routeLimitChat(large), []string{"x-whole-prompt", "bypass"}, "wide:128000"},

		{"controls not configured", narrow(routeLimitCompression(routeLimitTruncates, ""), "wide"), routeLimitChat(large), bypass, "narrow:128000"},
		{"controls disabled", narrow(routeLimitCompression(routeLimitTruncates, "enabled: false, allowed: [bypass]"), "wide"), routeLimitChat(large), bypass, "narrow:128000"},
		{"bypass not among the allowed", narrow(routeLimitCompression(routeLimitTruncates, "enabled: true, allowed: [target]"), "wide"), routeLimitChat(large), bypass, "narrow:128000"},
		{"bypass in another header than the configured", narrow(routeLimitCompression(routeLimitTruncates, allowed+", header: x-whole-prompt"), "wide"), routeLimitChat(large), bypass, "narrow:128000"},
		{"another directive", narrow(truncates, "wide"), routeLimitChat(large), []string{control, "no-bypass"}, "narrow:128000"},

		{"recipe's compression", routeLimitAction{destination: "narrow", refs: []string{"wide"}, recipe: truncates}, routeLimitChat(large), nil, "narrow:128000"},
		{"recipe's compression bypassed", routeLimitAction{destination: "narrow", refs: []string{"wide"}, recipe: truncates}, routeLimitChat(large), bypass, "wide:128000"},
		{"global compression", routeLimitAction{destination: "narrow", refs: []string{"wide"}, global: truncates}, routeLimitChat(large), nil, "narrow:128000"},
		{"global compression bypassed", routeLimitAction{destination: "narrow", refs: []string{"wide"}, global: truncates}, routeLimitChat(large), bypass, "wide:128000"},
		{"decision turns the global compression off", routeLimitAction{destination: "narrow", refs: []string{"wide"}, global: truncates, plugins: "{type: context, configuration: {enabled: false}}"}, routeLimitChat(large), nil, "wide:128000"},
		{"decision forbids the bypass its recipe allows", routeLimitAction{
			destination: "narrow", refs: []string{"wide"}, recipe: truncates,
			plugins: "{type: context, configuration: {compress: {request_controls: {enabled: false}}}}",
		}, routeLimitChat(large), bypass, "narrow:128000"},

		{"bypassed, destination cannot hold the input", routeLimitAction{destination: "tiny", refs: []string{"wide"}, plugins: truncates}, routeLimitChat(large), bypass, "wide:128000"},
		{"bypassed, first candidate holds only the input", routeLimitAction{destination: "tiny", refs: []string{"narrow", "wide"}, plugins: truncates}, routeLimitChat(large), bypass, "wide:128000"},
		{"bypassed, last candidate holds only the input", routeLimitAction{destination: "tiny", refs: []string{"wide", "narrow"}, plugins: truncates}, routeLimitChat(large), bypass, "wide:128000"},
		{"bypassed, first of two that hold both", narrow(truncates, "mid", "wider", "wide"), routeLimitChat(large), bypass, "wider:128000"},
		{"bypassed, the two reversed", narrow(truncates, "wide", "wider", "mid"), routeLimitChat(large), bypass, "wide:128000"},
		{"bypassed, nothing holds both", narrow(truncates, "tiny", "mid"), routeLimitChat(large), bypass, "narrow:113…"},
		{"bypassed, nothing holds both, reversed", narrow(truncates, "mid", "tiny"), routeLimitChat(large), bypass, "narrow:113…"},
		{"bypassed, nothing holds the input", routeLimitAction{destination: "tiny", refs: []string{"tiny"}, plugins: truncates}, routeLimitChat(large), bypass, ""},
		{"bypassed, destination without a declared window", routeLimitAction{destination: "undeclared", refs: []string{"wide"}, plugins: truncates}, routeLimitChat(large), bypass, "undeclared:128000"},
		{"bypassed, candidate without a declared window", narrow(truncates, "undeclared", "wide"), routeLimitChat(large), bypass, "undeclared:128000"},
		{"bypassed, candidate that reads no images", narrow(extracts, "chat-only", "wide"), routeLimitImage(140_000), bypass, "wide:140000"},
	} {
		t.Run(test.name, func(t *testing.T) {
			reply, calls := newRouteLimitGateway(t, "sessions", test.action).send("/v1/chat/completions", test.body, test.header...)
			if test.want == "" {
				require.Equal(t, http.StatusBadRequest, reply.Code, reply.Body.String())
				require.Contains(t, reply.Body.String(), "context_length_exceeded")
				require.Empty(t, calls)
				return
			}
			require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
			requireCall(t, test.want, calls, test.body, reply)
			require.Equal(t, "attack", reply.Header().Get(headers.VSRSelectedDecision))
			require.Equal(t, strings.Split(test.want, ":")[0], reply.Header().Get(headers.VSRSelectedModel))
		})
	}
}

// A request that bypasses compression keeps the rest of the output-limit
// policy: a limit final admission lowers, a prompt the backend truncates, and
// no other candidate after a backend error.
func TestRouteActionBypassedCompressionKeepsTheOutputLimitPolicy(t *testing.T) {
	plugins := routeLimitCompression(routeLimitTruncates, "enabled: true, allowed: [bypass]")
	bypass := []string{headers.VSRCompressionControl, "bypass"}
	for adapter := range looperAdapters {
		t.Run("lowered limit/"+adapter, func(t *testing.T) {
			reply, calls := newRouteLimitGateway(t, adapter, routeLimitAction{destination: "band", refs: []string{"wide"}, plugins: plugins}).
				send("/v1/chat/completions", routeLimitChat(128_000), bypass...)
			require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
			require.Len(t, calls, 1)
			require.Contains(t, calls[0], "band:123")
			require.Contains(t, reply.Header().Get(headers.VSRWarnings), "max_tokens")
		})
		for truncation, want := range map[string]string{"auto": "responses:128000", "disabled": "wide:128000"} {
			t.Run("truncation "+truncation+"/"+adapter, func(t *testing.T) {
				reply, calls := newRouteLimitGateway(t, adapter, routeLimitAction{destination: "responses", refs: []string{"wide"}, plugins: plugins}).
					send("/v1/responses", map[string]any{"model": "vllm-sr/auto", "max_output_tokens": 128_000, "truncation": truncation, "input": routeLimitPrompt}, bypass...)
				require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
				require.Equal(t, []string{want}, calls)
			})
		}
		t.Run("backend error/"+adapter, func(t *testing.T) {
			g := newRouteLimitGateway(t, adapter, routeLimitAction{destination: "narrow", refs: []string{"wide", "wider"}, plugins: plugins})
			g.backends["wide"].status = http.StatusServiceUnavailable
			reply, calls := g.send("/v1/chat/completions", routeLimitChat(128_000), bypass...)
			require.Equal(t, http.StatusServiceUnavailable, reply.Code, reply.Body.String())
			require.Equal(t, []string{"wide:128000"}, calls)
		})
	}
}
