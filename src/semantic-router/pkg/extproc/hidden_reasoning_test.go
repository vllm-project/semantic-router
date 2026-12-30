package extproc

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// Two Claudes, one with a small window. A prompt that needs the other gets it by the
// context rule, or after the first has refused it.
const hiddenReasoningConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: claude}
  models:
    - {name: claude, api_format: messages, context_window_size: 200000, backend_refs: [{name: fake-claude, endpoint: BACKEND, protocol: http, provider: anthropic}]}
    - {name: wide, api_format: messages, context_window_size: 1000000, backend_refs: [{name: fake-wide, endpoint: BACKEND, protocol: http, provider: anthropic}]}
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: agent, default: true}
recipes:
  - name: agent
    fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [504]}
    signals:
      context:
        - {name: long, min_tokens: 150K}
    decisions:
      - {name: long, priority: 200, rules: {operator: AND, conditions: [{type: context, name: long}]}, modelRefs: [{model: wide}]}
      - {name: default, priority: 1, rules: {operator: AND, conditions: []}, modelRefs: [{model: claude}, {model: wide}]}
global:
  services:
    router_replay: {store_backend: memory}
  plugins:
    - {type: router_replay, configuration: {enabled: true}}
`

// A thought of Claude Sonnet 5.6, which counts it at its whole length when its block
// comes back, though the block has no words.
const (
	thoughtSignatureBytes = 41_224
	thoughtTokens         = 16_639
)

type hiddenReasoning struct {
	h *servedModelHarness
	// asked are the models that got the last request.
	asked []string
	// refuses has them refuse any request, for something else than its length.
	refuses bool
}

func newHiddenReasoning(t *testing.T, edits ...func(string) string) *hiddenReasoning {
	t.Helper()
	c := &hiddenReasoning{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		model := gjson.GetBytes(body, "model").Str
		c.asked = append(c.asked, model)
		words, thoughts := 0, 0
		gjson.GetBytes(body, "system").ForEach(func(_, block gjson.Result) bool { words += len(block.Get("text").Str); return true })
		gjson.GetBytes(body, "messages").ForEach(func(_, message gjson.Result) bool {
			message.Get("content").ForEach(func(_, block gjson.Result) bool {
				words += len(block.Get("text").Str)
				if block.Get("signature").Str != "" {
					thoughts++
				}
				return true
			})
			return true
		})
		input, window := words*10/54+thoughts*thoughtTokens, map[string]int{"claude": 200_000, "wide": 1_000_000}[model]
		w.Header().Set("Content-Type", "application/json")
		refusal := ""
		if input > window {
			refusal = fmt.Sprintf("prompt is too long: %d tokens > %d maximum", input, window)
		} else if c.refuses {
			refusal = "messages: text content blocks must be non-empty"
		}
		if refusal != "" {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = fmt.Fprintf(w, `{"type":"error","error":{"type":"invalid_request_error","message":%q}}`, refusal)
			return
		}
		_, _ = fmt.Fprintf(w, `{"id":"msg_1","type":"message","role":"assistant","model":%q,"content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn","usage":{"input_tokens":%d,"output_tokens":3}}`, model, input)
	}))
	t.Cleanup(server.Close)
	document := strings.ReplaceAll(hiddenReasoningConfig, "BACKEND", strings.TrimPrefix(server.URL, "http://"))
	c.h = newServedModelHarness(t, append([]func(string) string{func(string) string { return document }}, edits...)...)
	return c
}

// ask sends a conversation of about so many tokens of prose and so many replies that
// begin with a thought. It returns the status and the models that got it.
func (c *hiddenReasoning) ask(t *testing.T, session string, tokens, thoughts int) (int, []string) {
	t.Helper()
	const sentence = "The committee reviewed the quarterly budget and agreed to fund the new library wing next spring. "
	question := map[string]any{"role": "user", "content": []any{map[string]any{"type": "text", "text": "Go on."}}}
	messages := []any{question}
	for range thoughts {
		messages = append(messages, map[string]any{"role": "assistant", "content": []any{
			map[string]any{"type": "thinking", "thinking": "", "signature": strings.Repeat("s", thoughtSignatureBytes)}, map[string]any{"type": "text", "text": "Yes."},
		}}, question)
	}
	system := []any{map[string]any{"type": "text", "text": strings.Repeat(sentence, tokens*54/10/len(sentence))}}
	body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 1000, "system": system, "messages": messages})
	require.NoError(t, err)
	c.asked = nil
	call := c.h.exchange(t, "/v1/messages", string(body), routing.HeaderField{Name: "x-claude-code-session-id", Value: session})
	return call.status, c.asked
}

// A context rule counts what the model will read, not only what the client can.
func TestAContextRuleCountsHiddenReasoning(t *testing.T) {
	c := newHiddenReasoning(t)
	_, asked := c.ask(t, "short", 90_000, 0)
	require.Equal(t, []string{"claude"}, asked)
	_, asked = c.ask(t, "long", 90_000, 5)
	require.Equal(t, []string{"wide"}, asked, "90K of prose and 83K of thinking")
}

// The provider's count of a prompt teaches the Router how many bytes a token takes, for
// everybody. A prompt with a thought that has no bytes to count teaches nothing.
func TestHiddenReasoningTeachesNoTokenRate(t *testing.T) {
	c := newHiddenReasoning(t)
	for n := range 12 {
		c.ask(t, fmt.Sprint("thinks ", n), 2_000, 1)
	}
	_, asked := c.ask(t, "somebody else", 50_000, 0)
	require.Equal(t, []string{"claude"}, asked, "50K of prose")
}

// The first model's window holds the prose and not the thoughts. When it refuses the
// prompt, a wider one gets it, also behind Envoy, where the Router sees no more of the
// refusal than its status.
func TestAPromptTooLongByItsHiddenReasoningGoesToAWiderModel(t *testing.T) {
	for _, envoy := range []bool{false, true} {
		c := newHiddenReasoning(t, func(cfg string) string { return strings.Replace(cfg, "min_tokens: 150K", "min_tokens: 900K", 1) })
		if envoy {
			c.h.engine = routing.NewEngine(c.h.router, routing.DefaultOptions)
		}
		status, asked := c.ask(t, "long", 130_000, 5)
		require.Equal(t, http.StatusOK, status, "behind Envoy: %t", envoy)
		require.Equal(t, []string{"claude", "wide"}, asked)

		c.refuses = true
		status, asked = c.ask(t, "fits", 90_000, 1)
		require.Equal(t, http.StatusBadRequest, status)
		require.Equal(t, []string{"claude"}, asked, "a prompt that fits was refused for something else")
	}
}
