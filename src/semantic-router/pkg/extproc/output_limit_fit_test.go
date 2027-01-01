package extproc

import (
	"context"
	"encoding/base64"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
)

// windowModels have a 4,000-token window, all but wide-fail, which has 8,000
// and always fails: window-model, a Chat model; window-msg, a Messages one;
// window-resp, a Responses one; and window-filtered, whose streams a gateway
// ends content_filter.
const windowModels = `    - name: window-model
      provider_model_id: window-model
      api_format: openai
      context_window_size: 4000
      backend_refs: [{name: fake-window, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: wide-fail
      provider_model_id: fail-model
      api_format: openai
      context_window_size: 8000
      backend_refs: [{name: fake-wide-fail, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: window-msg
      provider_model_id: window-msg
      api_format: messages
      context_window_size: 4000
      backend_refs: [{name: fake-window-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: window-resp
      provider_model_id: plain-responses
      api_format: responses
      context_window_size: 4000
      backend_refs: [{name: fake-window-resp, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: window-filtered
      provider_model_id: filtered-model
      api_format: openai
      context_window_size: 4000
      backend_refs: [{name: fake-window-filtered, endpoint: BACKEND, protocol: http, provider: vllm}]
`

const windowSignals = `        - {name: fitwindow, operator: OR, keywords: ["FITWINDOW"], case_sensitive: true}
        - {name: fitfallback, operator: OR, keywords: ["FITFALLBACK"], case_sensitive: true}
        - {name: fitmsg, operator: OR, keywords: ["FITMSG"], case_sensitive: true}
        - {name: fitresp, operator: OR, keywords: ["FITRESP"], case_sensitive: true}
        - {name: fitfiltered, operator: OR, keywords: ["FITFILTERED"], case_sensitive: true}
`

const windowDecisions = `      - name: fitwindow
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: fitwindow}]}
        modelRefs: [{model: window-model}]
      - name: fitfallback
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: fitfallback}]}
        modelRefs: [{model: wide-fail}, {model: window-model}]
        fallback: {enabled: true, max_attempts: 2}
      - name: fitmsg
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: fitmsg}]}
        modelRefs: [{model: window-msg}]
      - name: fitresp
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: fitresp}]}
        modelRefs: [{model: window-resp}]
      - name: fitfiltered
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: fitfiltered}]}
        modelRefs: [{model: window-filtered}]
`

func withWindowModels(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(windowModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", windowSignals+"    decisions:\n"+windowDecisions+"      - name: block\n", 1)
}

// windowPrompt is keyword and words more tokens, one per word.
func windowPrompt(keyword string, words int) string {
	return keyword + strings.Repeat(" word", words)
}

// sentOutputLimit is the output limit an upstream body carries, under
// whichever name its API uses.
func sentOutputLimit(t *testing.T, body map[string]any) int64 {
	t.Helper()
	for _, field := range upstreamOutputLimitFields {
		if value, ok := body[field].(float64); ok {
			return int64(value)
		}
	}
	t.Fatalf("no output limit in %v", body)
	return 0
}

func fittedWarning(field string) string {
	return fmt.Sprintf(`reason=%q;field=%q`, fittedOutputLimitReason, field)
}

// An output limit the window cannot hold beside the input, on a request the
// window checks send on, comes down to what it holds, less the margin, and
// the client is told under its own field. A limit that fits stays as sent. Where
// the count leaves no room for an answer, one that cannot fit comes down to that
// room, and one that may stays: the backend decides.
func TestAnOutputLimitComesDownToWhatTheWindowHolds(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withWindowModels)
			ask := func(limit, words int) servedCall {
				return h.send(t, "/v1/chat/completions", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"max_tokens":%d,"messages":[{"role":"user","content":%q}]}`,
					stream, limit, windowPrompt("FITWINDOW", words)))
			}
			lowered := ask(2000, 2200)
			require.Equal(t, http.StatusOK, lowered.status, string(lowered.body))
			require.Equal(t, []string{"window-model"}, lowered.called)
			limit := sentOutputLimit(t, lowered.bodies[0])
			require.Less(t, limit, int64(4000-2200))
			require.Greater(t, limit, int64(4000*0.97-2300))
			require.Contains(t, lowered.header.Get("x-vsr-warnings"), fittedWarning("max_tokens"))

			kept := ask(1200, 2200)
			require.Equal(t, http.StatusOK, kept.status, string(kept.body))
			require.Equal(t, int64(1200), sentOutputLimit(t, kept.bodies[0]))
			require.NotContains(t, kept.header.Get("x-vsr-warnings"), fittedOutputLimitReason)

			cramped := ask(3000, 3600)
			require.Equal(t, http.StatusOK, cramped.status, string(cramped.body))
			require.Equal(t, int64(4000/8), sentOutputLimit(t, cramped.bodies[0]))
			require.Contains(t, cramped.header.Get("x-vsr-warnings"), fittedWarning("max_tokens"))

			unsure := ask(950, 3600)
			require.Equal(t, http.StatusOK, unsure.status, string(unsure.body))
			require.Equal(t, int64(950), sentOutputLimit(t, unsure.bodies[0]))
			require.NotContains(t, unsure.header.Get("x-vsr-warnings"), fittedOutputLimitReason)
		})
	}
}

// Each candidate of a fallback chain gets the limit its own window holds:
// the wide first choice the client's, and the narrow fallback a lower one.
func TestEachFallbackCandidateGetsTheLimitItsWindowHolds(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withWindowModels)
			answer := h.send(t, "/v1/chat/completions", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"max_tokens":2000,"messages":[{"role":"user","content":%q}]}`,
				stream, windowPrompt("FITFALLBACK", 2200)))
			require.Equal(t, http.StatusOK, answer.status, string(answer.body))
			require.Equal(t, []string{"fail-model", "window-model"}, answer.called)
			require.Equal(t, int64(2000), sentOutputLimit(t, answer.bodies[0]))
			narrow := sentOutputLimit(t, answer.bodies[1])
			require.Less(t, narrow, int64(4000-2200))
			require.Greater(t, narrow, int64(4000*0.97-2300))
		})
	}
}

// A Responses backend's max_output_tokens comes down like any limit, and a
// Messages backend's thinking budget comes down with its max_tokens, in
// proportion, to stay below it as Anthropic requires.
func TestALoweredLimitHoldsOnEveryAPI(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			h := newServedModelHarness(t, withWindowModels)
			responses := h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"max_output_tokens":2000,"input":%q}`,
				stream, windowPrompt("FITRESP", 2200)))
			require.Equal(t, http.StatusOK, responses.status, string(responses.body))
			require.Equal(t, []string{"plain-responses"}, responses.called)
			require.Less(t, sentOutputLimit(t, responses.bodies[0]), int64(4000-2200))
			require.Contains(t, responses.header.Get("x-vsr-warnings"), fittedWarning("max_output_tokens"))

			messages := h.send(t, "/v1/messages", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"max_tokens":2000,"thinking":{"type":"enabled","budget_tokens":1800},"messages":[{"role":"user","content":%q}]}`,
				stream, windowPrompt("FITMSG", 2200)))
			require.Equal(t, http.StatusOK, messages.status, string(messages.body))
			require.Equal(t, []string{"window-msg"}, messages.called)
			limit := sentOutputLimit(t, messages.bodies[0])
			require.Less(t, limit, int64(4000-2200))
			thinking, _ := messages.bodies[0]["thinking"].(map[string]any)
			require.NotNil(t, thinking, "the backend got no thinking: %v", messages.bodies[0])
			budget, _ := thinking["budget_tokens"].(float64)
			require.Less(t, int64(budget), limit)
			require.GreaterOrEqual(t, int64(budget), int64(minAnthropicThinkingBudget))
			require.InDelta(t, float64(limit)*1800/2000, budget, 1)
			require.Contains(t, messages.header.Get("x-vsr-warnings"), fittedWarning("max_tokens"))
		})
	}
}

// The unstreamed second call for a stream a gateway filtered carries the
// limit the first one did.
func TestTheSecondCallOfAFilteredStreamKeepsTheLoweredLimit(t *testing.T) {
	h := newServedModelHarness(t, withWindowModels)
	answer := h.send(t, "/v1/chat/completions", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":true,"max_tokens":2000,"messages":[{"role":"user","content":%q}]}`,
		windowPrompt("FITFILTERED", 2200)))
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.Equal(t, []string{"filtered-model", "filtered-model"}, answer.called)
	first := sentOutputLimit(t, answer.bodies[0])
	require.Less(t, first, int64(4000-2200))
	require.Equal(t, first, sentOutputLimit(t, answer.bodies[1]))
}

// A shadow gets the limit its model's window holds, and the request it was
// copied from keeps the client's.
func TestAShadowGetsTheLimitItsWindowHolds(t *testing.T) {
	router, model := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	params := router.Config.ModelConfig[model]
	params.ContextWindowSize = 4000
	router.Config.ModelConfig[model] = params
	engine, err := router.protocolEngine(nil)
	require.NoError(t, err)
	encode := router.shadowRequestEncoder(routingTestContext(llmprotocol.OpenAIChatV1, nil), &providerDispatch{}, engine)
	limit := int64(3000)
	request := llmprotocol.Request{
		Model: model, Sampling: llmprotocol.Sampling{MaxOutputTokens: &limit},
		Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: windowPrompt("shadow", 1500)}}}},
		Trusted:  llmprotocol.TrustedMetadata{SourceFormat: llmprotocol.OpenAIChatV1},
	}
	body, err := encode(request, &shadowTarget{logicalModel: model, upstreamModel: "provider-model", format: llmprotocol.OpenAIChatV1})
	require.NoError(t, err)
	require.Less(t, sentOutputLimit(t, unmarshalReasoningRequest(t, body)), int64(4000-1500))
	require.Equal(t, int64(3000), limit)
}

// fitOutputLimit never raises a limit, and leaves alone one without a window.
// Images and files count by their estimate, which is no proof that a limit cannot
// fit. A Chat backend's thinking budget stays, and so does a Messages one when no
// budget Anthropic takes fits below the lowered limit.
func TestFitOutputLimit(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	encoding, err := tokencount.Builtin(config.DefaultProxyTokenizer)
	require.NoError(t, err)
	tokenizer := modelTokenizer{encoding: encoding, kind: contextCountProxy}
	request := func(text string, limit int64, budget *int64, media bool) *llmprotocol.Request {
		content := []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}
		if media {
			content = append(content, llmprotocol.Content{Kind: llmprotocol.ContentImage, URL: "https://example.com/a.png"})
		}
		return &llmprotocol.Request{
			Sampling: llmprotocol.Sampling{MaxOutputTokens: &limit}, ReasoningBudgetTokens: budget,
			Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: content}},
		}
	}
	budget := func(value int64) *int64 { return &value }
	// leaves is what a window of 40,000 has beside a prompt with so much media.
	leaves := func(r *llmprotocol.Request, media int) int64 {
		return router.outputCeiling(40_000) - int64(countPromptTokens(encoding, r)+media)
	}
	pictured, filed := request(windowPrompt("x", 1500), 40_000, nil, true), request(windowPrompt("x", 1500), 40_000, nil, false)
	filed.Messages[0].Content = append(filed.Messages[0].Content, llmprotocol.Content{
		Kind: llmprotocol.ContentFile, Data: base64.StdEncoding.EncodeToString([]byte(strings.Repeat("note", 7_500))),
	})
	shortened := func(limit int64) *llmprotocol.Request {
		r := request(windowPrompt("x", 1500), limit, nil, false)
		r.Truncation = llmprotocol.TruncationAuto
		return r
	}
	for _, test := range []struct {
		name            string
		request         *llmprotocol.Request
		format          llmprotocol.WireFormat
		window          int
		limit, thinking int64
	}{
		{"short prompt", request("hello", 500, nil, false), llmprotocol.OpenAIChatV1, 4000, 500, 0},
		{"limit that fits is kept", request(windowPrompt("x", 1500), 1200, nil, false), llmprotocol.OpenAIChatV1, 4000, 1200, 0},
		{"too little room left", request(windowPrompt("x", 3600), 2000, nil, false), llmprotocol.OpenAIChatV1, 4000, 500, 0},
		{"too little room, if the count is right", request(windowPrompt("x", 3600), 900, nil, false), llmprotocol.OpenAIChatV1, 4000, 900, 0},
		{"limit as large as the window", request(windowPrompt("x", 1500), 4000, nil, false), llmprotocol.OpenAIChatV1, 4000, -1, 0},
		{"an image that may fill the window", request(windowPrompt("x", 1500), 2000, nil, true), llmprotocol.OpenAIChatV1, 4000, 2000, 0},
		{"that beside too much text", request(windowPrompt("x", 1500), 3000, nil, true), llmprotocol.OpenAIChatV1, 4000, 500, 0},
		{"an image beside a wide window", pictured, llmprotocol.OpenAIChatV1, 40_000, leaves(pictured, llmprotocol.InputImageTokens), 0},
		{"a file beside a wide window", filed, llmprotocol.OpenAIChatV1, 40_000, leaves(filed, 7_500), 0},
		{"an input the backend shortens", shortened(3000), llmprotocol.OpenAIResponsesV1, 4000, 3000, 0},
		{"that with a limit as large as the window", shortened(4000), llmprotocol.OpenAIResponsesV1, 4000, -1, 0},
		{"no window", request(windowPrompt("x", 1500), 3000, nil, false), llmprotocol.OpenAIChatV1, 0, 3000, 0},
		{"chat budget is not Anthropic's", request(windowPrompt("x", 1500), 3000, budget(2800), false), llmprotocol.OpenAIChatV1, 4000, -1, 2800},
		{"budget comes down with it", request(windowPrompt("x", 1500), 3000, budget(2800), false), llmprotocol.AnthropicMessagesV1, 4000, -1, 0},
		{"no budget fits below it", request(windowPrompt("x", 1500), 3000, budget(3000), false), llmprotocol.AnthropicMessagesV1, 4000, 3000, 3000},
	} {
		t.Run(test.name, func(t *testing.T) {
			require.NoError(t, router.fitOutputLimit(context.Background(), test.request, test.format, test.window, tokenizer))
			if test.limit >= 0 {
				require.Equal(t, test.limit, *test.request.Sampling.MaxOutputTokens)
			} else {
				require.Less(t, *test.request.Sampling.MaxOutputTokens, int64(4000-1500))
				require.Greater(t, *test.request.Sampling.MaxOutputTokens, int64(4000*0.97-1600))
			}
			if test.thinking > 0 {
				require.Equal(t, test.thinking, *test.request.ReasoningBudgetTokens)
			} else if test.request.ReasoningBudgetTokens != nil {
				require.Less(t, *test.request.ReasoningBudgetTokens, *test.request.Sampling.MaxOutputTokens)
				require.GreaterOrEqual(t, *test.request.ReasoningBudgetTokens, int64(minAnthropicThinkingBudget))
			}
		})
	}
}
