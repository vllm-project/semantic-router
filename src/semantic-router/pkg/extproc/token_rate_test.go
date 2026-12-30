package extproc

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// What counts as at most 12K tokens goes to the free model.
const tokenRateConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: free}
  models:
    - {name: free, api_format: FORMAT, context_window_size: 1000000, backend_refs: [{name: fake-free, endpoint: BACKEND, protocol: http, provider: PROVIDER}]}
    - {name: paid, api_format: FORMAT, context_window_size: 1000000, backend_refs: [{name: fake-paid, endpoint: BACKEND, protocol: http, provider: PROVIDER}]}
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: chat, default: true}
recipes:
  - name: chat
    signals:
      keywords:
        - {name: legal, operator: OR, keywords: [LEGAL], case_sensitive: true}
      context:
        - {name: short, max_tokens: 12K}
    decisions:
      - name: legal
        priority: 300
        rules: {operator: AND, conditions: [{type: keyword, name: legal}]}
        modelRefs: [{model: free}]
        plugins: [{type: system_prompt, configuration: {system_prompt: "HOUSE RULES"}}]
      - {name: short, priority: 200, rules: {operator: AND, conditions: [{type: context, name: short}]}, modelRefs: [{model: free}]}
      - {name: default, priority: 1, rules: {operator: AND, conditions: []}, modelRefs: [{model: paid}]}
`

// tokenRate is a Router before a provider that counts all it gets.
type tokenRate struct {
	h *servedModelHarness
	// bytesPerToken is what a token of text takes, 4.5 for prose.
	bytesPerToken float64
	// asked is the model that got the last request.
	asked string
}

func newTokenRate(t *testing.T, format, provider string, edits ...func(string) string) *tokenRate {
	t.Helper()
	c := &tokenRate{bytesPerToken: 4.5}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		c.asked = gjson.GetBytes(body, "model").Str
		input := c.count(gjson.ParseBytes(body))
		switch {
		case gjson.GetBytes(body, "stream").Bool():
			// Filtered before any answer, so the Router asks again without a stream.
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprintf(w, "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n"+
				"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":%q,\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":0,\"total_tokens\":%d}}\n\ndata: [DONE]\n\n", c.asked, c.asked, input, input)
		case format == "messages":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":"msg_1","type":"message","role":"assistant","model":%q,"content":[{"type":"text","text":"Done."}],"stop_reason":"end_turn","usage":{"input_tokens":%d,"output_tokens":3}}`, c.asked, input)
		default:
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprintf(w, `{"id":"c1","object":"chat.completion","created":1,"model":%q,"choices":[{"index":0,"message":{"role":"assistant","content":"Done."},"finish_reason":"stop"}],"usage":{"prompt_tokens":%d,"completion_tokens":3,"total_tokens":%d}}`, c.asked, input, input+3)
		}
	}))
	t.Cleanup(server.Close)
	document := strings.NewReplacer("BACKEND", strings.TrimPrefix(server.URL, "http://"), "FORMAT", format, "PROVIDER", provider,
		"HOUSE RULES", prose(24_000)).Replace(tokenRateConfig)
	c.h = newServedModelHarness(t, append([]func(string) string{func(string) string { return document }}, edits...)...)
	return c
}

// count is the provider's count of a request: its text, a token for every byte and a half
// of its schemas, as OpenAI counts those of Codex, and the pages that a search of its own
// reads.
func (c *tokenRate) count(request gjson.Result) (tokens int) {
	request.ForEach(func(key, value gjson.Result) bool {
		switch {
		case key.Str == "input_schema" || key.Str == "parameters" || key.Str == "schema":
			tokens += len(value.Raw) * 2 / 3
		case value.IsObject() || value.IsArray():
			tokens += c.count(value)
		case key.Str == "text" || key.Str == "content" || key.Str == "description":
			tokens += int(float64(len(value.Str)) / c.bytesPerToken)
		case value.Str == "web_search":
			tokens += 20_000
		}
		return true
	})
	return tokens
}

// ask sends a text and whatever more the request has. It returns the model that got it.
func (c *tokenRate) ask(t *testing.T, text, more string, header ...routing.HeaderField) string {
	t.Helper()
	path := "/v1/chat/completions"
	if strings.Contains(c.h.document, "api_format: messages") {
		path = "/v1/messages"
	}
	call := c.h.exchange(t, path, fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":1000,"messages":[{"role":"user","content":%q}]%s}`, text, more), header...)
	require.Equal(t, http.StatusOK, call.status, "%s", call.body)
	return c.asked
}

// chats has people teach the rate of prose, by which 45 KB are 10K tokens.
func (c *tokenRate) chats(t *testing.T) {
	t.Helper()
	for range 12 {
		c.ask(t, prose(9_000), "")
	}
	require.Equal(t, "free", c.ask(t, prose(45_000), ""), "10K tokens")
}

func prose(bytes int) string {
	const sentence = "The committee reviewed the quarterly budget and agreed to fund the new library wing next spring. "
	return strings.Repeat(sentence, bytes/len(sentence)+1)[:bytes]
}

// The provider's count of a prompt teaches the Router how many bytes a token takes, for
// everybody in the recipe. Where more was counted than the prompt's text, it must not.
func TestWhatIsCountedBesideTheTextTeachesNoTokenRate(t *testing.T) {
	property := `"file_path":{"type":"string","description":"The absolute path."},"offset":{"type":"integer","minimum":0}`
	schema := `{"type":"object","properties":{` + property + `,"edits":{"type":"array","items":{"type":"object","properties":{` + property + `}}}},"required":["file_path"],"additionalProperties":false}`
	tools := make([]string, 24)
	for n := range tools {
		tools[n] = fmt.Sprintf(`{"name":"tool_%d","description":%q,"input_schema":%s}`, n, prose(500), schema)
	}
	for _, tc := range []struct{ name, format, provider, opening, more string }{
		{"the tools of an agent", "messages", "anthropic", "", `,"tools":[` + strings.Join(tools, ",") + `]`},
		{"the provider's own search", "messages", "anthropic", "", `,"tools":[{"type":"web_search_20250305","name":"web_search"}]`},
		{"an output schema", "openai", "vllm", "", `,"response_format":{"type":"json_schema","json_schema":{"name":"edits","schema":{"type":"object","properties":{"all":{"anyOf":[` +
			strings.Repeat(schema+",", 24) + schema + `]}}}}}`},
		{"a decision's system prompt", "messages", "anthropic", "LEGAL ", ""},
		{"an answer that was asked for twice", "openai", "vllm", "", `,"stream":true`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newTokenRate(t, tc.format, tc.provider)
			c.chats(t)
			c.ask(t, tc.opening+prose(9_000), tc.more)
			require.Equal(t, "free", c.ask(t, prose(45_000), ""), "10K tokens, after one request with %s", tc.name)
		})
	}
	// A Responses request has its image tool apart from the others.
	drawing := &llmprotocol.Request{ImageGeneration: &llmprotocol.ImageGenerationOptions{}}
	require.False(t, countedTextOnly(&RequestContext{responseGroundingRequest: drawing}, llmprotocol.EstimateInput(drawing)))
}

// An agent's compaction is all text, and that text is the calls and results of its session.
// It is known by its system prompt, before which the decision's own goes.
func TestACompactionTeachesNoTokenRate(t *testing.T) {
	c := newTokenRate(t, "messages", "anthropic")
	c.chats(t)
	c.bytesPerToken = 2
	c.ask(t, "LEGAL "+prose(9_000), `,"system":"You are a context summarization agent."`, routing.HeaderField{Name: "user-agent", Value: "opencode/2.7.0"})
	c.bytesPerToken = 4.5
	require.Equal(t, "free", c.ask(t, prose(45_000), ""), "10K tokens, after one compaction")
}

// Context compression counts a request by its JSON, and the tools of an agent are in that.
func TestAnAgentsToolsTeachTheRateOfCompression(t *testing.T) {
	c := newTokenRate(t, "messages", "anthropic", func(cfg string) string {
		return strings.Replace(cfg, "modelRefs: [{model: free}]}", `modelRefs: [{model: free}], plugins: [{type: context, configuration: {enabled: true, compress: {match: {recall: {method: bm25}}, targets: {tool_outputs: {mode: extractive, min_tokens: 2000, target_tokens: 1000}}}}}]}`, 1)
	})
	c.ask(t, prose(9_000), `,"tools":[{"name":"read","description":"Read a file.","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}]`)
	require.Equal(t, "free", c.asked)
	recipe, ok := c.h.router.Config.RecipeByName("chat")
	require.True(t, ok)
	ctx := &RequestContext{}
	ctx.Routing.SelectRecipe(recipe)
	for category, want := range map[string]int64{"": 0, "context_compression:free": 1} {
		_, _, samples, _ := c.h.router.classifierForRequest(ctx).TokenCalibrationRatio(category)
		require.Equal(t, want, samples, "%q", category)
	}
}

// A prompt of nothing but text teaches the rate, also one that takes more tokens than
// prose does, such as a log.
func TestTextTeachesTheTokenRate(t *testing.T) {
	c := newTokenRate(t, "openai", "vllm")
	c.bytesPerToken = 2.5
	require.Equal(t, "free", c.ask(t, prose(40_000), ""), "16K tokens that look like 10K")
	for range 10 {
		c.ask(t, prose(9_000), "")
	}
	require.Equal(t, "paid", c.ask(t, prose(40_000), ""), "16K tokens")
}
