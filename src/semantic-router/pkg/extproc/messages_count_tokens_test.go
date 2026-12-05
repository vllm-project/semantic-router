package extproc

import (
	"encoding/json"
	"math/rand"
	"regexp"
	"strings"
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// Claude Code's Read tool sends one file as one user message, with no
// max_tokens, and compares the count with its read limit.
const countTokensTestBody = `{"model":"vllm-sr/auto","messages":[{"role":"user","content":"package main\nfunc main() {}\n"}],"tools":[]}`

func sendCountTokens(t *testing.T, router *OpenAIRouter, session, body string) (*ext_proc.ProcessingResponse, *RequestContext) {
	t.Helper()
	ctx := routingTestContext(llmprotocol.AnthropicMessagesV1, nil)
	ctx.Headers[":path"] = messagesCountPath + "?beta=true"
	ctx.Headers["x-claude-code-session-id"] = session
	stream := NewMockStream(nil)
	require.NoError(t, router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
	}, ctx))
	require.Len(t, stream.Responses, 1)
	return stream.Responses[0], ctx
}

func countTokensEstimate(t *testing.T, response *ext_proc.ProcessingResponse) int {
	t.Helper()
	immediate := response.GetImmediateResponse()
	require.NotNil(t, immediate, "the Router answers with its own estimate")
	require.EqualValues(t, 200, immediate.GetStatus().GetCode())
	var answer struct {
		InputTokens int `json:"input_tokens"`
	}
	require.NoError(t, json.Unmarshal(immediate.GetBody(), &answer))
	return answer.InputTokens
}

func TestCountTokensUsesTheSessionModelsMessagesBackend(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	router := routingTestRouter("test-model")
	// A decision on the shape of the conversation reads no content.
	router.Config.Decisions = []config.Decision{{
		Name: "escalate", ModelRefs: []config.ModelRef{{Model: "test-model"}},
		Rules: config.RuleNode{Type: config.SignalTypeConversation, Name: "tool_results_10"},
	}}
	sessiontelemetry.RecordLastModel(sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "count-session"), "test-model")

	response, ctx := sendCountTokens(t, router, "count-session", countTokensTestBody)

	common := response.GetRequestBody().GetResponse()
	require.NotNil(t, common, "the request goes to the backend")
	path := ""
	for _, header := range common.GetHeaderMutation().GetSetHeaders() {
		if header.GetHeader().GetKey() == ":path" {
			path = string(header.GetHeader().GetRawValue())
		}
	}
	require.Equal(t, messagesCountPath, path)
	var sent map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(common.GetBodyMutation().GetBody(), &sent))
	require.JSONEq(t, `"test-model"`, string(sent["model"]))
	for name := range sent {
		require.Contains(t, countTokensFields, name, "count_tokens accepts no generation field")
	}
	require.True(t, ctx.SkipProcessing, "the backend's count passes back unchanged")
	require.Empty(t, ctx.RouterReplayID, "counting is not a turn")
	model, _, _ := sessiontelemetry.PeekLastModelInfo(sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "count-session"), time.Time{})
	require.Equal(t, "test-model", model)
}

func TestCountTokensEstimatesWithoutAMessagesBackend(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	request := llmprotocol.Request{Messages: []llmprotocol.Message{{
		Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "package main\nfunc main() {}\n"}},
	}}}
	want := estimateCountTokens(&request)

	t.Run("no model served the session yet", func(t *testing.T) {
		response, _ := sendCountTokens(t, routingTestRouter("test-model"), "new-session", countTokensTestBody)
		require.Equal(t, want, countTokensEstimate(t, response))
	})
	t.Run("the model's backend speaks Chat", func(t *testing.T) {
		body := strings.Replace(countTokensTestBody, "vllm-sr/auto", "chat-model", 1)
		response, _ := sendCountTokens(t, routingTestRouter("chat-model"), "chat-session", body)
		require.Equal(t, want, countTokensEstimate(t, response))
	})
	masking, err := config.NewStructuredPayload(map[string]any{"enabled": true, "signal": "personal"})
	require.NoError(t, err)
	fastResponse, err := config.NewStructuredPayload(map[string]any{"message": "refused"})
	require.NoError(t, err)
	stripTools, err := config.NewStructuredPayload(map[string]any{"enabled": true, "policy": map[string]any{"mode": "none", "strip_tool_history": true}})
	require.NoError(t, err)
	for name, guard := range map[string]config.Decision{
		"a decision masks content":       {Plugins: []config.DecisionPlugin{{Type: config.DecisionPluginMasking, Configuration: masking}}},
		"a decision reads content":       {Rules: config.RuleNode{Type: config.SignalTypeKeyword, Name: "confidential"}},
		"a decision answers by itself":   {Plugins: []config.DecisionPlugin{{Type: "fast_response", Configuration: fastResponse}}},
		"a decision strips tool history": {Plugins: []config.DecisionPlugin{{Type: config.DecisionPluginTools, Configuration: stripTools}}},
	} {
		t.Run(name, func(t *testing.T) {
			router := routingTestRouter("test-model")
			guard.Name, guard.ModelRefs = "guard", []config.ModelRef{{Model: "test-model"}}
			router.Config.Decisions = []config.Decision{guard}
			sessiontelemetry.RecordLastModel(sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "guarded-session"), "test-model")
			response, _ := sendCountTokens(t, router, "guarded-session", countTokensTestBody)
			require.Equal(t, want, countTokensEstimate(t, response), "content a decision guards never reaches the backend")
		})
	}
}

// A masking plugin of the recipe or global.plugins guards every turn, also
// one that matches no decision, so count_tokens never forwards its content. A
// default context plugin, which the stock configuration has, does not stop
// the forward.
func TestCountTokensEstimatesUnderARecipeMaskingPlugin(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	router := routingTestRouter("test-model")
	router.Config.DefaultPlugins = []config.DecisionPlugin{{
		Type:          config.DecisionPluginMasking,
		Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": true, "signal": "personal"}),
	}}
	sessiontelemetry.RecordLastModel(sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "masked-session"), "test-model")
	response, _ := sendCountTokens(t, router, "masked-session", countTokensTestBody)
	require.Nil(t, response.GetRequestBody().GetResponse(), "count_tokens forwarded content a recipe plugin masks")
	request := llmprotocol.Request{Messages: []llmprotocol.Message{{
		Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "package main\nfunc main() {}\n"}},
	}}}
	require.Equal(t, estimateCountTokens(&request), countTokensEstimate(t, response))

	for name, plugin := range map[string]config.DecisionPlugin{
		"a default context plugin":  {Type: config.DecisionPluginContext, Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": true})},
		"a disabled masking plugin": {Type: config.DecisionPluginMasking, Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": false, "signal": "personal"})},
	} {
		router.Config.DefaultPlugins = []config.DecisionPlugin{plugin}
		response, _ = sendCountTokens(t, router, "masked-session", countTokensTestBody)
		require.NotNil(t, response.GetRequestBody().GetResponse(), name+" stopped the count_tokens forward")
	}
}

// A withhold plugin of the recipe keeps tool results from the model on every
// turn, so count_tokens does not forward them either.
func TestCountTokensEstimatesUnderARecipeWithholdPlugin(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	router := routingTestRouter("test-model")
	withhold := func(enabled bool) []config.DecisionPlugin {
		return []config.DecisionPlugin{{
			Type: config.DecisionPluginWithhold,
			Configuration: config.MustStructuredPayload(map[string]interface{}{
				"enabled": enabled, "rules": []interface{}{map[string]interface{}{"type": "keyword", "name": "credentials"}},
			}),
		}}
	}
	sessiontelemetry.RecordLastModel(sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "withheld-session"), "test-model")
	router.Config.DefaultPlugins = withhold(true)
	response, _ := sendCountTokens(t, router, "withheld-session", countTokensTestBody)
	require.Nil(t, response.GetRequestBody().GetResponse(), "count_tokens forwarded content a recipe plugin withholds")
	router.Config.DefaultPlugins = withhold(false)
	response, _ = sendCountTokens(t, router, "withheld-session", countTokensTestBody)
	require.NotNil(t, response.GetRequestBody().GetResponse(), "a disabled withhold plugin stopped the count_tokens forward")
}

func TestCountTokensKeepsRoutingAdmission(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	key := sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "admission-session")

	t.Run("a rate limit denies the caller", func(t *testing.T) {
		router := routingTestRouter("test-model")
		router.Config.RateLimit.Providers = []config.RateLimitProviderConfig{{
			Type: "local-limiter",
			Rules: []config.RateLimitRule{{
				Name: "one-per-minute", Match: config.RateLimitMatch{Model: "test-model"}, RequestsPerUnit: 1, Unit: "minute",
			}},
		}}
		router.RateLimiter = buildRateLimitResolver(router.Config)
		sessiontelemetry.RecordLastModel(key, "test-model")
		_, first := sendCountTokens(t, router, "admission-session", countTokensTestBody)
		require.True(t, first.SkipProcessing, "the first count goes upstream")
		response, second := sendCountTokens(t, router, "admission-session", countTokensTestBody)
		require.EqualValues(t, 429, response.GetImmediateResponse().GetStatus().GetCode())
		require.False(t, second.SkipProcessing, "a denied count never goes upstream")
	})
	t.Run("a token budget is smaller than the input", func(t *testing.T) {
		router := routingTestRouter("test-model")
		router.Config.RateLimit.Providers = []config.RateLimitProviderConfig{{
			Type: "local-limiter",
			Rules: []config.RateLimitRule{{
				Name: "five-tokens", Match: config.RateLimitMatch{Model: "test-model"}, TokensPerUnit: 5, Unit: "minute",
			}},
		}}
		router.RateLimiter = buildRateLimitResolver(router.Config)
		sessiontelemetry.RecordLastModel(key, "test-model")
		response, ctx := sendCountTokens(t, router, "admission-session", countTokensTestBody)
		require.EqualValues(t, 429, response.GetImmediateResponse().GetStatus().GetCode())
		require.False(t, ctx.SkipProcessing, "an over-budget count never goes upstream")
	})
	t.Run("candidate requirements apply", func(t *testing.T) {
		router := routingTestRouter("test-model")
		router.Config.CandidateRequirements = &config.CandidateRequirements{Context: config.CandidateContextKnownLimits}
		sessiontelemetry.RecordLastModel(key, "test-model")
		response, _ := sendCountTokens(t, router, "admission-session", countTokensTestBody)
		require.Positive(t, countTokensEstimate(t, response), "the remembered model may not admit this input")
	})
}

func TestCountTokensBodyDecodesWithoutAnOutputLimit(t *testing.T) {
	limited := withCountTokensOutputLimit([]byte(`{"model":"m","messages":[],"thinking":{"type":"enabled","budget_tokens":2048}}`))
	var fields map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(limited, &fields))
	require.JSONEq(t, `2049`, string(fields["max_tokens"]), "the placeholder stays above the thinking budget")
	explicit := []byte(`{"model":"m","messages":[],"max_tokens":7}`)
	require.Equal(t, explicit, withCountTokensOutputLimit(explicit))
	// The protocol decoder, not the placeholder, refuses a null body.
	require.Equal(t, []byte(`null`), withCountTokensOutputLimit([]byte(`null`)))
}

func TestCountTokensEstimateFollowsPreTokenizerPieces(t *testing.T) {
	text := func(s string) *llmprotocol.Request {
		return &llmprotocol.Request{Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: s}}}}}
	}
	framing := estimateCountTokens(text(""))
	require.Equal(t, 2, estimateCountTokens(text("hello world"))-framing, "a word with its leading space is one piece")
	require.Equal(t, 3, estimateCountTokens(text("hello"+strings.Repeat(" ", 400)+"world"))-framing, "a whitespace run is one token")
	require.Equal(t, 5, estimateCountTokens(text(strings.Repeat("a", 30)))-framing, "a long piece counts one token per six bytes")
	art := text(strings.Repeat(strings.Repeat(" ", 60)+"#\n", 200))
	require.Less(t, estimateCountTokens(art), llmprotocol.EstimateInput(art).Tokens/4, "padding is not counted by the byte")
}

func TestCountTokensEstimateScansWithoutAllocating(t *testing.T) {
	digits := strings.Repeat("7", 1<<20)
	require.Equal(t, 1<<20, textPieceTokens(digits), "every digit is a piece")
	require.Zero(t, testing.AllocsPerRun(1, func() { _ = textPieceTokens(digits) }))
}

// The scanner splits exactly as the pattern it documents.
func TestCountTokensScannerMatchesThePattern(t *testing.T) {
	pattern := regexp.MustCompile(`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+`)
	byPattern := func(text string) int {
		tokens := 0
		for _, piece := range pattern.FindAllString(text, -1) {
			if strings.TrimSpace(piece) == "" {
				tokens++
			} else {
				tokens += (len(piece) + 5) / 6
			}
		}
		return tokens
	}
	alphabet := []string{"a", "Z", "é", "字", "7", "٣", " ", "  ", "\t", "\n", "\r\n", "\f", "\u00a0", "'", "'s", "'RE", "'ll", "-", "==", "{", "\"", "\xff", "ab_c", "\U0001F600"}
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 5000; i++ {
		var b strings.Builder
		for n := rng.Intn(40); n > 0; n-- {
			b.WriteString(alphabet[rng.Intn(len(alphabet))])
		}
		text := b.String()
		require.Equal(t, byPattern(text), textPieceTokens(text), "%q", text)
	}
}

func TestConfiguredAPIPrefixIsReadAsTheAPIPath(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
listeners:
  - name: public
    port: 8899
    apis:
      anthropic: {prefix: /anthropic}
providers:
  defaults:
    model: m
  models:
    - name: m
      api_format: anthropic
      backend_refs:
        - endpoint: 127.0.0.1:8000
          protocol: http
          provider: vllm
recipes:
  - name: default
`))
	require.NoError(t, err)
	for sent, countTokens := range map[string]bool{"/anthropic/v1/messages": false, "/anthropic/v1/messages/count_tokens?x=1": true} {
		path := cfg.APIRequestTarget(sent)
		require.Equal(t, strings.Replace(sent, "/anthropic", "", 1), path)
		router := &OpenAIRouter{Config: cfg}
		response, wantsBody := router.classifyRequestHeaders("POST", path)
		require.Nil(t, response, path)
		require.True(t, wantsBody, path)
		ctx := &RequestContext{Headers: map[string]string{":path": path}}
		detectSourceFormat(path, ctx)
		require.Equal(t, llmprotocol.AnthropicMessagesV1, ctx.SourceFormat, path)
		require.Equal(t, countTokens, isCountTokensRequest(ctx), path)
	}
}

func prefixedMessagesConfig(t *testing.T) *config.RouterConfig {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
listeners:
  - name: public
    port: 8899
    apis:
      anthropic: {prefix: /anthropic}
providers:
  defaults:
    model: m
  models:
    - name: m
      api_format: anthropic
      backend_refs:
        - endpoint: 127.0.0.1:8000
          protocol: http
          provider: vllm
recipes:
  - name: default
`))
	require.NoError(t, err)
	return cfg
}

// A prefixed request keeps its query through the header handler, which every
// later step reads from the request context.
func TestHandleRequestHeadersKeepsTheQueryOfAPrefixedPath(t *testing.T) {
	for target, want := range map[string]string{
		"/anthropic/v1/messages?beta=true":            "/v1/messages?beta=true",
		"/anthropic/v1/messages/count_tokens?a=1&b=2": "/v1/messages/count_tokens?a=1&b=2",
		"/anthropic/v1/messages":                      "/v1/messages",
		"/v1/messages?beta=true":                      "/v1/messages?beta=true",
	} {
		router := &OpenAIRouter{Config: prefixedMessagesConfig(t)}
		ctx := &RequestContext{Headers: make(map[string]string)}
		request := &ext_proc.ProcessingRequest_RequestHeaders{RequestHeaders: &ext_proc.HttpHeaders{
			Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
				{Key: ":method", Value: "POST"},
				{Key: ":path", Value: target},
			}},
		}}
		_, err := router.handleRequestHeaders(request, ctx)
		require.NoError(t, err, target)
		require.Equal(t, want, ctx.Headers[":path"], target)
		require.Equal(t, llmprotocol.AnthropicMessagesV1, ctx.SourceFormat, target)
		require.Equal(t, strings.Contains(want, "count_tokens"), isCountTokensRequest(ctx), target)
	}
}

// A request for a concrete model takes global.plugins alone. A global tools
// plugin that strips tool history or a fast_response plugin keeps content
// from the backend there too, so count_tokens estimates.
func TestCountTokensEstimatesForAConcreteModelUnderGlobalPlugins(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	body := strings.Replace(countTokensTestBody, "vllm-sr/auto", "test-model", 1)
	router := routingTestRouter("test-model")
	response, _ := sendCountTokens(t, router, "concrete-session", body)
	require.NotNil(t, response.GetRequestBody().GetResponse(), "a concrete model's count was not forwarded")

	stripTools := config.MustStructuredPayload(map[string]any{"enabled": true, "policy": map[string]any{"mode": "none", "strip_tool_history": true}})
	for name, plugin := range map[string]config.DecisionPlugin{
		"tools":         {Type: config.DecisionPluginTools, Configuration: stripTools},
		"fast_response": {Type: config.DecisionPluginFastResponse, Configuration: config.MustStructuredPayload(map[string]any{"message": "refused"})},
	} {
		router.Config.GlobalPlugins = []config.DecisionPlugin{plugin}
		response, _ := sendCountTokens(t, router, "concrete-session", body)
		require.Nil(t, response.GetRequestBody().GetResponse(), "count_tokens forwarded content a global %s plugin guards", name)
	}
}

// A disabled tools or fast_response plugin keeps nothing from the backend, so
// count_tokens forwards.
func TestCountTokensForwardsUnderDisabledDefaultPlugins(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	for name, plugin := range map[string]config.DecisionPlugin{
		"a disabled tools plugin":         {Type: config.DecisionPluginTools, Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": false})},
		"a disabled fast_response plugin": {Type: config.DecisionPluginFastResponse, Configuration: config.MustStructuredPayload(map[string]interface{}{"enabled": false, "message": "x"})},
	} {
		t.Run(name, func(t *testing.T) {
			router := routingTestRouter("test-model")
			router.Config.DefaultPlugins = []config.DecisionPlugin{plugin}
			sessiontelemetry.RecordLastModel(sessiontelemetry.RoutingSessionKey(config.DefaultRecipeName, "s"), "test-model")
			response, _ := sendCountTokens(t, router, "s", countTokensTestBody)
			require.NotNil(t, response.GetRequestBody().GetResponse(), name+" stopped the count_tokens forward")
		})
	}
}
