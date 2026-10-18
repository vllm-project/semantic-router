package extproc

import (
	"context"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// guardCacheConfig puts an exact response cache on a decision whose guard
// blocks the answer to a __refuse__ prompt and writes a note into the answer
// to a __note__ prompt. The rules read request-stage keywords, so no decision
// model is needed to decide them.
const guardCacheConfig = `
version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    timeout: 300s
providers:
  defaults:
    model: guarded-model
  models:
    - name: guarded-model
      provider_model_id: guarded-model-instruct
      api_format: openai
      backend_refs:
        - name: guarded-primary
          endpoint: 127.0.0.1:18000
          protocol: http
          provider: vllm
recipes:
  - name: default
    signals:
      keywords:
        - name: guarded_route
          operator: OR
          keywords: ["__guarded__"]
        - name: refuse_answer
          operator: OR
          keywords: ["__refuse__"]
        - name: note_answer
          operator: OR
          keywords: ["__note__"]
    decisions:
      - name: guarded
        priority: 10
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: guarded_route
        modelRefs:
          - model: guarded-model
            use_reasoning: false
        plugins:
          - type: response_cache
            configuration:
              enabled: true
              mode: exact
              scope: global
          - type: response_guard
            configuration:
              rules:
                - when: {type: keyword, name: refuse_answer}
                  action: block
                - when: {type: keyword, name: note_answer}
                  action: annotate
                  details: true
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
global:
  services:
    response_api:
      enabled: true
      store_backend: memory
      ttl_seconds: 3600
      max_responses: 100
  stores:
    response_cache:
      backend_type: memory
      max_entries: 100
      ttl_seconds: 3600
`

const responseGuardNote = "[Response Warning] A response check flagged this response."

// A cache hit runs no guard, so the cache keeps only what the guard let a
// client receive: a refused answer stays refused when the request repeats,
// a passed one is served from the cache, and a noted one is served with its
// note. Each protocol, streamed or not, through both gateway modes.
func TestTheResponseCacheKeepsOnlyWhatTheGuardDelivered(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	for mode, engineFor := range looperAdapters {
		engine := engineFor(newParityRouter(t, cfg))
		for _, format := range guardProtocols {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s/%s/stream=%t", mode, format, stream), func(t *testing.T) {
					question := fmt.Sprintf("how fast is light (%s %s %t)", mode, format, stream)
					refused := guardCacheRequest(format, "__guarded__ __refuse__ "+question, stream)
					for attempt := 1; attempt <= 2; attempt++ {
						out := answerGuardedRequest(t, engine, refused, stream, false)
						assertGuardRefused(t, format, stream, out)
					}

					passed := guardCacheRequest(format, "__guarded__ "+question, stream)
					assertGuardDelivered(t, answerGuardedRequest(t, engine, passed, stream, false), benignAnswer)
					assertGuardDelivered(t, answerGuardedRequest(t, engine, passed, stream, true), benignAnswer)

					noted := guardCacheRequest(format, "__guarded__ __note__ "+question, stream)
					assertGuardDelivered(t, answerGuardedRequest(t, engine, noted, stream, false), responseGuardNote, benignAnswer)
					assertGuardDelivered(t, answerGuardedRequest(t, engine, noted, stream, true), responseGuardNote, benignAnswer)
				})
			}
		}
	}
}

// answerGuardedRequest plans request and returns the client's response: the
// cache's answer when fromCache, else the guarded decision's model's answer.
func answerGuardedRequest(t *testing.T, engine routing.Engine, request func() *routing.Request, stream, fromCache bool) *routing.Response {
	t.Helper()
	plan, err := engine.Plan(t.Context(), request())
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	t.Cleanup(func() { plan.Finish(nil) })
	if fromCache {
		if plan.Immediate == nil || plan.Immediate.Header.Get(headers.VSRResponsePath) != headers.ResponsePathCache {
			t.Fatalf("the request was not answered from the cache: %+v", plan.Immediate)
		}
		return plan.Immediate
	}
	if plan.Immediate != nil {
		t.Fatalf("the Router answered the request itself (%s %d %s), want the model's answer",
			plan.Immediate.Header.Get(headers.VSRResponsePath), plan.Immediate.Status, plan.Immediate.Body)
	}
	out, err := engine.Respond(t.Context(), plan, chatUpstreamAnswer(benignAnswer, stream))
	if err != nil {
		t.Fatalf("respond: %v", err)
	}
	return out
}

var guardCacheRequestIDs atomic.Int64

// guardCacheRequest builds one request of format for prompt, streamed or
// not; every request it builds has its own request ID.
func guardCacheRequest(format llmprotocol.WireFormat, prompt string, stream bool) func() *routing.Request {
	path, body := "/v1/chat/completions", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"messages":[{"role":"user","content":%q}]}`, stream, prompt)
	var extra routing.Header
	switch format {
	case llmprotocol.OpenAIResponsesV1:
		path, body = "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":false,"input":%q}`, stream, prompt)
	case llmprotocol.AnthropicMessagesV1:
		path = "/v1/messages"
		body = fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":64,"stream":%t,"messages":[{"role":"user","content":%q}]}`, stream, prompt)
		extra = routing.Header{{Name: "anthropic-version", Value: "2023-06-01"}}
	}
	return func() *routing.Request {
		header := append(routing.Header{
			{Name: ":method", Value: "POST"},
			{Name: ":path", Value: path},
			{Name: ":authority", Value: "router"},
			{Name: ":scheme", Value: "http"},
			{Name: "content-type", Value: "application/json"},
			{Name: "x-request-id", Value: fmt.Sprintf("guard-cache-%d", guardCacheRequestIDs.Add(1))},
		}, extra...)
		return &routing.Request{Header: header, Body: []byte(body)}
	}
}

// chatUpstreamAnswer is the Chat backend's answer, as one body or a stream.
func chatUpstreamAnswer(answer string, stream bool) *routing.UpstreamResponse {
	if stream {
		var body strings.Builder
		for _, part := range streamOf(llmprotocol.OpenAIChatV1, answer) {
			body.Write(part)
		}
		return &routing.UpstreamResponse{
			Status: 200, Header: routing.Header{{Name: "content-type", Value: "text/event-stream"}}, Body: strings.NewReader(body.String()),
		}
	}
	return &routing.UpstreamResponse{
		Status: 200, Header: routing.Header{{Name: "content-type", Value: "application/json"}},
		Body: strings.NewReader(strings.ReplaceAll(string(extProcResponseFixture(llmprotocol.OpenAIChatV1)), "hello", answer)),
	}
}

func assertGuardRefused(t *testing.T, format llmprotocol.WireFormat, stream bool, out *routing.Response) {
	t.Helper()
	body := drainResponse(t, out)
	if path := out.Header.Get(headers.VSRResponsePath); path != headers.ResponsePathBlocked {
		t.Fatalf("%s = %q, want %q", headers.VSRResponsePath, path, headers.ResponsePathBlocked)
	}
	if stream {
		if out.Status != 200 {
			t.Fatalf("status = %d, want the block's message as a 200 event stream", out.Status)
		}
		assertBlockedStream(t, format, body, "Response blocked by the response guard", benignAnswer)
		return
	}
	if out.Status != 400 || !strings.Contains(body, "Response blocked by the response guard") || strings.Contains(body, benignAnswer) {
		t.Fatalf("reply = %d %s, want the guard's 400 and none of the answer", out.Status, body)
	}
}

func assertGuardDelivered(t *testing.T, out *routing.Response, texts ...string) {
	t.Helper()
	body := drainResponse(t, out)
	if out.Status != 200 {
		t.Fatalf("reply = %d %s, want the answer", out.Status, body)
	}
	for _, text := range texts {
		if !strings.Contains(body, text) {
			t.Fatalf("reply %s does not carry %q", body, text)
		}
	}
}

// An entry is served only under the guard that passed it: the partition
// changes when the decision gains a guard or its guard changes, and stays
// the same for the same guard and for a decision with none.
func TestResponseCachePartitionFollowsTheDecisionsGuard(t *testing.T) {
	partition := func(plugins ...config.DecisionPlugin) string {
		decision := config.Decision{Name: "guarded", Plugins: plugins}
		ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1, VSRSelectedDecision: &decision}
		return responseCacheIdentity(ctx, "vllm-sr/auto").Partition.Key()
	}
	unguarded := partition()
	annotating := partition(guardPlugin(jailbreakGuard(config.ResponseGuardAnnotate, "")))
	blocking := partition(guardPlugin(jailbreakGuard(config.ResponseGuardBlock, "")))
	if unguarded == annotating || annotating == blocking || unguarded == blocking {
		t.Fatalf("partitions = %q, %q, %q; want one per guard", unguarded, annotating, blocking)
	}
	if again := partition(guardPlugin(jailbreakGuard(config.ResponseGuardBlock, ""))); again != blocking {
		t.Fatalf("the same guard gave partition %q, then %q", blocking, again)
	}
	if !strings.HasSuffix(unguarded, ":") {
		t.Fatalf("partition %q of a decision without a guard carries an epoch", unguarded)
	}
}

// A guard that read only the first choice stored its entries under the
// grounding-coverage revision; with the same guard they are a cache miss.
func TestResponseCacheMissesFirstChoiceGuardEntries(t *testing.T) {
	service, err := newResponseCacheService(nil, cache.NewInMemoryCache(cache.InMemoryCacheOptions{Enabled: true, MaxEntries: 10, TTLSeconds: 60}), "", nil)
	if err != nil {
		t.Fatalf("response cache: %v", err)
	}
	decision := config.Decision{Name: "guarded", Plugins: []config.DecisionPlugin{guardPlugin(jailbreakGuard(config.ResponseGuardBlock, ""))}}
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1, VSRSelectedDecision: &decision, CacheExactFingerprint: "question"}
	current := responseCacheIdentity(ctx, "vllm-sr/auto")
	fingerprint, err := cache.FingerprintValue(requestResponseGuard(ctx))
	if err != nil {
		t.Fatalf("guard fingerprint: %v", err)
	}
	earlier := current
	earlier.Partition.Epoch = cache.CombineFingerprints("", "grounding-coverage-v2", fingerprint)
	answer := []byte(`{"choices":[{"index":0},{"index":1}]}`)
	if err := service.StoreExact(t.Context(), cache.CacheWrite{Identity: earlier, ResponseBody: answer, TTL: cache.DefaultTTL()}); err != nil {
		t.Fatalf("store: %v", err)
	}
	if hit, err := service.LookupExact(t.Context(), cache.ExactLookup{Identity: earlier}); err != nil || !hit.Found {
		t.Fatalf("lookup under the earlier key = %+v, %v; want the stored entry", hit, err)
	}
	if hit, err := service.LookupExact(t.Context(), cache.ExactLookup{Identity: current}); err != nil || hit.Found {
		t.Fatalf("lookup under the current key = %+v, %v; want a miss", hit, err)
	}
}

func TestResponseCacheMissesEntriesPredatingToolArgumentInspection(t *testing.T) {
	guard := guardPlugin(jailbreakGuard(config.ResponseGuardBlock, ""))
	ctx := &RequestContext{
		VSRSelectedDecision:   &config.Decision{Name: "guarded", Plugins: []config.DecisionPlugin{guard}},
		SourceFormat:          llmprotocol.OpenAIChatV1,
		CacheExactFingerprint: "weather",
	}
	current := responseCacheIdentity(ctx, "guarded-model")
	previous := current
	guardConfig, err := cache.FingerprintValue(requestResponseGuard(ctx))
	require.NoError(t, err)
	// Earlier routers keyed the guard only by its configuration.
	previous.Partition.Epoch = cache.CombineFingerprints("", guardConfig)

	backend := cache.NewInMemoryCache(cache.InMemoryCacheOptions{Enabled: true, MaxEntries: 1})
	t.Cleanup(func() { _ = backend.Close() })
	service, err := newResponseCacheService(nil, backend, "", nil)
	require.NoError(t, err)
	require.NoError(t, service.StoreExact(t.Context(), cache.CacheWrite{
		Identity: previous, ResponseBody: []byte(chatWeatherReply), TTL: cache.DefaultTTL(),
	}))
	hit, err := service.LookupExact(t.Context(), cache.ExactLookup{Identity: previous})
	require.NoError(t, err)
	require.True(t, hit.Found, "the fixture must be readable under the old partition")
	hit, err = service.LookupExact(t.Context(), cache.ExactLookup{Identity: current})
	require.NoError(t, err)
	require.False(t, hit.Found, "the current guard must miss the old entry")
}

func TestChatPassthroughGuardNoteCache(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	require.NoError(t, err)
	cfg.PreserveUnknownChatFields = true
	engine := routing.NewEngine(newParityRouter(t, cfg), routing.DefaultOptions)
	request := guardCacheRequest(llmprotocol.OpenAIChatV1, "__guarded__ __note__ weather", false)
	plan, err := engine.Plan(t.Context(), request())
	require.NoError(t, err)
	require.Nil(t, plan.Immediate)
	upstream := chatUpstreamAnswer(benignAnswer, false)
	body := strings.ReplaceAll(string(extProcResponseFixture(llmprotocol.OpenAIChatV1)), "hello", benignAnswer)
	upstream.Body = strings.NewReader(strings.Replace(body, "{", `{"vendor_trace":"only-on-miss",`, 1))
	out, err := engine.Respond(t.Context(), plan, upstream)
	require.NoError(t, err)
	assertGuardDelivered(t, out, responseGuardNote, benignAnswer, "only-on-miss")
	plan.Finish(nil)

	hit := answerGuardedRequest(t, engine, request, false, true)
	cached := drainResponse(t, hit)
	require.Contains(t, cached, responseGuardNote)
	require.Contains(t, cached, benignAnswer)
	require.NotContains(t, cached, "vendor_trace")
}

func TestChatPassthroughBypassesCacheAndCoalescing(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.PreserveUnknownChatFields = true
	for _, tc := range []struct {
		body   string
		bypass bool
	}{
		{`{"model":"m","messages":[{"role":"user","content":"hi"}]}`, false},
		{`{"model":"m","messages":[{"role":"user","content":"hi"}],"guided_json":{"type":"string"}}`, true},
		{`{"model":"m","messages":[{"role":"user","content":"hi","x_trace":"u1"}]}`, true},
		{`{"model":"m","messages":[{"role":"system","content":"sys","x_trace":"s1"},{"role":"user","content":"hi"}]}`, true},
		{`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"continuous_usage_stats":true}}`, true},
	} {
		ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1}
		_, refused := router.prepareProtocolRequest([]byte(tc.body), ctx)
		require.Nil(t, refused, tc.body)
		require.Equal(t, tc.bypass, ctx.CacheReadBypass, tc.body)
		require.Equal(t, tc.bypass, ctx.CacheWriteBypass, tc.body)
	}
}

func TestChatPassthroughDoesNotShareCachedAnswers(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	require.NoError(t, err)
	cfg.PreserveUnknownChatFields = true
	engine := routing.NewEngine(newParityRouter(t, cfg), routing.DefaultOptions)
	request := guardCacheRequest(llmprotocol.OpenAIChatV1, "__guarded__ weather", false)
	for _, tc := range []struct{ key, extension string }{
		{`"model":`, `"guided_json":{"type":"string"}`},
		{`"model":`, `"guided_json":{"type":"number"}`},
		{`"role":`, `"x_trace":"first"`},
		{`"role":`, `"x_trace":"second"`},
	} {
		extended := func() *routing.Request {
			req := request()
			req.Body = []byte(strings.Replace(string(req.Body), tc.key, tc.extension+","+tc.key, 1))
			return req
		}
		assertGuardDelivered(t, answerGuardedRequest(t, engine, extended, false, false), benignAnswer)
	}
	// Extensions must not populate the ordinary key. Plain requests still hit.
	assertGuardDelivered(t, answerGuardedRequest(t, engine, request, false, false), benignAnswer)
	assertGuardDelivered(t, answerGuardedRequest(t, engine, request, false, true), benignAnswer)
}

func TestResponseCacheSkipsToolOnlyReplyWithHeaderWarning(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	require.NoError(t, err)
	engine := routing.NewEngine(newParityRouter(t, cfg), routing.DefaultOptions)
	request := guardCacheRequest(llmprotocol.OpenAIChatV1, "__guarded__ __note__ weather", false)

	for attempt := range 2 {
		t.Run(fmt.Sprintf("request_%d", attempt+1), func(t *testing.T) {
			plan, err := engine.Plan(t.Context(), request())
			require.NoError(t, err)
			defer plan.Finish(nil)
			if reply := plan.Immediate; reply != nil {
				t.Fatalf("response path = %q, want a fresh response with its warning", reply.Header.Get(headers.VSRResponsePath))
			}
			out, err := engine.Respond(t.Context(), plan, &routing.UpstreamResponse{
				Status: 200, Header: routing.Header{{Name: "content-type", Value: "application/json"}},
				Body: strings.NewReader(chatWeatherReply),
			})
			require.NoError(t, err)
			require.Equal(t, headers.WarningGuard, out.Header.Get(headers.VSRWarnings))
			assertGuardDelivered(t, out, "call_weather")
		})
	}
}

// An upgrade changes the guarded partition even with the same config and a
// shared store. The upgraded router can still serve entries in its partition.
func TestResponseGuardCacheMissesPreUpgradeEntries(t *testing.T) {
	for _, mode := range []string{config.ResponseCacheModeExact, config.ResponseCacheModeSemantic} {
		t.Run(mode, func(t *testing.T) {
			provider, err := embedding.NewFuncProvider("test", 3, func(context.Context, string) ([]float32, error) {
				return []float32{1, 0, 0}, nil
			})
			if err != nil {
				t.Fatal(err)
			}
			backend := cache.NewInMemoryCache(cache.InMemoryCacheOptions{Enabled: true, MaxEntries: 16, SimilarityThreshold: 0.8, EmbeddingProvider: provider})
			t.Cleanup(func() { _ = backend.Close() })
			store := cache.NewLegacyBackendAdapter(backend, cache.InMemoryCacheType)
			service := cache.NewResponseCacheService(store, cache.DefaultResponseCacheServiceOptions())
			router := &OpenAIRouter{Config: &config.RouterConfig{}, Cache: backend, ResponseCache: service}
			decision := responseGuardDecision(jailbreakGuard(config.ResponseGuardAnnotate, ""))
			decision.Plugins = append(decision.Plugins, config.DecisionPlugin{
				Type: config.DecisionPluginResponseCache,
				Configuration: config.MustStructuredPayload(config.ResponseCachePluginConfig{
					Enabled: true, Mode: mode, Scope: "global",
				}),
			})
			request := func(id string) *RequestContext {
				return &RequestContext{
					RequestID: id, TraceContext: t.Context(), SourceFormat: llmprotocol.OpenAIChatV1,
					SemanticRequest: testNeutralRequest("test-model", "What color are the folders?"), VSRSelectedDecision: decision,
				}
			}
			prior := request("before-upgrade")
			identity, err := cacheIdentityForContext(prior)
			if err != nil {
				t.Fatal(err)
			}
			applyCacheIdentity(router.Config, prior, identity, nil)
			guardFingerprint, err := cache.FingerprintValue(requestResponseGuard(prior))
			if err != nil {
				t.Fatal(err)
			}
			previousService := cache.NewResponseCacheService(store, cache.DefaultResponseCacheServiceOptions())
			write := previousService.StoreExact
			if mode == config.ResponseCacheModeSemantic {
				write = previousService.StoreSemantic
			}
			for _, epoch := range []string{
				cache.CombineFingerprints("", guardFingerprint),
				cache.CombineFingerprints("", "assistant-tool-arguments-v1", guardFingerprint),
				cache.CombineFingerprints("", "grounding-coverage-v1", guardFingerprint),
				cache.CombineFingerprints("", "grounding-coverage-v2", guardFingerprint),
				cache.CombineFingerprints("", "every-choice-v3", guardFingerprint),
			} {
				prior.CacheIdentity.Partition.Epoch = epoch
				if err := write(t.Context(), cache.CacheWrite{
					Identity: prior.CacheIdentity, RequestID: prior.RequestID, ResponseBody: []byte(exactCacheHitBody), TTL: cache.DefaultTTL(),
				}); err != nil {
					t.Fatal(err)
				}
			}

			current := request("after-upgrade")
			if _, hit := router.handleCaching(current, decision.Name); hit {
				t.Fatal("the upgraded router served a pre-upgrade cache entry")
			}
			body := strings.Replace(exactCacheHitBody, "cached answer", "The folders are blue.", 1)
			router.updateResponseCache(current, []byte(body))
			response, hit := router.handleCaching(request("repeat"), decision.Name)
			if !hit || !strings.Contains(string(response.GetImmediateResponse().GetBody()), "The folders are blue.") {
				t.Fatalf("repeat = %v, %v, want the current cached answer", response, hit)
			}
		})
	}
}

// The cache keeps an answer the guard passed or noted in full, and never one
// it blocked or flagged only in x-vsr-warnings, which a hit does not carry.
func TestResponseGuardCacheSkipReason(t *testing.T) {
	for _, tc := range []struct {
		name      string
		jailbreak float32
		action    string
		want      string
	}{
		{"passed", 0.01, config.ResponseGuardBlock, ""},
		{"blocked", 0.95, config.ResponseGuardBlock, "response_guard_blocked"},
		{"flagged in the headers", 0.95, config.ResponseGuardAnnotate, "response_guard_annotated"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, ctx := newResponseStageRouter(t, newJailbreakDecider(tc.jailbreak), "", tc.action)
			guardAnswer(t, router, ctx, unsafeAnswer)
			if got := ctx.ResponseGuard.cacheSkipReason(); got != tc.want {
				t.Fatalf("cacheSkipReason() = %q, want %q", got, tc.want)
			}
		})
	}
	t.Run("noted", func(t *testing.T) {
		server, _ := newHallucinationDecider([]string{"450 meters"}, false)
		router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardAnnotate, true, ""))
		ctx.SourceFormat, ctx.TargetFormat = llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1
		body := []byte(strings.ReplaceAll(string(extProcResponseFixture(ctx.SourceFormat)), "hello", hallucinationAnswer))
		response, err := router.decodeClientResponse(body, ctx)
		require.NoError(t, err)
		plan := router.prepareResponsePolicy(ctx, response, body)
		require.Contains(t, string(plan.finalBody), "[Hallucination Warning]")
		if got := ctx.ResponseGuard.cacheSkipReason(); got != "" {
			t.Fatalf("cacheSkipReason() = %q for an answer whose warning is its note", got)
		}
	})
	t.Run("the noted answer could not be encoded", func(t *testing.T) {
		server, _ := newHallucinationDecider([]string{"450 meters"}, false)
		router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardAnnotate, true, ""))
		// This response has text for a note but lacks the ID required by the codec.
		plan := guardResponse(t, router, ctx, hallucinationAssistantResponse(hallucinationAnswer))
		assertDelivered(t, ctx, plan, headers.WarningHallucination)
		require.NotContains(t, string(plan.finalBody), "[Hallucination Warning]")
		require.Equal(t, "response_guard_annotated", ctx.ResponseGuard.cacheSkipReason())
	})
	if got := (*responseGuardRun)(nil).cacheSkipReason(); got != "" {
		t.Fatalf("cacheSkipReason() = %q without a guard", got)
	}
}
