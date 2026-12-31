package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// failoverRouter serves a ladder whose three Claude models share one gateway
// backend and whose two others share another, with the session policy's
// failover on or off.
func failoverRouter(t *testing.T, failover bool) *OpenAIRouter {
	t.Helper()
	anthropic := config.ModelParams{PreferredEndpoints: []string{"gateway-anthropic"}, APIFormat: "anthropic.messages.v1"}
	openai := config.ModelParams{PreferredEndpoints: []string{"gateway"}, APIFormat: "openai.chat.v1"}
	cfg := &config.RouterConfig{BackendModels: config.BackendModels{
		DefaultModel: "sonnet",
		ModelConfig: map[string]config.ModelParams{
			"haiku": anthropic, "sonnet": anthropic, "opus": anthropic, "gemini": openai, "gpt": openai,
		},
		VLLMEndpoints: []config.VLLMEndpoint{
			{Name: "gateway-anthropic", Address: "127.0.0.1", Port: 8001, ProviderProfileName: "anthropic"},
			{Name: "gateway", Address: "127.0.0.1", Port: 8002, ProviderProfileName: "openai"},
		},
		ProviderProfiles: map[string]config.ProviderProfile{
			"anthropic": {Type: "anthropic", BaseURL: "http://127.0.0.1:8001"},
			"openai":    {Type: "openai", BaseURL: "http://127.0.0.1:8002"},
		},
	}}
	enabled := true
	cfg.RouterLearning.Protection.SessionPolicy = &config.SessionPolicyConfig{
		Enabled: &enabled, Failover: config.SessionFailoverConfig{Enabled: &failover},
	}
	policy := fallback.DefaultEnabledPolicy()
	policy.RetryableStatusCodes = append(policy.RetryableStatusCodes, http.StatusInternalServerError)
	return &OpenAIRouter{
		Config: cfg, CredentialResolver: newTestCredentialResolver(cfg),
		FallbackOrchestrator: fallback.NewOrchestrator(policy, fallback.NewBackendCircuitBreaker(policy.CircuitBreaker)),
	}
}

// failoverContext is a request routed to Sonnet, the decision's ladder in its
// order: Sonnet, Opus and Haiku on the Anthropic route, then Gemini and GPT.
func failoverContext(router *OpenAIRouter, session string) *RequestContext {
	ctx := testFallbackRequestContext("sonnet", nil)
	ctx.VSREligibleModelRefs = []config.ModelRef{
		{Model: "sonnet", Rung: 1},
		{Model: "opus", Rung: 2},
		{Model: "haiku", Rung: 0},
		{Model: "gemini", Rung: 1},
		{Model: "gpt", Rung: 2},
	}
	if session != "" {
		ctx.routingMemory = &routingMemoryRequest{
			key: sessionMemoKey{id: session}, policy: router.Config.RouterLearning.Protection.EffectiveSessionPolicy(),
			memory: &sessionpolicy.Memory{V: sessionpolicy.Version},
		}
	}
	return ctx
}

// After the Anthropic route answers Sonnet with an empty 500, the same request
// would fail on Opus and Haiku too: the failover tries Gemini, the other
// vendor's model at Sonnet's rung, before them. Without it the chain keeps
// the decision's order.
func TestAFailoverTriesAnotherVendorFirst(t *testing.T) {
	for failover, want := range map[bool]string{true: "gemini", false: "opus"} {
		router := failoverRouter(t, failover)
		session := &routingSession{router: router, ctx: failoverContext(router, t.Name()), clientHeader: routing.Header{
			{Name: ":method", Value: "POST"}, {Name: ":path", Value: "/v1/chat/completions"}, {Name: "content-type", Value: "application/json"},
		}}
		step, err := session.Fallback().Next(context.Background(), routing.Outcome{Route: "sonnet", Status: http.StatusInternalServerError, Duration: time.Millisecond})
		require.NoError(t, err)
		require.NotNil(t, step.Call, "failover %v", failover)
		require.Equal(t, want, step.Call.Route, "failover %v", failover)
		require.Equal(t, failover, session.ctx.routingMemory.memory.Avoiding("gateway-anthropic", time.Now()))
	}
}

// After the server error the session keeps off the Anthropic route for the
// cool-down: a selection of Sonnet moves to Gemini, the session's pending
// decision follows it, the model an instruction was held on is not put back,
// and Replay records it. Once the cool-down ends, Sonnet stands again.
func TestASessionKeepsOffAFailedVendorForItsCooldown(t *testing.T) {
	router := failoverRouter(t, true)
	ctx := failoverContext(router, t.Name())
	record := &fallback.ExecutionRecord{}
	failed := func(backend string, status int, retryable bool) {
		record.Attempts = append(record.Attempts, fallback.AttemptOutcome{Model: "sonnet", Backend: backend, StatusCode: status, Retryable: retryable})
		router.noteFailedVendor(ctx, record)
	}
	failed("gateway", http.StatusTooManyRequests, true)
	failed("gateway", http.StatusInternalServerError, false)
	require.Empty(t, ctx.routingMemory.memory.Avoids, "only a server error the fallback retries starts a cool-down")
	require.Nil(t, sessionFailoverForReplay(ctx), "Replay records no failover that did nothing")
	failed("gateway-anthropic", http.StatusInternalServerError, true)
	router.noteFailedVendor(ctx, record)

	sonnet := ctx.VSREligibleModelRefs[0]
	moved := router.moveOffFailedVendor(ctx, &sonnet, ctx.VSREligibleModelRefs)
	require.Equal(t, "gemini", moved.Model)
	require.Equal(t, "gemini", ctx.VSRSelectedCandidate.Model)
	require.True(t, router.heldModelCoolsDown(ctx, config.ModelRef{Model: "sonnet"}))
	require.False(t, router.heldModelCoolsDown(ctx, config.ModelRef{Model: "gpt"}))

	trace := sessionFailoverForReplay(ctx)
	require.Equal(t, map[string]interface{}{"vendor": "gateway-anthropic", "from": "sonnet", "to": "gemini"}, trace["moved"])
	require.Len(t, trace["avoided"], 1)

	ctx.routingMemory.memory.Avoids[0].Until = time.Now().Add(-time.Second).Unix()
	require.Equal(t, "sonnet", router.moveOffFailedVendor(ctx, &sonnet, ctx.VSREligibleModelRefs).Model)
	require.False(t, router.heldModelCoolsDown(ctx, config.ModelRef{Model: "sonnet"}))
}

// The session policy's failover config is checked, and its cool-down
// defaults to ten minutes.
func TestTheFailoverConfigIsChecked(t *testing.T) {
	for policy, want := range map[string]string{
		"{enabled: true, failover: {enabled: true}}":                          "",
		"{enabled: true, failover: {enabled: true, cooldown_seconds: 0}}":     "",
		"{enabled: true, failover: {enabled: true, cooldown_seconds: 90000}}": "failover.cooldown_seconds must be within [0, 86400]",
		"{enabled: true, failover: {enabled: true, after: 500}}":              "session_policy.failover.after",
	} {
		cfg, err := config.ParseYAMLBytes([]byte(sessionMemoryConfig(t, policy)))
		if want != "" {
			require.ErrorContains(t, err, want, policy)
			continue
		}
		require.NoError(t, err, policy)
		resolved := cfg.RouterLearning.Protection.EffectiveSessionPolicy()
		require.True(t, resolved.Failover, policy)
		if policy == "{enabled: true, failover: {enabled: true}}" {
			require.Equal(t, 10*time.Minute, resolved.FailoverCooldown)
		}
	}
}

// withPublishers names each model's publisher, and adds GPT mini on the
// gateway backend with GPT and Gemini.
func withPublishers(router *OpenAIRouter) {
	router.Config.ModelConfig["gpt-mini"] = router.Config.ModelConfig["gpt"]
	for model, publisher := range map[string]string{
		"haiku": "Anthropic", "sonnet": "Anthropic", "opus": "Anthropic", "gemini": "Google", "gpt": "OpenAI", "gpt-mini": "OpenAI",
	} {
		params := router.Config.ModelConfig[model]
		params.Publisher = publisher
		router.Config.ModelConfig[model] = params
	}
}

// A model's vendor is its card's publisher: one GPT 500 keeps the session
// off OpenAI only, though Gemini shares GPT's gateway backend, and the
// request's fallback tries Gemini and the Claude models before GPT mini.
func TestAServerErrorKeepsTheSessionOffItsPublisherOnly(t *testing.T) {
	router := failoverRouter(t, true)
	withPublishers(router)
	ctx := failoverContext(router, t.Name())
	ctx.VSREligibleModelRefs = []config.ModelRef{
		{Model: "gpt", Rung: 2},
		{Model: "gpt-mini", Rung: 1},
		{Model: "opus", Rung: 2},
		{Model: "gemini", Rung: 1},
		{Model: "sonnet", Rung: 1},
		{Model: "haiku", Rung: 0},
	}
	record := &fallback.ExecutionRecord{Attempts: []fallback.AttemptOutcome{
		{Model: "gpt", Backend: "gateway", Publisher: "OpenAI", StatusCode: http.StatusInternalServerError, Retryable: true},
	}}

	var order []string
	for _, index := range router.failoverOrder(ctx, record) {
		order = append(order, ctx.VSREligibleModelRefs[index].Model)
	}
	require.Equal(t, []string{"opus", "gemini", "sonnet", "haiku", "gpt", "gpt-mini"}, order)

	router.noteFailedVendor(ctx, record)
	now := time.Now()
	require.True(t, ctx.routingMemory.memory.Avoiding("OpenAI", now))
	for _, vendor := range []string{"Google", "Anthropic", "gateway"} {
		require.False(t, ctx.routingMemory.memory.Avoiding(vendor, now), vendor)
	}
	for model, want := range map[string]string{"gemini": "gemini", "sonnet": "sonnet", "gpt-mini": "gemini", "gpt": "opus"} {
		var selected config.ModelRef
		for _, ref := range ctx.VSREligibleModelRefs {
			if ref.Model == model {
				selected = ref
			}
		}
		require.Equal(t, want, router.avoidFailedVendor(ctx, &selected, ctx.VSREligibleModelRefs).Model, model)
	}
}

// Of the models a failover asks next, one whose window holds the client's whole
// output limit comes before one that has to lower it. Another vendor's models
// still come before the failed one's.
func TestAFailoverPrefersAModelThatHoldsTheLimit(t *testing.T) {
	router := failoverRouter(t, true)
	withPublishers(router)
	ctx := failoverContext(router, t.Name())
	for model, window := range map[string]int{"sonnet": 1_000_000, "opus": 40_000, "haiku": 200_000, "gemini": 40_000, "gpt": 400_000} {
		params := router.Config.ModelConfig[model]
		params.ContextWindowSize = window
		router.Config.ModelConfig[model] = params
	}
	record := &fallback.ExecutionRecord{Attempts: []fallback.AttemptOutcome{
		{Model: "sonnet", Backend: "gateway-anthropic", Publisher: "Anthropic", StatusCode: http.StatusInternalServerError, Retryable: true},
	}}
	for limit, want := range map[int64][]string{
		8_000:  {"gemini", "gpt", "sonnet", "opus", "haiku"},
		64_000: {"gpt", "gemini", "sonnet", "haiku", "opus"},
	} {
		ctx.SemanticRequest.Sampling.MaxOutputTokens = &limit
		var order []string
		for _, index := range router.failoverOrder(ctx, record) {
			order = append(order, ctx.VSREligibleModelRefs[index].Model)
		}
		require.Equal(t, want, order, "limit %d", limit)
	}
}

// A model whose card names no publisher counts its primary backend.
func TestAModelWithoutAPublisherCountsItsBackend(t *testing.T) {
	router := failoverRouter(t, true)
	withPublishers(router)
	params := router.Config.ModelConfig["haiku"]
	params.Publisher = ""
	router.Config.ModelConfig["haiku"] = params
	ctx := failoverContext(router, t.Name())
	router.noteFailedVendor(ctx, &fallback.ExecutionRecord{Attempts: []fallback.AttemptOutcome{{Model: "haiku", Backend: "gateway-anthropic", StatusCode: http.StatusBadGateway, Retryable: true}}})
	require.True(t, ctx.routingMemory.memory.Avoiding("gateway-anthropic", time.Now()))
	require.False(t, ctx.routingMemory.memory.Avoiding("Anthropic", time.Now()))
}

// Adapter names are not unique across cards. A 504 from base-b's "shared"
// adapter keeps the session off base-b's publisher, or, when neither card
// names one, off base-b's backend, and not off base-a's, which declares an
// adapter of the same name: base-a's adapter ranks first in the fallback's
// order, and a selection of base-b's moves to it.
func TestAnAttemptCountsTheCardThatServedIt(t *testing.T) {
	for _, publishers := range []bool{true, false} {
		router := failoverRouter(t, true)
		for base, from := range map[string]string{"base-a": "sonnet", "base-b": "gpt"} {
			params := router.Config.ModelConfig[from]
			params.LoRAs = []config.LoRAAdapter{{Name: "shared"}}
			if publishers {
				params.Publisher = "Publisher of " + base
			}
			router.Config.ModelConfig[base] = params
		}
		ctx := failoverContext(router, t.Name())
		ctx.RequestModel, ctx.VSRSelectedModel = "shared", "shared"
		ctx.VSREligibleModelRefs = []config.ModelRef{{Model: "base-b", LoRAName: "shared", Rung: 1}, {Model: "base-a", LoRAName: "shared", Rung: 1}}
		ctx.VSRSelectedCandidate = &config.ModelRef{Model: "base-b", LoRAName: "shared", Rung: 1}
		session := &routingSession{router: router, ctx: ctx, clientHeader: routing.Header{
			{Name: ":method", Value: "POST"}, {Name: ":path", Value: "/v1/chat/completions"}, {Name: "content-type", Value: "application/json"},
		}}
		_, err := session.Fallback().Next(context.Background(), routing.Outcome{
			Route: "shared", Status: http.StatusGatewayTimeout, Body: []byte(`{"error":{"message":"timed out"}}`), Duration: time.Millisecond,
		})
		require.NoError(t, err, "publishers %v", publishers)

		failed, other := "Publisher of base-b", "Publisher of base-a"
		if !publishers {
			failed, other = "gateway", "gateway-anthropic"
		}
		now := time.Now()
		require.True(t, ctx.routingMemory.memory.Avoiding(failed, now), "publishers %v", publishers)
		require.False(t, ctx.routingMemory.memory.Avoiding(other, now), "publishers %v", publishers)
		require.Equal(t, []int{1, 0}, router.failoverOrder(ctx, ctx.FallbackRecord), "publishers %v", publishers)
		selected := ctx.VSREligibleModelRefs[0]
		require.Equal(t, "base-a", router.avoidFailedVendor(ctx, &selected, ctx.VSREligibleModelRefs).Model, "publishers %v", publishers)
		require.True(t, router.heldModelCoolsDown(ctx, ctx.VSREligibleModelRefs[0]), "publishers %v", publishers)
		require.False(t, router.heldModelCoolsDown(ctx, ctx.VSREligibleModelRefs[1]), "publishers %v", publishers)

		attempt, err := json.Marshal(ctx.FallbackRecord.Attempts[0])
		require.NoError(t, err)
		if publishers {
			require.Contains(t, string(attempt), `"publisher":"Publisher of base-b"`, "Replay's execution record names the attempt's publisher")
		} else {
			require.NotContains(t, string(attempt), `"publisher"`)
		}
	}
}
