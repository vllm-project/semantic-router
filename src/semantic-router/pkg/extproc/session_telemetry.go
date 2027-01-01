package extproc

import (
	"math"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/consts"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelpricing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

const routerCacheIdleBoundarySeconds = 300.0

type routerCacheAccounting struct {
	source                string
	estimatedCachedTokens int
	estimatedSavings      float64
	confidence            float64
}

// sessionTurnPricing looks up the active pricing for model from the router config
// and converts it to the sessiontelemetry value type.
func (r *OpenAIRouter) sessionTurnPricing(model string) sessiontelemetry.TurnPricing {
	if r.Config == nil {
		return sessiontelemetry.TurnPricing{}
	}
	p, ok := r.Config.GetFullModelPricing(model)
	if !ok {
		return sessiontelemetry.TurnPricing{}
	}
	return sessiontelemetry.TurnPricing{
		Currency:          p.Currency,
		PromptPer1M:       p.PromptPer1M,
		CompletionPer1M:   p.CompletionPer1M,
		CachedInputPer1M:  p.CachedInputPer1M,
		CacheWritePer1M:   p.CacheWritePer1M,
		CacheWrite1hPer1M: p.CacheWrite1hPer1M,
	}
}

// routerPromptCacheModels keeps the model that last served each
// prompt_cache_key, so cache affinity holds on whichever Router serves the
// key's next request.
var routerPromptCacheModels = newSessionMemo("prompt-cache-models", sessionMemoLimit, sessionMemoBytes)

// promptCacheModelTTL outlives the longest provider prompt cache.
const promptCacheModelTTL = time.Hour

func recordSessionLastModel(ctx *RequestContext) {
	if ctx.hostedToolExecution != nil {
		return // A hosted tool executor serves one call, not the session.
	}
	// An empty path is the primary upstream reply. Even blocked fallbacks
	// can report usage, so only recordServedFallback can switch models.
	if thread := ctx.responseThread; thread != nil && ctx.ResponsePath == "" {
		thread.served(ctx.backendModelForCandidate(ctx.RequestModel), time.Now())
	}
	sessiontelemetry.RecordLastModel(routingSessionStateKey(ctx), ctx.RequestModel)
	// A response-cache hit makes no provider call, so it must not refresh
	// provider cache affinity. Leave the prompt_cache_key's last model and the
	// warm set as the last real call left them, otherwise the next selection is
	// biased toward a model that only answered from cache.
	if ctx.VSRCacheHit {
		return
	}
	key := promptCacheKeyStateKey(ctx)
	sessiontelemetry.RecordLastModel(key, ctx.RequestModel)
	if key != "" && ctx.RequestModel != "" {
		routerPromptCacheModels.put(sessionMemoKey{id: key}, ctx.RequestModel, "", promptCacheModelTTL, time.Now())
	}
}

func recordSessionTurn(ctx *RequestContext, usage responseUsageMetrics, pricing sessiontelemetry.TurnPricing) {
	recordSessionTurnOutcome(ctx, usage, pricing)
	if ctx == nil {
		return
	}
	if usage.invalid {
		// The turn was served, so continuity follows its model even though
		// partial usage must not reach the session totals.
		recordSessionLastModel(ctx)
		return
	}
	if usage.promptTokens+usage.completionTokens <= 0 {
		return
	}
	recordSessionLastModel(ctx)
	accounting := estimateRouterCacheAccounting(ctx, usage, pricing)
	// Routing ownership follows the dispatch identity; protocol telemetry keeps
	// its own Chat fingerprint or Responses lineage without creating an owner.
	recordRouterSessionUsageFromContext(ctx, usage, pricing, accounting)
	recordRoutingMemoryUsage(ctx, usage, sessionTurnCost(usage, pricing))

	domain := consts.UnknownLabel
	if ctx.VSRSelectedCategory != "" {
		domain = ctx.VSRSelectedCategory
	}
	p := sessiontelemetry.TurnParams{
		RequestID:                   ctx.RequestID,
		Model:                       ctx.RequestModel,
		Domain:                      domain,
		PromptTokens:                usage.promptTokens,
		CachedPromptTokens:          usage.cachedPromptTokens,
		CacheWriteTokens:            usage.cacheWriteTokens,
		CacheWrite1hTokens:          usage.cacheWrite1hTokens,
		EstimatedCachedPromptTokens: accounting.estimatedCachedTokens,
		CompletionTokens:            usage.completionTokens,
		EstimatedCacheSavings:       accounting.estimatedSavings,
		CacheAccountingSource:       accounting.source,
		CacheAccountingConfidence:   accounting.confidence,
		Pricing:                     pricing,
		BilledCost:                  usage.billedCost,
		RoutingScope:                ctx.Routing.RecipeName(),
		SkipRoutingState:            true,
	}
	if state := ctx.ResponseObjectState; state != nil {
		if state.SessionTrackingID == "" {
			return
		}
		p.ResponseAPI = &sessiontelemetry.ResponseAPIInput{
			ConversationID:    state.ConversationID,
			SessionTrackingID: state.SessionTrackingID,
			HistoryLen:        len(state.ConversationHistory),
		}
	} else {
		userID := extractUserID(ctx)
		if userID == "" || ctx.SemanticRequest == nil || len(ctx.SemanticRequest.Messages) == 0 {
			return
		}
		msgs := make([]sessiontelemetry.ChatMessage, len(ctx.SemanticRequest.Messages))
		for i := range ctx.SemanticRequest.Messages {
			msgs[i] = sessiontelemetry.ChatMessage{
				Role:    string(ctx.SemanticRequest.Messages[i].Role),
				Content: semanticText(ctx.SemanticRequest.Messages[i].Content),
			}
		}
		p.Chat = &sessiontelemetry.ChatInput{UserID: userID, Messages: msgs}
	}
	sessiontelemetry.RecordTurn(p)
}

// promptCacheKeyStateKey scopes a client prompt_cache_key to the recipe, under
// a fixed component so it cannot collide with a session key.
func promptCacheKeyStateKey(ctx *RequestContext) string {
	if ctx == nil || ctx.SemanticRequest == nil || requestBypassesRouting(ctx) {
		return ""
	}
	return sessionKey(ctx, ctx.Routing.SessionScope(), "prompt_cache_key", ctx.SemanticRequest.PromptCacheKey)
}

// promptCacheKeyModel returns the model that last served this request's
// prompt_cache_key, on whichever Router: the shared state store's, which every
// response writes, before this Router's own, which only its own responses
// write. A preview reads its snapshot and leaves the live store alone.
func promptCacheKeyModel(ctx *RequestContext) string {
	key := promptCacheKeyStateKey(ctx)
	if key == "" {
		return ""
	}
	if ctx.learningPreview != nil {
		return ctx.learningPreview.lastModel(key).Model
	}
	if entry, ok := routerPromptCacheModels.getStored(sessionMemoKey{id: key}, promptCacheModelTTL, time.Now()); ok && entry.value != "" {
		return entry.value
	}
	model, _ := sessiontelemetry.GetLastModel(key)
	return model
}

// warmModels returns every model that served the request's session or its
// prompt_cache_key within the cache TTL, with the shorter idle age where both
// know a model.
func warmModels(ctx *RequestContext) map[string]time.Duration {
	if ctx == nil {
		return nil
	}
	var out map[string]time.Duration
	for _, key := range []string{routingSessionStateKey(ctx), promptCacheKeyStateKey(ctx)} {
		if key == "" {
			continue
		}
		var warm map[string]time.Duration
		if ctx.learningPreview != nil {
			warm = ctx.learningPreview.warmModels(key)
		} else {
			warm = sessiontelemetry.GetWarmModels(key, time.Time{})
		}
		for model, idle := range warm {
			if out == nil {
				out = make(map[string]time.Duration, len(warm))
			}
			if prev, ok := out[model]; !ok || idle < prev {
				out[model] = idle
			}
		}
	}
	return out
}

func recordRouterSessionUsageFromContext(
	ctx *RequestContext,
	usage responseUsageMetrics,
	pricing sessiontelemetry.TurnPricing,
	accounting routerCacheAccounting,
) {
	if ctx == nil || ctx.SessionID == "" || ctx.RequestModel == "" || requestBypassesRouting(ctx) {
		recordRouterLearningUsageFromContext(ctx, usage, pricing, accounting)
		return
	}
	sessiontelemetry.RecordSessionUsage(sessiontelemetry.SessionUsageParams{
		SessionID:                   routingSessionStateKey(ctx),
		Model:                       ctx.RequestModel,
		PromptTokens:                usage.promptTokens,
		CachedPromptTokens:          usage.cachedPromptTokens,
		CacheWriteTokens:            usage.cacheWriteTokens,
		CacheWrite5mTokens:          usage.cacheWrite5mTokens,
		CacheWrite1hTokens:          usage.cacheWrite1hTokens,
		EstimatedCachedPromptTokens: accounting.estimatedCachedTokens,
		CompletionTokens:            usage.completionTokens,
		Cost:                        sessionTurnCost(usage, pricing),
		EstimatedCacheSavings:       accounting.estimatedSavings,
		CacheAccountingSource:       accounting.source,
		CacheReported:               usageReportsCache(usage),
		CacheReadsOnly:              usageReportsCacheReadsOnly(usage),
		LastCall:                    lastCallUsage(usage),
		Apart:                       ctx.protectionKeyApart,
		Timestamp:                   time.Now(),
	})
	recordRouterLearningUsageFromContext(ctx, usage, pricing, accounting)
}

func recordRouterLearningUsageFromContext(
	ctx *RequestContext,
	usage responseUsageMetrics,
	pricing sessiontelemetry.TurnPricing,
	accounting routerCacheAccounting,
) {
	if ctx == nil || ctx.RequestModel == "" {
		return
	}
	stateKey := protectionSessionStateKey(ctx)
	if stateKey == "" || stateKey == routingSessionStateKey(ctx) {
		return
	}
	sessiontelemetry.RecordSessionUsage(sessiontelemetry.SessionUsageParams{
		SessionID:                   stateKey,
		Model:                       ctx.RequestModel,
		PromptTokens:                usage.promptTokens,
		CachedPromptTokens:          usage.cachedPromptTokens,
		CacheWriteTokens:            usage.cacheWriteTokens,
		CacheWrite5mTokens:          usage.cacheWrite5mTokens,
		CacheWrite1hTokens:          usage.cacheWrite1hTokens,
		EstimatedCachedPromptTokens: accounting.estimatedCachedTokens,
		CompletionTokens:            usage.completionTokens,
		Cost:                        sessionTurnCost(usage, pricing),
		EstimatedCacheSavings:       accounting.estimatedSavings,
		CacheAccountingSource:       accounting.source,
		CacheReported:               usageReportsCache(usage),
		CacheReadsOnly:              usageReportsCacheReadsOnly(usage),
		LastCall:                    lastCallUsage(usage),
		Timestamp:                   time.Now(),
	})
}

// lastCallUsage is what the turn's cache receipt holds when its counts sum
// several calls: the last call's usage, or no cache counts when that is not
// known. It is nil for a turn of one call, whose own counts the receipt holds.
func lastCallUsage(usage responseUsageMetrics) *sessiontelemetry.CallUsage {
	if !usage.cacheCountsAggregated {
		return nil
	}
	if usage.lastCall == nil {
		return &sessiontelemetry.CallUsage{}
	}
	call := *usage.lastCall
	return &sessiontelemetry.CallUsage{
		Usage: modelpricing.Usage{
			PromptTokens:       call.promptTokens,
			CachedInputTokens:  call.cachedPromptTokens,
			CacheWriteTokens:   call.cacheWriteTokens,
			CacheWrite5mTokens: call.cacheWrite5mTokens,
			CacheWrite1hTokens: call.cacheWrite1hTokens,
			CompletionTokens:   call.completionTokens,
		},
		CacheReported:  usageReportsCache(call),
		CacheReadsOnly: usageReportsCacheReadsOnly(call),
	}
}

// usageReportsCache is true when the backend counted cache reads or writes,
// so a zero is a cold cache rather than an unknown one.
func usageReportsCache(usage responseUsageMetrics) bool {
	return usage.cachedPromptTokensReported || usage.cacheWriteTokensReported
}

// usageReportsCacheReadsOnly is true when the backend counted cache reads and
// left the cache-write count out, as prefix caching does. An aggregate of
// several calls cannot tell an omitted count from a zero, so it is never
// reads-only.
func usageReportsCacheReadsOnly(usage responseUsageMetrics) bool {
	return usage.cachedPromptTokensReported && !usage.cacheWriteTokensReported && !usage.cacheCountsAggregated
}

func estimateRouterCacheAccounting(
	ctx *RequestContext,
	usage responseUsageMetrics,
	pricing sessiontelemetry.TurnPricing,
) routerCacheAccounting {
	if usage.promptTokens <= 0 {
		return routerCacheAccounting{source: "no_prompt_tokens"}
	}
	if usage.cachedPromptTokensReported {
		return routerCacheAccounting{source: "backend_reported", confidence: 1.0}
	}
	if ctx == nil || ctx.SessionID == "" {
		return routerCacheAccounting{source: "missing_session"}
	}
	if ctx.RequestModel == "" {
		return routerCacheAccounting{source: "missing_request_model"}
	}
	if ctx.PreviousModel == "" {
		return routerCacheAccounting{source: "missing_previous_model"}
	}
	if ctx.PreviousModel != ctx.RequestModel {
		return routerCacheAccounting{source: "switch_checkout", confidence: 1.0}
	}
	if ctx.SessionIdleKnown && ctx.SessionIdleSeconds >= routerCacheIdleBoundarySeconds {
		return routerCacheAccounting{source: "idle_boundary", confidence: 0.8}
	}
	if ctx.HistoryTokenCount <= 0 {
		return routerCacheAccounting{source: "no_history"}
	}

	warmth := ctx.CacheWarmthEstimate
	confidence := 0.65
	if warmth <= 0 {
		warmth = 0.5
		confidence = 0.35
	}
	warmth = clampFloat64(warmth, 0, 1)
	reusablePrompt := minInt(usage.promptTokens, ctx.HistoryTokenCount)
	estimatedCached := clampCachedPromptTokensInt(usage.promptTokens, int(math.Round(float64(reusablePrompt)*warmth)))
	return routerCacheAccounting{
		source:                "router_estimated",
		estimatedCachedTokens: estimatedCached,
		estimatedSavings:      estimatedCacheSavings(estimatedCached, pricing),
		confidence:            confidence,
	}
}

func estimatedCacheSavings(tokens int, pricing sessiontelemetry.TurnPricing) float64 {
	if tokens <= 0 || pricing.PromptPer1M <= 0 {
		return 0
	}
	delta := pricing.PromptPer1M - pricing.EffectiveCachedInputPer1M()
	if delta <= 0 {
		return 0
	}
	return float64(tokens) * delta / 1_000_000.0
}

func clampFloat64(value, minValue, maxValue float64) float64 {
	return math.Max(minValue, math.Min(maxValue, value))
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// sessionTurnCost is the turn's cost: the provider's charge when its usage
// reported one, else the usage at pricing.
func sessionTurnCost(usage responseUsageMetrics, pricing sessiontelemetry.TurnPricing) float64 {
	if usage.billedCost != nil {
		return *usage.billedCost
	}
	if !pricing.IsConfigured() {
		return 0
	}
	return modelpricing.Cost(modelPricingUsage(usage), pricing)
}

// maybeEmitTransitionEvent records a ModelTransitionEvent on model change.
// Must be called after ctx.TTFTSeconds and ctx.CacheWarmthEstimate are set.
func maybeEmitTransitionEvent(ctx *RequestContext) {
	if ctx == nil || ctx.SessionID == "" || ctx.RequestModel == "" {
		return
	}
	if ctx.PreviousModel == "" || ctx.PreviousModel == ctx.RequestModel {
		return
	}

	evt := sessiontelemetry.ModelTransitionEvent{
		SessionID:           ctx.SessionID,
		TurnIndex:           ctx.TurnIndex,
		FromModel:           ctx.PreviousModel,
		ToModel:             ctx.RequestModel,
		TTFTMs:              ctx.TTFTSeconds * 1000,
		CacheWarmthEstimate: ctx.CacheWarmthEstimate,
		PreviousResponseID:  ctx.PreviousResponseID,
		Timestamp:           time.Now(),
	}
	sessiontelemetry.RecordTransition(evt)
	metrics.RecordSessionModelTransition(evt.FromModel, evt.ToModel)
	metrics.RecordCacheWarmthEstimate(evt.ToModel, evt.CacheWarmthEstimate)
	logging.ComponentDebugEvent("session", "model_transition", map[string]interface{}{
		"session_id":            evt.SessionID,
		"turn_index":            evt.TurnIndex,
		"from_model":            evt.FromModel,
		"to_model":              evt.ToModel,
		"ttft_ms":               evt.TTFTMs,
		"cache_warmth_estimate": evt.CacheWarmthEstimate,
	})
}
