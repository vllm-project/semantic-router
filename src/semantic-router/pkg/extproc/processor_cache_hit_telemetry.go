package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func (r *OpenAIRouter) reportCacheHitTelemetry(
	ctx *RequestContext,
	cachedBody []byte,
) {
	if r == nil || ctx == nil {
		return
	}
	semanticResponse, err := r.decodeClientResponse(cachedBody, ctx)
	if err != nil {
		logging.ComponentWarnEvent("extproc", "cache_hit_response_decode_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"error":      err.Error(),
		})
		return
	}
	usage := responseUsageFromSemanticUsage(semanticResponse.Usage)
	totalTokens := responseUsageTotal(usage)
	if totalTokens > 0 {
		// A response-cache hit makes no provider call, so the cached body's
		// original charge must not be re-added to the routing session. Record
		// the delivered turn and its token totals on a cost-neutral usage, so
		// session accounting matches the Replay side, which already forces the
		// hit's cost to 0 (see buildCacheHitReplayUsage).
		recordSessionTurn(ctx, cacheHitSessionUsage(usage), sessiontelemetry.TurnPricing{})
	}
	// The hit made no provider call, so it adds no model-completion latency
	// sample; the lookup time is in llm_response_cache_operation_duration_seconds.
	recordModelUsageTokens(ctx.RequestModel, usage)

	replayUsage := r.buildCacheHitReplayUsage(ctx, usage)
	r.updateRouterReplayUsageCost(ctx, replayUsage)
	// The lookup latency belongs to the cache, not the model, so do not pass it
	// as a model latency sample: router learning must not conclude the backend
	// answered at cache-lookup speed on a hit.
	r.observeRouterLearningUsageTelemetry(
		ctx,
		0,
		usage,
		replayUsage,
	)
	logging.LogEvent("llm_usage", map[string]interface{}{
		"request_id":        ctx.RequestID,
		"model":             ctx.RequestModel,
		"prompt_tokens":     usage.promptTokens,
		"completion_tokens": usage.completionTokens,
		"total_tokens":      totalTokens,
		"cost":              0.0,
		"from_cache":        true,
		"cache_hit":         true,
	})
}

// cacheHitSessionUsage returns the turn usage to record for a response-cache
// hit: the cached body's usage with the provider's billed cost cleared, because
// the hit made no provider call and must not re-charge the routing session.
// This is the session-accounting counterpart to buildCacheHitReplayUsage, which
// forces the Replay cost to 0 for the same reason. responseUsageMetrics is a
// value type, so the caller's usage, used for token telemetry and the Replay
// path, is left unchanged.
func cacheHitSessionUsage(usage responseUsageMetrics) responseUsageMetrics {
	usage.billedCost = nil
	return usage
}

func (r *OpenAIRouter) buildCacheHitReplayUsage(
	ctx *RequestContext,
	usage responseUsageMetrics,
) routerreplay.UsageCost {
	replayUsage := r.buildReplayUsageCost(ctx, usage)
	// The cached body's usage describes the original provider request; this
	// hit made no provider request, so it has no provider prompt-cache cost.
	replayUsage.ProviderCache = nil
	replayUsage.ActualCost = replayFloat64Ptr(0)
	if replayUsage.CostAccounting != nil {
		replayUsage.CostAccounting.CostSource = ""
		// Nor did a gateway charge the hit for the call its cached reply reports.
		replayUsage.CostAccounting.ReportedCharge, replayUsage.CostAccounting.ReportedChargeUnit = nil, ""
	}
	if replayUsage.BaselineCost != nil {
		replayUsage.CostSavings = replayFloat64Ptr(*replayUsage.BaselineCost)
	}
	return replayUsage
}
