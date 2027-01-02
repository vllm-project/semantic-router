package extproc

import (
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

type responseUsageMetrics struct {
	promptTokens               int
	promptTokensReported       bool
	cachedPromptTokens         int
	cachedPromptTokensReported bool
	cacheWriteTokens           int
	cacheWriteTokensReported   bool
	cacheWrite5mTokens         int
	cacheWrite5mTokensReported bool
	cacheWrite1hTokens         int
	cacheWrite1hTokensReported bool
	completionTokens           int
	completionTokensReported   bool
	totalTokens                int
	totalTokensReported        bool
	// billedCost is the provider's own charge for the call, nil when its
	// usage reported none.
	billedCost *float64
	// reasoningTokens are the output tokens the usage says went to
	// reasoning, 0 when it reports none.
	reasoningTokens int
	invalid         bool
	invalidReason   string
	// cacheCountsAggregated marks counts summed over several calls, where an
	// omitted cache field and a zero look the same.
	cacheCountsAggregated bool
}

func responseUsageTotal(usage responseUsageMetrics) int {
	if usage.totalTokens > 0 {
		return usage.totalTokens
	}
	return usage.promptTokens + usage.completionTokens
}

func responseUsageHasPricableBreakdown(usage responseUsageMetrics) bool {
	componentTotal := usage.promptTokens + usage.completionTokens
	componentsReported := usage.promptTokensReported && usage.completionTokensReported
	// Preserve the internal metrics seam for older callers that construct a
	// positive breakdown directly. Wire accounting additionally retains field
	// presence so an explicit 0/0 is authoritative while omitted fields are not.
	if !componentsReported && componentTotal <= 0 {
		return false
	}
	return !usage.totalTokensReported || usage.totalTokens == componentTotal
}

func recordModelUsageTokens(model string, usage responseUsageMetrics) {
	if model == "" {
		return
	}
	if responseUsageHasPricableBreakdown(usage) {
		metrics.RecordModelTokensDetailed(
			model,
			float64(usage.promptTokens),
			float64(usage.completionTokens),
		)
		return
	}
	if totalTokens := responseUsageTotal(usage); totalTokens > 0 {
		metrics.RecordModelTokens(model, float64(totalTokens))
	}
}

// =====================================================================
// NON-STREAMING
// =====================================================================

func (r *OpenAIRouter) reportNonStreamingUsage(
	ctx *RequestContext,
	completionLatency time.Duration,
	usage responseUsageMetrics,
) {
	pricing := r.sessionTurnPricing(ctx.RequestModel)
	if ctx.LooperStreamingActive {
		// Aggregate usage spans panel and final calls with potentially different rates.
		pricing = sessiontelemetry.TurnPricing{}
	}
	recordSessionTurnOutcome(ctx, usage, pricing)
	if usage.invalid {
		usage = responseUsageMetrics{}
	}
	totalTokens := responseUsageTotal(usage)

	if r.RateLimiter != nil && ctx.RateLimitCtx != nil {
		r.RateLimiter.Report(*ctx.RateLimitCtx, ratelimit.TokenUsage{
			InputTokens:  usage.promptTokens,
			OutputTokens: usage.completionTokens,
			TotalTokens:  totalTokens,
		})
	}

	if totalTokens > 0 {
		recordSessionTurn(ctx, usage, pricing)
	} else if responseUsageHasPricableBreakdown(usage) {
		endSessionHold(ctx, false) // the provider counted, and counted nothing
	}

	if ctx.RequestModel == "" {
		return
	}

	inflight.End(ctx.InflightModel, ctx.InflightToken)
	ctx.InflightToken = 0

	// A buffered Looper fallback settles usage across its panel and final call.
	// That aggregate belongs to the request, not to the final model's metrics.
	if !ctx.LooperStreamingActive {
		recordModelUsageTokens(ctx.RequestModel, usage)
		metrics.RecordModelCompletionLatency(ctx.RequestModel, completionLatency.Seconds())
		if usage.completionTokens > 0 {
			timePerToken := completionLatency.Seconds() / float64(usage.completionTokens)
			metrics.RecordModelResponseDurationPerOutputToken(ctx.RequestModel, timePerToken)
			logging.Debugf("Updating TPOT cache for model: %q, TPOT: %.4f", ctx.RequestModel, timePerToken)
			latency.UpdateTPOT(ctx.RequestModel, timePerToken)
		}
		metrics.RecordModelWindowedRequest(
			ctx.RequestModel,
			completionLatency.Seconds(),
			int64(usage.promptTokens),
			int64(usage.completionTokens),
		)
	}
	replayUsage := r.recordResponseCost(ctx, completionLatency, usage)
	r.settleRequestSpend(ctx, &replayUsage)
	r.updateRouterReplayUsageCost(ctx, replayUsage)
	r.observeRouterLearningUsageTelemetry(ctx, completionLatency, usage, replayUsage)
	r.keepPromptWarm(ctx, usage)
}

// calibrateTokenEstimator has the backend's count of a request teach the Router how many
// bytes a token takes: of text, and for context compression of the request's JSON.
func (r *OpenAIRouter) calibrateTokenEstimator(ctx *RequestContext, actualPromptTokens int) {
	if r == nil || ctx == nil || ctx.responseGroundingRequest == nil || actualPromptTokens <= 0 {
		return
	}
	sent := llmprotocol.EstimateInput(ctx.responseGroundingRequest)
	if sent.HasNonText {
		return
	}
	model := calibrationTargetModel(ctx)
	if ctx.LooperStreamingActive && model == "" {
		return
	}
	if model != "" && r.isVirtualCalibrationModel(model, ctx) {
		return
	}
	classifier := r.classifierForRequest(ctx)
	if classifier == nil {
		return
	}

	if countedTextOnly(ctx, sent) {
		classifier.ObserveTokenUsage("", sent.TextBytes, actualPromptTokens)
		if model != "" {
			classifier.ObserveTokenUsage("model:"+model, sent.TextBytes, actualPromptTokens)
		}
		if category := tokenCalibrationCategory(ctx); category != "" {
			classifier.ObserveTokenUsage(category, sent.TextBytes, actualPromptTokens)
		}
	}
	if compressionCategory := contextCompressionTokenCalibrationCategoryForModel(ctx, model); compressionCategory != "" {
		classifier.ObserveTokenUsage(
			compressionCategory,
			len(cacheRequestBodyForContext(ctx)),
			actualPromptTokens,
		)
	}
}

func calibrationTargetModel(ctx *RequestContext) string {
	if ctx == nil {
		return ""
	}
	if ctx.LooperStreamingActive {
		return firstNonEmpty(strings.TrimSpace(ctx.LooperTargetModel), strings.TrimSpace(ctx.VSRSelectedModel))
	}
	return firstNonEmpty(strings.TrimSpace(ctx.VSRSelectedModel), strings.TrimSpace(ctx.RequestModel))
}

func (r *OpenAIRouter) isVirtualCalibrationModel(model string, ctx *RequestContext) bool {
	trimmed := strings.TrimSpace(model)
	if trimmed == "" {
		return true
	}
	if strings.EqualFold(trimmed, "auto") {
		return true
	}
	if r != nil && r.Config != nil && r.Config.IsEntrypointModelName(trimmed) {
		return true
	}
	if ctx != nil && ctx.LooperStreamingActive {
		if ctx.LooperTargetModel != "" && trimmed != strings.TrimSpace(ctx.LooperTargetModel) {
			return true
		}
		if strings.TrimSpace(ctx.RequestModel) != "" &&
			trimmed == strings.TrimSpace(ctx.RequestModel) &&
			trimmed != strings.TrimSpace(ctx.LooperTargetModel) &&
			trimmed != strings.TrimSpace(ctx.VSRSelectedModel) {
			return true
		}
	}
	return false
}

func contextCompressionTokenCalibrationCategory(ctx *RequestContext) string {
	return contextCompressionTokenCalibrationCategoryForModel(ctx, calibrationTargetModel(ctx))
}

func contextCompressionTokenCalibrationCategoryForModel(ctx *RequestContext, targetModel string) string {
	if ctx == nil || ctx.ContextCompressionRevision == "" {
		return ""
	}
	model := strings.TrimSpace(targetModel)
	if model == "" {
		model = strings.TrimSpace(ctx.VSRSelectedModel)
	}
	if model == "" {
		model = strings.TrimSpace(ctx.RequestModel)
	}
	if model == "" || strings.EqualFold(model, "auto") {
		return ""
	}
	return "context_compression:" + model
}

// countedTextOnly reports whether what the backend counted is text that people write, and
// nothing beside it. Tools and an output schema are counted too, and so is what a provider's
// own tool reads. A compaction is the calls and results of an agent's session written out,
// which take far more tokens than such text.
func countedTextOnly(ctx *RequestContext, sent llmprotocol.InputEstimate) bool {
	request := ctx.responseGroundingRequest
	return !ctx.compacts && sent.StructuredBytes == 0 && len(request.Tools) == 0 && request.ImageGeneration == nil
}

func tokenCalibrationCategory(ctx *RequestContext) string {
	if ctx == nil {
		return ""
	}
	if len(ctx.VSRMatchedContext) > 0 {
		return ctx.VSRMatchedContext[0]
	}
	return ctx.VSRSelectedDecisionName
}

func (r *OpenAIRouter) recordResponseCost(
	ctx *RequestContext,
	completionLatency time.Duration,
	usage responseUsageMetrics,
) routerreplay.UsageCost {
	totalTokens := responseUsageTotal(usage)
	replayUsage := r.buildReplayUsageCost(ctx, usage)
	recordProviderCacheWriteMetrics(ctx.RequestModel, replayUsage)
	ctx.reasoningTokens = usage.reasoningTokens
	recordProviderCacheUsageMetrics(ctx, replayUsage)
	eventFields := map[string]interface{}{
		"request_id":            ctx.RequestID,
		"model":                 ctx.RequestModel,
		"prompt_tokens":         usage.promptTokens,
		"cached_prompt_tokens":  usage.cachedPromptTokens,
		"cache_write_tokens":    usage.cacheWriteTokens,
		"completion_tokens":     usage.completionTokens,
		"reasoning_tokens":      usage.reasoningTokens,
		"total_tokens":          totalTokens,
		"completion_latency_ms": completionLatency.Milliseconds(),
	}
	if ctx.LooperStreamingActive {
		eventFields["target_model"] = firstNonEmpty(ctx.LooperTargetModel, ctx.VSRSelectedModel)
		eventFields["intermediate_prompt_tokens"] = ctx.LooperIntermediateUsage.PromptTokens
		eventFields["intermediate_completion_tokens"] = ctx.LooperIntermediateUsage.CompletionTokens
		if len(ctx.LooperModelsUsed) > 0 {
			eventFields["looper_models_used"] = ctx.LooperModelsUsed
		}
		if ctx.LooperIterations > 0 {
			eventFields["looper_iterations"] = ctx.LooperIterations
		}
		eventFields["looper_trace_recorded"] = ctx.LooperExecutionTrace != nil
		eventFields["cost"] = 0.0
		eventFields["currency"] = "unknown"
		eventFields["pricing"] = "looper_cascade_unpriced"
		logging.LogEvent("llm_usage", eventFields)
		return replayUsage
	}

	var pricing config.ModelPricing
	var rates *config.ModelPricing
	if r.Config != nil {
		var priced bool
		if pricing, priced = r.Config.GetFullModelPricing(ctx.RequestModel); priced {
			rates = &pricing
		}
	}
	if rates != nil && usage.billedCost == nil && !responseUsageHasPricableBreakdown(usage) {
		eventFields["pricing"] = "usage_breakdown_unavailable"
		logging.LogEvent("llm_usage", eventFields)
		return replayUsage
	}
	if costAmount, currency, source, ok := responseCost(usage, rates); ok {
		metrics.RecordModelCost(ctx.RequestModel, currency, costAmount)
		ctx.RequestCost = costAmount
		ctx.RequestCostCurrency = currency
		ctx.RequestCostPriced = true
		ctx.RequestCostSource = source
		eventFields["cost"] = costAmount
		eventFields["currency"] = currency
		eventFields["cost_source"] = source
		if rates != nil {
			eventFields["pricing_prompt_per_1m"] = pricing.PromptPer1M
			eventFields["pricing_cached_input_per_1m"] = effectiveCachedInputRate(pricing)
			eventFields["pricing_cache_write_per_1m"] = effectiveCacheWriteRate(pricing)
			eventFields["pricing_cache_write_1h_per_1m"] = effectiveCacheWrite1hRate(pricing)
			eventFields["pricing_completion_per_1m"] = pricing.CompletionPer1M
		}
		logging.LogEvent("llm_usage", eventFields)
		return replayUsage
	}

	eventFields["cost"] = 0.0
	eventFields["currency"] = "unknown"
	eventFields["pricing"] = "not_configured"
	logging.LogEvent("llm_usage", eventFields)
	return replayUsage
}

func clampCachedPromptTokensInt(promptTokens, cachedPromptTokens int) int {
	if cachedPromptTokens < 0 {
		return 0
	}
	if cachedPromptTokens > promptTokens {
		return promptTokens
	}
	return cachedPromptTokens
}
