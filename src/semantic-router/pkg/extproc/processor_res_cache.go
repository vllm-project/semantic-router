package extproc

import (
	"context"
	"math"
	"time"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

// updateResponseCache stores a buffered public response. Streaming responses
// are first reconstructed as neutral IR and encoded into this same buffered
// representation, so cache state never contains provider-specific stream
// accumulator state.
func (r *OpenAIRouter) updateResponseCache(ctx *RequestContext, responseBody []byte) {
	if ctx.RequestID == "" || responseBody == nil || !r.cacheBackendEnabled() {
		return
	}
	if !r.semanticCacheEnabledForRequest(ctx) {
		return
	}
	// An answer whose stop reason reports cancellation, an error, context
	// window exhaustion, or a provider-specific abnormal termination (such as
	// abort, error, model_length, repetition, or insufficient_system_resource)
	// reaches the client as 200 but must not be cached and replayed to later
	// requests. Check this before probing streaming replay so an aborted or
	// errored stream is not re-encoded only to be discarded.
	if shouldSkipCacheWriteForStopReason(ctx.SemanticResponse) {
		metrics.RecordCacheWriteSkipped(nonCacheableStopReasonLabel)
		if span := trace.SpanFromContext(ctx.TraceContext); span.IsRecording() {
			span.SetAttributes(attribute.String(tracing.AttrCacheWriteSkippedReason, nonCacheableStopReasonLabel))
		}
		return
	}
	// A streamed request's hit streams the entry back, so an answer the stream
	// encoder cannot write, such as a generated image, would fail every hit.
	if ctx.ExpectStreamingResponse && ctx.SemanticResponse != nil && !r.streamsFromCache(ctx) {
		metrics.RecordCacheWriteSkipped("stream_content_unsupported")
		return
	}
	if ctx.CacheWriteBypass {
		metrics.RecordCacheWriteSkipped("request_no_store")
		return
	}
	// An answer the output limit cut inside a tool call is the asking
	// client's to keep; a hit would give another request the cut call.
	if response := ctx.SemanticResponse; response != nil &&
		llmprotocol.TruncatedToolCall(*response, llmprotocol.DefaultPolicy().Limits.JSONDepth) != nil {
		metrics.RecordCacheWriteSkipped("tool_call_cut")
		return
	}
	// Responses and Messages have no field for a tool call's signature, so a hit
	// would give another session the call without it.
	if losesToolCallExtraContent(ctx) {
		metrics.RecordCacheWriteSkipped("tool_call_extra_content")
		return
	}
	// A cache hit runs no guard, so an answer is kept only as the guard let it
	// through.
	if reason := ctx.ResponseGuard.cacheSkipReason(); reason != "" {
		metrics.RecordCacheWriteSkipped(reason)
		return
	}

	// A cached non-2xx body would be replayed as a success and freeze a
	// transient upstream failure for the entry lifetime.
	if skip, reason := shouldSkipCacheWriteForStatus(ctx); skip {
		metrics.RecordCacheWriteSkipped(reason)
		logging.Infof("Skipping cache write for request ID %s: upstream status %d is not 2xx (reason=%s)", ctx.RequestID, ctx.UpstreamStatusCode, reason)
		if span := trace.SpanFromContext(ctx.TraceContext); span.IsRecording() {
			span.SetAttributes(attribute.String(tracing.AttrCacheWriteSkippedReason, reason))
		}
		return
	}

	// Only observe upstream latency after confirming a normal, non-aborted 2xx
	// completion so errored/aborted responses never poison (P, R) calibration.
	r.observeUpstreamCacheLatency(ctx)

	if skip, reason := ShouldSkipCacheWrite(ctx); skip {
		metrics.RecordCacheWriteSkipped(reason)
		logRetentionSkip(ctx, reason)
		if span := trace.SpanFromContext(ctx.TraceContext); span.IsRecording() {
			span.SetAttributes(attribute.String(tracing.AttrCacheWriteSkippedReason, reason))
		}
		return
	}

	personalized, personalizedReason := ctx.HasPersonalizedContext()
	if personalized && !personalizedCacheWriteAllowed(ctx, personalizedReason) {
		metrics.RecordCacheWriteSkipped(personalizedReason)
		logging.Infof("Skipping cache write for request ID %s: response has personalized context (reason=%s)", ctx.RequestID, personalizedReason)
		if span := trace.SpanFromContext(ctx.TraceContext); span.IsRecording() {
			span.SetAttributes(attribute.String(tracing.AttrCacheWriteSkippedReason, personalizedReason))
		}
		return
	}

	// A fallback candidate answered, so the answer belongs to the candidate's
	// selected-model partition, not to the primary's the lookup used.
	if ctx.ResponsePath == headers.ResponsePathFallback && ctx.CacheSelectedModel != ctx.VSRSelectedModel {
		ctx.CacheSelectedModel = ctx.VSRSelectedModel
		ctx.CacheIdentity = responseCacheIdentity(ctx, ctx.CacheRequestModel)
	}

	// Without a plugin ttl_seconds the entry lives the store's ttl_seconds,
	// which a caller's ttl and ttl_turns may only shorten.
	ttlSeconds := -1
	if plugin := requestResponseCache(ctx); plugin != nil && plugin.TTLSeconds != nil {
		ttlSeconds = *plugin.TTLSeconds
	} else if r.Config != nil && r.Config.SemanticCache.TTLSeconds > 0 {
		ttlSeconds = r.Config.SemanticCache.TTLSeconds
	}
	ttlSeconds = applyResponseCacheRequestTTL(ctx, ttlSeconds)
	ttlSeconds = applyRetentionTTLOverride(ttlSeconds, ctx)
	if !personalized && semanticCacheWriteAllowed(ctx) {
		if err := r.addSemanticCacheEntry(ctx, responseBody, ttlSeconds); err != nil {
			logging.Errorf("Error adding semantic cache entry: %v", err)
		}
	}
	r.updateExactResponseCache(ctx, responseBody, ttlSeconds)
	logging.Infof("Cache updated for request ID: %s", ctx.RequestID)
}

func semanticCacheWriteAllowed(ctx *RequestContext) bool {
	return ctx != nil && semanticLookupEnabledForRequest(ctx) &&
		(ctx.CacheSemanticSafe || ctx.CacheExactFingerprint == "")
}

// cacheWriteContext detaches a completed cache fill from client cancellation
// while retaining trace values. Read-side work remains cancellation-aware.
func cacheWriteContext(ctx *RequestContext) context.Context {
	if ctx == nil || ctx.TraceContext == nil {
		return context.Background()
	}
	return context.WithoutCancel(ctx.TraceContext)
}

func (r *OpenAIRouter) addSemanticCacheEntry(
	ctx *RequestContext,
	responseBody []byte,
	ttlSeconds int,
) error {
	query := cacheQueryForContext(ctx)
	if query == "" {
		return nil
	}
	requestModel := ctx.CacheRequestModel
	if requestModel == "" {
		requestModel = ctx.RequestModel
	}
	identity := ctx.CacheIdentity
	if identity.ExactFingerprint == "" {
		identity = responseCacheIdentity(ctx, requestModel)
	}
	identity.SemanticQuery = query
	service := r.responseCacheService()
	if service == nil {
		return nil
	}
	return service.StoreSemantic(cacheWriteContext(ctx), cache.CacheWrite{
		Identity:     identity,
		RequestID:    ctx.RequestID,
		RequestBody:  cacheRequestBodyForContext(ctx),
		ResponseBody: responseBody,
		TTL:          cache.TTLPolicyFromLegacySeconds(ttlSeconds),
	})
}

// streamsFromCache reports whether a cache hit can stream the request's
// answer back.
func (r *OpenAIRouter) streamsFromCache(ctx *RequestContext) bool {
	engine, err := r.protocolEngine(ctx)
	if err == nil {
		_, _, err = encodeCachedSemanticStream(engine, ctx, *ctx.SemanticResponse, nil)
	}
	return err == nil
}

const nonCacheableStopReasonLabel = "non_cacheable_stop"

// shouldSkipCacheWriteForStopReason reports whether the answer ended with a
// stop reason that must not be cached and replayed to future requests:
// cancellation (e.g. Chat "abort" or Responses "cancelled"), an error stop,
// context window exhaustion (e.g. Chat "model_length" or Anthropic
// "model_context_window_exceeded"), or an unknown stop reason carrying a
// provider source stop reason (e.g. Chat "error", "repetition", or
// "insufficient_system_resource"). Both the primary choice and any alternative
// choices are checked.
func shouldSkipCacheWriteForStopReason(response *llmprotocol.Response) bool {
	if response == nil {
		return false
	}
	if response.Error != nil || nonCacheableStopReason(response.StopReason, response.SourceStopReason) {
		return true
	}
	for index, stop := range response.AlternativeStopReasons {
		var sourceStop string
		if index < len(response.AlternativeSourceStopReasons) {
			sourceStop = response.AlternativeSourceStopReasons[index]
		}
		if nonCacheableStopReason(stop, sourceStop) {
			return true
		}
	}
	return false
}

func nonCacheableStopReason(stop llmprotocol.StopReason, sourceStop string) bool {
	switch stop {
	case llmprotocol.StopError, llmprotocol.StopCanceled, llmprotocol.StopContextWindow:
		return true
	case llmprotocol.StopUnknown:
		return sourceStop != ""
	default:
		return false
	}
}

func trustedUsageCount(field llmprotocol.UsageCount) (int64, bool) {
	if field.Value == nil || *field.Value < 0 {
		return 0, false
	}
	if field.Provenance != llmprotocol.UsageAuthoritative &&
		field.Provenance != llmprotocol.UsageDerived {
		return 0, false
	}
	return *field.Value, true
}

// observeUpstreamCacheLatency reports measured upstream latency and prompt-prefix
// cache hit telemetry to eviction policies that implement cache.UpstreamLatencyObserver.
func (r *OpenAIRouter) observeUpstreamCacheLatency(ctx *RequestContext) {
	if ctx == nil || ctx.SemanticResponse == nil || ctx.StartTime.IsZero() || ctx.StreamingAborted {
		return
	}
	// Multi-attempt fallback responses combine primary failure + retry latency
	// with the winning attempt's usage; skip them to avoid biasing (P, R).
	if ctx.FallbackRecord != nil && len(ctx.FallbackRecord.Attempts) > 1 {
		return
	}
	observer, ok := r.Cache.(cache.UpstreamLatencyObserver)
	if !ok || observer == nil {
		return
	}
	usage := ctx.SemanticResponse.Usage
	cachedTokens, ok := trustedUsageCount(usage.InputCacheRead)
	if !ok {
		return
	}

	var promptTokens int64
	if total, hasTotal := trustedUsageCount(usage.InputTotal); hasTotal && total > 0 {
		promptTokens = total
	} else if uncached, hasUncached := trustedUsageCount(usage.InputUncached); hasUncached {
		if cachedTokens > math.MaxInt64-uncached {
			return
		}
		promptTokens = uncached + cachedTokens
		if cacheWrite, hasWrite := trustedUsageCount(usage.InputCacheWrite); hasWrite {
			if cacheWrite > math.MaxInt64-promptTokens {
				return
			}
			promptTokens += cacheWrite
		}
	}
	if promptTokens <= 0 || promptTokens > math.MaxInt32 || cachedTokens > promptTokens {
		return
	}

	// Separate clean warm (>=80% cached) and cold (<=20% cached) cohorts so
	// partial-prefix reads do not bias prefill/decode cost calibration.
	var prefixHit bool
	switch {
	case cachedTokens > 0 && cachedTokens >= promptTokens-promptTokens/5:
		prefixHit = true
	case cachedTokens <= promptTokens/5:
		prefixHit = false
	default:
		return
	}

	elapsed := time.Since(ctx.StartTime)
	if ctx.RoutingLatency > 0 && ctx.RoutingLatency < elapsed {
		elapsed -= ctx.RoutingLatency
	}
	latencySec := elapsed.Seconds()
	if latencySec <= 0 {
		return
	}
	observer.ObserveUpstreamLatency(latencySec, int(promptTokens), prefixHit)
}
