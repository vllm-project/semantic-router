package extproc

import (
	"strconv"
	"strings"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	http_ext "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

type responseHeaderOutcome struct {
	statusCode   int
	isSuccessful bool
	bodyStreamed bool
}

func (r *OpenAIRouter) handleLooperResponseHeaders(
	v *ext_proc.ProcessingRequest_ResponseHeaders,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if ctx == nil || !ctx.LooperRequest {
		return nil
	}

	outcome := evaluateResponseHeaderOutcome(v, ctx)
	ctx.UpstreamStatusCode = outcome.statusCode
	r.updateRouterReplayStatus(ctx, outcome.statusCode, ctx.IsStreamingResponse)
	// Internal hops still own a provider transport boundary. Preserve status
	// and streaming mode so their response can be translated back to Chat.
	var mutation *ext_proc.HeaderMutation
	if requiresClientResponseRewrite(ctx) || ctx.IsStreamingResponse {
		mutation = &ext_proc.HeaderMutation{RemoveHeaders: []string{"content-length"}}
	}
	// Body mode follows the provider, not the client: a JSON answer forced into
	// streamed reads is split by transport and cannot be bridged back.
	return buildResponseHeadersContinueResponse(mutation, outcome.bodyStreamed)
}

func evaluateResponseHeaderOutcome(
	v *ext_proc.ProcessingRequest_ResponseHeaders,
	ctx *RequestContext,
) responseHeaderOutcome {
	outcome := responseHeaderOutcome{}
	if v == nil || v.ResponseHeaders == nil || v.ResponseHeaders.Headers == nil {
		return outcome
	}

	outcome.statusCode = getStatusFromHeaders(v.ResponseHeaders.Headers)
	outcome.isSuccessful = outcome.statusCode >= 200 && outcome.statusCode < 300
	outcome.bodyStreamed = outcome.isSuccessful && isStreamingContentType(v.ResponseHeaders.Headers)
	if ctx != nil {
		ctx.UpstreamBodyStreamed = outcome.bodyStreamed
		ctx.IsStreamingResponse = outcome.isSuccessful &&
			(isStreamingContentType(v.ResponseHeaders.Headers) || isResponseAPIStreamRequest(ctx))
		if ctx.IsStreamingResponse {
			ctx.LastStreamChunkTime = time.Now()
		}
	}
	recordResponseHeaderErrorMetrics(ctx, outcome.statusCode)
	return outcome
}

func recordResponseHeaderErrorMetrics(ctx *RequestContext, statusCode int) {
	if statusCode == 408 || statusCode == 504 {
		metrics.RecordRequestError(getModelFromCtx(ctx), "timeout")
		if ctx != nil {
			ctx.UpstreamErrorMetricRecorded = true
		}
		return
	}
	if statusCode == 503 {
		// Defer 503 metric recording until response body is inspected,
		// allowing connect timeouts to be classified as "timeout" instead of "upstream_5xx".
		return
	}
	if statusCode >= 500 {
		metrics.RecordRequestError(getModelFromCtx(ctx), "upstream_5xx")
		if ctx != nil {
			ctx.UpstreamErrorMetricRecorded = true
		}
		return
	}
	if statusCode >= 400 {
		metrics.RecordRequestError(getModelFromCtx(ctx), "upstream_4xx")
		if ctx != nil {
			ctx.UpstreamErrorMetricRecorded = true
		}
	}
}

func recordReplacedUpstreamError(ctx *RequestContext, model string, statusCode int, body []byte) {
	if ctx == nil || ctx.UpstreamErrorMetricRecorded || statusCode < 400 {
		return
	}
	if statusCode == 503 && isConnectTimeoutError(body) {
		metrics.RecordRequestError(model, "timeout")
	} else if statusCode >= 500 {
		metrics.RecordRequestError(model, "upstream_5xx")
	} else {
		metrics.RecordRequestError(model, "upstream_4xx")
	}
	ctx.UpstreamErrorMetricRecorded = true
}

func annotateUpstreamResponseSpan(ctx *RequestContext, outcome responseHeaderOutcome) {
	if ctx == nil || ctx.UpstreamSpan == nil {
		return
	}

	tracing.SetSpanAttributes(ctx.UpstreamSpan, attribute.Int("http.status_code", outcome.statusCode))
	if !outcome.isSuccessful && outcome.statusCode != 0 {
		ctx.UpstreamSpan.SetStatus(codes.Error, "upstream request failed")
	}
}

func maybeRecordResponseHeaderTTFT(ctx *RequestContext) {
	if ctx == nil || ctx.ProcessingStartTime.IsZero() {
		return
	}
	recordNonStreamingFirstResponse(ctx, time.Since(ctx.ProcessingStartTime))
}

// recordNonStreamingFirstResponse records how long the request's model took
// to answer a non-streaming response.
func recordNonStreamingFirstResponse(ctx *RequestContext, elapsed time.Duration) {
	if ctx.IsStreamingResponse || ctx.TTFTRecorded || ctx.RequestModel == "" {
		return
	}

	ttft := elapsed.Seconds()
	if ttft <= 0 {
		return
	}

	ctx.TTFTSeconds = ttft
	ctx.TTFTRecorded = true
	if !ctx.LooperStreamingActive {
		metrics.RecordModelFirstResponseObservation(ctx.RequestModel, ttft)
		latency.UpdateTTFT(ctx.RequestModel, ttft)
	}
	ctx.CacheWarmthEstimate = latency.EstimateCacheProbability(latency.CacheEstimationInput{
		Model:       ctx.RequestModel,
		TTFTSeconds: ttft,
	})
	maybeEmitTransitionEvent(ctx)
}

func buildResponseHeadersContinueResponse(
	headerMutation *ext_proc.HeaderMutation,
	streaming bool,
) *ext_proc.ProcessingResponse {
	response := &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_ResponseHeaders{
			ResponseHeaders: &ext_proc.HeadersResponse{
				Response: &ext_proc.CommonResponse{
					Status:         ext_proc.CommonResponse_CONTINUE,
					HeaderMutation: headerMutation,
				},
			},
		},
	}
	if streaming {
		response.ModeOverride = &http_ext.ProcessingMode{
			ResponseBodyMode: http_ext.ProcessingMode_STREAMED,
		}
	}
	return response
}

func buildResponseStreamingMutation(
	ctx *RequestContext,
	outcome responseHeaderOutcome,
) *ext_proc.HeaderMutation {
	if !outcome.isSuccessful || ctx == nil || !ctx.IsStreamingResponse {
		return nil
	}
	// Streaming headers reach the client before body translation or usage
	// filtering can determine its final size, including same-wire Chat. A
	// provider's length describes its own bytes and cannot frame that output.
	mutation := &ext_proc.HeaderMutation{RemoveHeaders: []string{"content-length"}}
	if isResponseAPIStreamRequest(ctx) {
		mutation.SetHeaders = []*core.HeaderValueOption{{
			Header: &core.HeaderValue{
				Key: "content-type", RawValue: []byte("text/event-stream; charset=utf-8"),
			},
			AppendAction: core.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD,
		}}
	}
	return mutation
}

func isResponseAPIStreamRequest(ctx *RequestContext) bool {
	return isResponseAPIRequest(ctx) && ctx.SemanticRequest != nil && ctx.SemanticRequest.Stream
}

func mergeHeaderMutations(mutations ...*ext_proc.HeaderMutation) *ext_proc.HeaderMutation {
	merged := &ext_proc.HeaderMutation{}
	for _, mutation := range mutations {
		if mutation == nil {
			continue
		}
		merged.SetHeaders = append(merged.SetHeaders, mutation.GetSetHeaders()...)
		merged.RemoveHeaders = append(merged.RemoveHeaders, mutation.GetRemoveHeaders()...)
	}
	if len(merged.SetHeaders) == 0 && len(merged.RemoveHeaders) == 0 {
		return nil
	}
	return merged
}

// getStatusFromHeaders extracts :status pseudo-header value as integer.
func getStatusFromHeaders(headerMap *core.HeaderMap) int {
	if headerMap == nil {
		return 0
	}
	for _, hv := range headerMap.Headers {
		if hv.Key != ":status" {
			continue
		}
		if hv.Value != "" {
			if code, err := strconv.Atoi(hv.Value); err == nil {
				return code
			}
		}
		if len(hv.RawValue) > 0 {
			if code, err := strconv.Atoi(string(hv.RawValue)); err == nil {
				return code
			}
		}
	}
	return 0
}

func getModelFromCtx(ctx *RequestContext) string {
	if ctx == nil || ctx.RequestModel == "" {
		return "unknown"
	}
	return ctx.RequestModel
}

// isStreamingContentType checks if the response content-type indicates streaming (SSE).
func isStreamingContentType(headerMap *core.HeaderMap) bool {
	if headerMap == nil {
		return false
	}
	for _, hv := range headerMap.Headers {
		if strings.ToLower(hv.Key) != "content-type" {
			continue
		}
		value := extractHeaderValue(hv)
		if strings.Contains(strings.ToLower(value), "text/event-stream") {
			return true
		}
	}
	return false
}
