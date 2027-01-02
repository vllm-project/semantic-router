package extproc

import (
	"bytes"
	"fmt"
	"net/http"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func isUpstreamTransportError(ctx *RequestContext) bool {
	return ctx != nil && ctx.UpstreamStatusCode != 0 &&
		(ctx.UpstreamStatusCode < 200 || ctx.UpstreamStatusCode >= 300)
}

func isConnectTimeoutError(body []byte) bool {
	return bytes.Contains(bytes.ToLower(body), []byte("connection timeout"))
}

// handleUpstreamTransportError is the response-body boundary for HTTP failures.
// A non-2xx body is never decoded as a model response: it is translated through
// the neutral transport-error contract while Envoy preserves the upstream HTTP
// status observed during the response-header phase.
func (r *OpenAIRouter) handleUpstreamTransportError(
	body []byte,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	r.noteUpstreamError(ctx, redactCallerCredential(ctx, body))
	if ctx.SemanticRequest != nil && ctx.SemanticRequest.PromptCacheKey == "" {
		r.notePromptCacheRefusal(ctx, ctx.backendModelForCandidate(ctx.RequestModel), ctx.UpstreamStatusCode, body, sessionPromptCacheName(ctx))
	}
	r.noteDisplayRefusal(ctx, ctx.backendModelForCandidate(ctx.RequestModel), ctx.TargetFormat, ctx.UpstreamStatusCode, body, ctx.responseGroundingRequest)
	r.noteEffortRefusal(ctx, ctx.backendModelForCandidate(ctx.RequestModel), ctx.TargetFormat, ctx.UpstreamStatusCode, body)
	r.noteThinkingRefusal(ctx, body)
	r.noteReasoningRefusal(ctx, body)
	if r.shouldAttemptFallback(ctx) {
		primaryModel, primaryStatus := getModelFromCtx(ctx), ctx.UpstreamStatusCode
		if fallbackResp := r.maybeExecuteFallback(body, true, ctx); fallbackResp != nil {
			recordReplacedUpstreamError(ctx, primaryModel, primaryStatus, body)
			return fallbackResp
		}
	}

	// Error envelopes use the selected backend's response policy too.
	recordSessionTurnOutcome(ctx, responseUsageMetrics{})
	engine, err := r.protocolEngineForBackend(ctx)
	if err != nil {
		return r.answerInPlaceOfUpstream(ctx, http.StatusServiceUnavailable, "protocol runtime unavailable", "request_processing_failed")
	}
	isConnectTimeout := ctx != nil && ctx.UpstreamStatusCode == http.StatusServiceUnavailable && isConnectTimeoutError(body)
	if ctx != nil && !ctx.UpstreamErrorMetricRecorded {
		if isConnectTimeout {
			metrics.RecordRequestError(ctx.RequestModel, "timeout")
		} else if ctx.UpstreamStatusCode >= 500 {
			metrics.RecordRequestError(ctx.RequestModel, "upstream_5xx")
		} else if ctx.UpstreamStatusCode >= 400 {
			metrics.RecordRequestError(ctx.RequestModel, "upstream_4xx")
		}
		ctx.UpstreamErrorMetricRecorded = true
	}
	source, target := responseWireFormats(ctx)
	// An upstream may echo the caller's login in its error.
	body = redactCallerCredential(ctx, body)
	translated, err := engine.TranslateTransportError(source, target, body, normalizeUpstreamClientError(ctx, ctx.UpstreamStatusCode))
	if err != nil {
		if !isConnectTimeout {
			metrics.RecordRequestError(ctx.RequestModel, "invalid_upstream_error")
			logging.ComponentErrorEvent("extproc", "neutral_transport_error_decode_failed", map[string]interface{}{
				"request_id": ctx.RequestID,
				"format":     source,
				"status":     ctx.UpstreamStatusCode,
				"error":      err.Error(),
			})
		}
		protocolError := upstreamTransportFallback(ctx.UpstreamStatusCode, body, ctx.UpstreamContentType, err)
		encoded, encodeErr := engine.EncodeError(target, protocolError)
		if encodeErr != nil {
			return r.invalidUpstreamResponse(ctx, "The selected model returned an invalid error response")
		}
		translated.Body = encoded
	}
	appendReplyLosses(ctx, translated.Diagnostics)
	response := buildResponseBodyContinueResponse(nil, nil)
	setResponseBodyMutation(response, translated.Body)
	setResponseContentType(response, "application/json")
	if warnings, ok := bufferedWarnings(ctx); ok {
		setResponseBodyHeaderOverwrite(response, headers.VSRWarnings, warnings)
	}
	if ctx != nil && ctx.LooperStreamingActive && !ctx.LooperUsageSettled {
		settleErr := err
		if settleErr == nil {
			settleErr = fmt.Errorf("upstream_error_%d", ctx.UpstreamStatusCode)
		}
		r.settleAbortedLooperStreamingUsage(ctx, settleErr)
	}
	r.attachRouterReplayResponse(ctx, translated.Body, true)
	return response
}

func responseWireFormats(ctx *RequestContext) (llmprotocol.WireFormat, llmprotocol.WireFormat) {
	source, target := llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1
	if ctx == nil {
		return source, target
	}
	if ctx.TargetFormat != "" {
		source = ctx.TargetFormat
	} else if ctx.SourceFormat != "" {
		source = ctx.SourceFormat
	}
	if ctx.SourceFormat != "" {
		target = ctx.SourceFormat
	}
	return source, target
}

// upstreamTransportFallback is the client's error for an upstream error body
// its protocol cannot carry: the upstream status and what came back, with the
// error type, code and param the body names, else its top-level keys, never
// the body's text, which may repeat the prompt. contentType is the reply's,
// empty when unknown.
func upstreamTransportFallback(status int, body []byte, contentType string, cause error) *llmprotocol.ProtocolError {
	category, code := llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_error"
	switch status {
	case 429:
		category, code = llmprotocol.ErrorRateLimited, "rate_limited"
	case 408, 504:
		category, code = llmprotocol.ErrorUpstreamTimeout, "upstream_timeout"
	case 503:
		if isConnectTimeoutError(body) {
			category, code = llmprotocol.ErrorUpstreamTimeout, "upstream_timeout"
		}
	}
	message := fmt.Sprintf("the model service answered HTTP %d with an empty body", status)
	if len(bytes.TrimSpace(body)) > 0 {
		message = fmt.Sprintf("the model service answered HTTP %d with a reply that is not a readable error (%s)",
			status, clientUpstreamErrorDetail(body, contentType))
	}
	return llmprotocol.NewError(category, code, message, cause)
}
