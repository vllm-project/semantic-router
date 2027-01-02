package extproc

import (
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// handleResponseHeaders processes the response headers.
func (r *OpenAIRouter) handleResponseHeaders(v *ext_proc.ProcessingRequest_ResponseHeaders, ctx *RequestContext) (response *ext_proc.ProcessingResponse, err error) {
	defer func() { removeProviderRouterHeaders(response, v) }()
	// Preserve the provider's actual HTTP status even on the skip-processing
	// path, without invoking routing, plugins or additional metrics there.
	if ctx != nil && v != nil {
		ctx.markFirstByte()
		ctx.UpstreamStatusCode = getStatusFromHeaders(v.ResponseHeaders.GetHeaders())
		ctx.UpstreamResponseGzip = isGzipContentEncoding(v.ResponseHeaders.GetHeaders())
		ctx.UpstreamContentType = headerValueFromMap(v.ResponseHeaders.GetHeaders(), "content-type")
		ctx.upstreamRetryHint = readRetryHint(func(name string) string { return headerValueFromMap(v.ResponseHeaders.GetHeaders(), name) })
	}
	if selectOnlyEnabled() {
		// Select-only mode leaves ALL response body framing and protocol
		// translation to the external gateway. Never emit a ModeOverride.
		if ctx == nil || ctx.SkipProcessing {
			return buildResponseHeadersContinueResponse(nil, false), nil
		}
		return buildResponseHeadersContinueResponse(buildResponseHeaderMutation(ctx), false), nil
	}
	if skipResp := r.handleSkipProcessingResponseHeaders(v, ctx); skipResp != nil {
		return skipResp, nil
	}
	if looperResp := r.handleLooperResponseHeaders(v, ctx); looperResp != nil {
		return looperResp, nil
	}

	outcome := evaluateResponseHeaderOutcome(v, ctx)
	if ctx != nil {
		// Persist the upstream status so the later response-body cache-write
		// path can avoid caching non-2xx error bodies (cache poisoning).
		ctx.UpstreamStatusCode = outcome.statusCode
	}
	annotateUpstreamResponseSpan(ctx, outcome)
	if outcome.isSuccessful {
		// A failed response is not the model's time to first token.
		maybeRecordResponseHeaderTTFT(ctx)
	}
	r.updateRouterReplayStatus(ctx, outcome.statusCode, ctx != nil && ctx.IsStreamingResponse)
	r.observeRouterLearningProviderStatus(ctx, outcome.statusCode)

	if outcome.isSuccessful {
		// An answer with a body is a success once it is whole.
		if v.ResponseHeaders.GetEndOfStream() {
			r.recordPrimarySuccess(ctx)
		}
	} else if r.shouldAttemptFallback(ctx) {
		// Headers that end the stream carry the whole reply: an empty body.
		if fallbackResp := r.maybeExecuteFallback(nil, v != nil && v.ResponseHeaders.GetEndOfStream(), ctx); fallbackResp != nil {
			return fallbackResp, nil
		}
	}
	if !outcome.isSuccessful {
		// The failed call's reservation ends before its headers report the
		// budget.
		r.releaseFailedSpend(ctx)
	}
	// Once response headers are continued to Envoy, Envoy's response_header_mode: SEND
	// sends the headers downstream to the client, committing the response.
	// ResponseHeadersContinued must be true to prevent subsequent body-stage
	// processing from attempting fallback and emitting an invalid ImmediateResponse.
	if ctx != nil {
		ctx.ResponseHeadersContinued = true
		r.recordBenchmarkInferenceCall(ctx, outcome.isSuccessful)
	}

	headerMutation := buildResponseHeaderMutation(ctx)
	headerMutation = mergeHeaderMutations(headerMutation, r.runResponseExtensions(ctx, outcome.statusCode))
	headerMutation = mergeHeaderMutations(headerMutation, buildResponseStreamingMutation(ctx, outcome))
	// Response headers are sent before the body is decoded. A same-format Chat
	// provider may require canonical re-encoding after its decorations are
	// dropped, so do not commit the provider's original byte count.
	if outcome.isSuccessful && ctx != nil && !ctx.IsStreamingResponse &&
		ctx.SourceFormat == llmprotocol.OpenAIChatV1 && ctx.TargetFormat == llmprotocol.OpenAIChatV1 {
		headerMutation = mergeHeaderMutations(headerMutation,
			&ext_proc.HeaderMutation{RemoveHeaders: []string{"content-length"}})
	}
	response = buildResponseHeadersContinueResponse(headerMutation, outcome.bodyStreamed)
	holdStreamedAnswer(ctx, response)
	return response, nil
}

// removeProviderRouterHeaders removes the Router's namespace from a
// provider's response on every path, skipped requests included, before the
// Router's own headers are set.
func removeProviderRouterHeaders(response *ext_proc.ProcessingResponse, v *ext_proc.ProcessingRequest_ResponseHeaders) {
	common := response.GetResponseHeaders().GetResponse()
	if common == nil || v == nil {
		return
	}
	if names := providerRouterHeaders(v.ResponseHeaders.GetHeaders()); len(names) > 0 {
		common.HeaderMutation = mergeHeaderMutations(&ext_proc.HeaderMutation{RemoveHeaders: names}, common.HeaderMutation)
	}
}
