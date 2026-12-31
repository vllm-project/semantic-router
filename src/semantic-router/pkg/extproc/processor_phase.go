package extproc

import (
	"errors"
	"net/http"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// Each phase's reply is built here once and shared by every adapter: the
// ext_proc stream sends it to Envoy, and a routing session hands its effect to
// the native gateway. The *Sent functions run what follows a delivered reply.

// requestHeadersReply runs the request-headers phase.
func (r *OpenAIRouter) requestHeadersReply(
	v *ext_proc.ProcessingRequest_RequestHeaders,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	response, err := r.handleRequestHeaders(v, ctx)
	if err != nil {
		logging.Errorf("handleRequestHeaders failed: %v", err)
		return nil, err
	}
	response = r.encodeImmediateResponseForClient(response, ctx)
	appendConfigVersionToImmediateResponse(response, ctx)
	appendRoutedResponseHeaders(response, ctx)
	r.bindBenchmarkConfigResponse(response, ctx)
	return response, nil
}

// requestBodyReply turns the request-body phase result into its reply. A
// client-owned protocol error becomes an immediate response; any other error
// ends the request.
func (r *OpenAIRouter) requestBodyReply(
	response *ext_proc.ProcessingResponse,
	err error,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	if err != nil {
		var ok bool
		if response, ok = r.processBodyRoutingError(err, ctx); !ok {
			logging.Errorf("handleRequestBody failed: %v", err)
			// The routed request's record ends with the failed phase.
			r.openRoutedRouterReplay(ctx)
			return nil, err
		}
	}
	// A refusal after routing that came before any dispatch opens its replay
	// record here, so its client gets the replay id as well.
	if response.GetImmediateResponse().GetStatus().GetCode() >= http.StatusBadRequest {
		r.openRoutedRouterReplay(ctx)
	}
	response = r.encodeImmediateResponseForClient(response, ctx)
	appendConfigVersionToImmediateResponse(response, ctx)
	appendRoutedResponseHeaders(response, ctx)
	r.bindBenchmarkConfigResponse(response, ctx)
	r.persistImmediateResponseObject(response, ctx)
	// A refusal after routing, or a failure of the Router's own, has a replay
	// record that no response phase will end.
	immediate := response.GetImmediateResponse()
	if response != nil && immediate == nil {
		ctx.markDispatched()
	}
	status := int(immediate.GetStatus().GetCode())
	r.failAnsweredRouterReplay(ctx, status, immediate.GetBody(), requestAnswerReason(ctx, status))
	return response, nil
}

// responseHeadersReply runs the response-headers phase.
func (r *OpenAIRouter) responseHeadersReply(
	v *ext_proc.ProcessingRequest_ResponseHeaders,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	response, err := r.handleResponseHeaders(v, ctx)
	if err != nil {
		return nil, err
	}
	appendConfigVersionToImmediateResponse(response, ctx)
	appendRoutedResponseHeaders(response, ctx)
	r.bindBenchmarkConfigResponse(response, ctx)
	return response, nil
}

// responseBodyReply runs the response-body phase for one buffered body or
// streamed chunk.
func (r *OpenAIRouter) responseBodyReply(
	v *ext_proc.ProcessingRequest_ResponseBody,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	response, err := r.handleResponseBody(v, ctx)
	if err != nil {
		return nil, err
	}
	appendConfigVersionToImmediateResponse(response, ctx)
	appendRoutedResponseHeaders(response, ctx)
	r.bindBenchmarkConfigResponse(response, ctx)
	return response, nil
}

// cutResponseBodyReply answers in place of an upstream body that ended before
// it was whole, which no response-body phase reads: the 504 Envoy gives a
// timeout, else the 502 that phase gives a body it cannot read.
func (r *OpenAIRouter) cutResponseBodyReply(ctx *RequestContext, cause error) *ext_proc.ProcessingResponse {
	recordSessionTurnOutcome(ctx, responseUsageMetrics{})
	var response *ext_proc.ProcessingResponse
	if upstream.KindOf(cause) == upstream.KindTimeout {
		r.noteBrokenAnswer(ctx, http.StatusGatewayTimeout)
		response = r.answerInPlaceOfUpstream(ctx, http.StatusGatewayTimeout, "The selected model did not answer in time", "upstream_timeout")
	} else {
		r.noteBrokenAnswer(ctx, http.StatusBadGateway)
		response = r.invalidUpstreamResponse(ctx, "The selected model returned an invalid response")
	}
	appendConfigVersionToImmediateResponse(response, ctx)
	appendRoutedResponseHeaders(response, ctx)
	r.bindBenchmarkConfigResponse(response, ctx)
	return response
}

// cutStreamError is what a client reads of a streamed answer that its upstream
// broke off: that it timed out, or that the answer is not whole. Some clients ask
// again only where an error's words say that they can.
func cutStreamError(cause error) *llmprotocol.ProtocolError {
	if upstream.KindOf(cause) == upstream.KindTimeout {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamTimeout, "stream_timeout", "The selected model stopped answering. You can retry your request.", cause)
	}
	return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, streamIncompleteCode, "The selected model broke off its answer. You can retry your request.", cause)
}

// streamIncompleteCode is the codecs' code, too, of a stream that ended before
// its answer did.
const streamIncompleteCode = "stream_incomplete"

// brokenStream is why the record of a stream that its upstream broke off fails,
// and the status a buffered answer gets in its place.
func brokenStream(cut *llmprotocol.ProtocolError) (reason string, status int) {
	if cut.Category == llmprotocol.ErrorUpstreamTimeout {
		return "upstream_timeout", http.StatusGatewayTimeout
	}
	return "upstream_stream_incomplete", http.StatusBadGateway
}

// endedEarly reports whether a stream's end failed it: the upstream's body
// ended before the answer did, or inside an event.
func endedEarly(events []llmprotocol.Event, err error) bool {
	var failure *llmprotocol.ProtocolError
	_ = errors.As(err, &failure)
	for _, event := range events {
		if event.Type == llmprotocol.EventResponseFailed {
			failure = event.Error
		}
	}
	return failure != nil && (failure.Code == streamIncompleteCode || failure.Code == "invalid_upstream_json")
}

func responseHeadersReplySent(ctx *RequestContext, response *ext_proc.ProcessingResponse, endOfStream bool) {
	if ctx != nil && response.GetImmediateResponse() != nil {
		ctx.responseImmediateSent = true
	}
	finishImmediateResponseTrace(ctx, response)
	if endOfStream {
		ctx.responseComplete = true
		finishRequestTrace(ctx, nil)
	}
}

func responseBodyReplySent(ctx *RequestContext, response *ext_proc.ProcessingResponse, endOfStream bool) {
	if ctx != nil && response.GetImmediateResponse() != nil {
		ctx.responseImmediateSent = true
	}
	finishImmediateResponseTrace(ctx, response)
	if endOfStream || ctx.StreamingComplete {
		ctx.responseComplete = true
		finishRequestTrace(ctx, nil)
	}
}
