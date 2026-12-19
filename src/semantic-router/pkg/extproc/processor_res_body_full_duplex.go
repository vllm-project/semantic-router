package extproc

import (
	"bytes"
	"errors"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// fullDuplexResponseState is a response body streamed in
// FULL_DUPLEX_STREAMED. The gateway forwards only the bytes each body reply
// carries in its streamed_response, and ignores mode overrides and the header
// mutations of body replies.
type fullDuplexResponseState struct {
	// heldHeaders is the response header reply held until the body stage has
	// answered, so the header mutations of that stage reach the client.
	heldHeaders *ext_proc.ProcessingResponse
	// whole reports that the body is read whole at its end, as a BUFFERED
	// gateway delivers it, instead of part by part.
	whole bool
	body  bytes.Buffer
	// bodySeen reports that a body message arrived.
	bodySeen bool
	// ended reports that the body stage has read the body's end.
	ended bool
	// answered reports that an immediate response ended the request.
	answered bool
}

var errFullDuplexResponseTooLarge = errors.New("full-duplex response body exceeds the size the Router reads or sends whole")

// fullDuplexResponseEnvelopeBytes leaves room for the ExtProc message fields
// that travel with a response body. Its header mutations travel on the
// header reply, so the body reply carries little besides the body.
const fullDuplexResponseEnvelopeBytes = 64 << 10

// fullDuplexResponseChunkBytes bounds one streamed_response the Router sends
// once the response headers are out, the chunk size the ExtProc API
// recommends for FULL_DUPLEX_STREAMED.
const fullDuplexResponseChunkBytes = 64 << 10

// fullDuplexResponseLimit bounds a full-duplex response body read whole: the
// size the Router holds for its guard, sent back in one ExtProc message.
func (r *OpenAIRouter) fullDuplexResponseLimit() int {
	limit := responseGuardHoldLimit
	if r.Config != nil {
		limit = min(limit, r.Config.Looper.GetGRPCMaxMsgSize()-fullDuplexResponseEnvelopeBytes)
	}
	return limit
}

// holdFullDuplexResponseHeaders starts the state of a full-duplex response
// body and reports whether the header reply waits for the body stage: for a
// body read whole, and for a streamed answer the Router holds for its guard.
func holdFullDuplexResponseHeaders(
	v *ext_proc.ProcessingRequest_ResponseHeaders,
	response *ext_proc.ProcessingResponse,
	ctx *RequestContext,
) bool {
	if !ctx.FullDuplexResponseBody {
		return false
	}
	// A gateway in FULL_DUPLEX_STREAMED keeps that mode; a per-route Envoy
	// mode could still honor the override and then reject streamed replies.
	response.ModeOverride = nil
	state := &fullDuplexResponseState{}
	ctx.fullDuplexResponse = state
	// The gateway may already have sent body messages; none of them is read.
	state.answered = response.GetImmediateResponse() != nil
	if response.GetResponseHeaders() == nil || v.ResponseHeaders.GetEndOfStream() || ctx.SkipProcessing {
		return false
	}
	state.whole = !ctx.UpstreamBodyStreamed
	if !state.whole && ctx.ResponseGuardHold == nil {
		return false
	}
	state.heldHeaders = response
	return true
}

// processFullDuplexResponseBody answers one full-duplex response body
// message. A body read whole is kept until its end, with no reply.
func (r *OpenAIRouter) processFullDuplexResponseBody(
	stream ext_proc.ExternalProcessor_ProcessServer,
	part *ext_proc.HttpBody,
	ctx *RequestContext,
) error {
	state := ctx.fullDuplexResponse
	if state == nil {
		state = &fullDuplexResponseState{}
		ctx.fullDuplexResponse = state
	}
	if state.ended || state.answered {
		return nil
	}
	state.bodySeen = true
	if state.whole {
		if size, limit := state.body.Len()+len(part.GetBody()), r.fullDuplexResponseLimit(); size > limit {
			return r.refuseFullDuplexResponse(stream, ctx, size, limit)
		}
		state.body.Write(part.GetBody())
		if !part.GetEndOfStream() {
			return nil
		}
		part = &ext_proc.HttpBody{Body: state.body.Bytes(), EndOfStream: true}
	}
	_, err := r.answerFullDuplexResponseBody(stream, part, part.GetEndOfStream(), ctx)
	return err
}

// processResponseTrailers handles FULL_DUPLEX_STREAMED response trailers.
// Envoy sends them instead of an end_of_stream body message when the
// response has trailers, so they end the body. Replies keep the
// headers-body-trailers order.
func (r *OpenAIRouter) processResponseTrailers(
	stream ext_proc.ExternalProcessor_ProcessServer,
	ctx *RequestContext,
) error {
	state := ctx.fullDuplexResponse
	if state == nil {
		state = &fullDuplexResponseState{}
		ctx.fullDuplexResponse = state
	}
	if state.answered {
		return nil
	}
	if state.bodySeen && !state.ended {
		part := &ext_proc.HttpBody{EndOfStream: true}
		if state.whole {
			part.Body = state.body.Bytes()
		}
		immediate, err := r.answerFullDuplexResponseBody(stream, part, false, ctx)
		if err != nil || immediate {
			return err
		}
	}
	if held := state.heldHeaders; held != nil {
		state.heldHeaders = nil
		if err := sendResponse(stream, held, "response header"); err != nil {
			return err
		}
	}
	response := &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_ResponseTrailers{ResponseTrailers: &ext_proc.TrailersResponse{}},
	}
	if err := sendResponse(stream, response, "response trailers"); err != nil {
		return err
	}
	responseBodyReplySent(ctx, response, true)
	return nil
}

// answerFullDuplexResponseBody runs the response-body phase on part and sends
// its reply, with endOfStream as the reply's end of stream, and reports
// whether it was an immediate response.
func (r *OpenAIRouter) answerFullDuplexResponseBody(
	stream ext_proc.ExternalProcessor_ProcessServer,
	part *ext_proc.HttpBody,
	endOfStream bool,
	ctx *RequestContext,
) (bool, error) {
	response, err := r.responseBodyReply(&ext_proc.ProcessingRequest_ResponseBody{ResponseBody: part}, ctx)
	if err != nil {
		return false, err
	}
	state := ctx.fullDuplexResponse
	// A decoded or rewritten body can outgrow the message that carries it,
	// which must be known before the held header reply commits the status.
	if state.heldHeaders != nil && response.GetImmediateResponse() == nil {
		body := fullDuplexReplyBody(response.GetResponseBody().GetResponse(), part.GetBody())
		if size, limit := len(body), r.fullDuplexResponseLimit(); size > limit {
			return true, r.refuseFullDuplexResponse(stream, ctx, size, limit)
		}
	}
	state.ended = part.GetEndOfStream()
	if err := sendFullDuplexResponseBodyReply(stream, response, part.GetBody(), endOfStream, ctx); err != nil {
		return false, err
	}
	responseBodyReplySent(ctx, response, part.GetEndOfStream())
	return state.answered, nil
}

// refuseFullDuplexResponse answers in place of a body larger than the Router
// reads whole or than one reply carries, before any of it reached the client.
func (r *OpenAIRouter) refuseFullDuplexResponse(
	stream ext_proc.ExternalProcessor_ProcessServer,
	ctx *RequestContext,
	size int,
	limit int,
) error {
	logFullDuplexResponseOverLimit(ctx, size, limit)
	response := r.cutResponseBodyReply(ctx, errFullDuplexResponseTooLarge)
	if err := sendFullDuplexResponseBodyReply(stream, response, nil, true, ctx); err != nil {
		return err
	}
	responseBodyReplySent(ctx, response, true)
	return nil
}

// refuseOversizedFullDuplexReply answers with a 502 in place of an answer
// whose reply would not fit the one ExtProc message that carries it while the
// response header reply is held. The answer's own paths call it before they
// cache, store or record the answer as delivered.
func (r *OpenAIRouter) refuseOversizedFullDuplexReply(ctx *RequestContext, size int) *ext_proc.ProcessingResponse {
	if ctx == nil || ctx.fullDuplexResponse == nil || ctx.fullDuplexResponse.heldHeaders == nil {
		return nil
	}
	limit := r.fullDuplexResponseLimit()
	if size <= limit {
		return nil
	}
	logFullDuplexResponseOverLimit(ctx, size, limit)
	return r.invalidUpstreamResponse(ctx, "The selected model returned an invalid response")
}

func logFullDuplexResponseOverLimit(ctx *RequestContext, size int, limit int) {
	logging.ComponentWarnEvent("extproc", "full_duplex_response_over_limit", map[string]interface{}{
		"request_id": ctx.RequestID,
		"bytes":      size,
		"limit":      limit,
	})
}

// sendFullDuplexResponseBodyReply sends a response body reply in the shape
// FULL_DUPLEX_STREAMED requires: the bytes for the client, its mutation or
// else the upstream part, as a streamed_response, or as several when the
// headers are already out and the bytes exceed fullDuplexResponseChunkBytes.
// A held header reply goes
// first, carrying the body reply's header mutations; an immediate response
// replaces it. Empty parts of a held stream are not sent while the header
// reply is held, because a body reply cannot precede it.
func sendFullDuplexResponseBodyReply(
	stream ext_proc.ExternalProcessor_ProcessServer,
	response *ext_proc.ProcessingResponse,
	part []byte,
	endOfStream bool,
	ctx *RequestContext,
) error {
	state := ctx.fullDuplexResponse
	if response == nil {
		response = buildResponseBodyContinueResponse(nil, nil)
	}
	if response.GetImmediateResponse() != nil {
		state.heldHeaders = nil
		state.answered = true
		return sendResponse(stream, response, "response body")
	}
	common := response.GetResponseBody().GetResponse()
	if common == nil {
		response = buildResponseBodyContinueResponse(nil, nil)
		common = response.GetResponseBody().GetResponse()
	}
	body := fullDuplexReplyBody(common, part)
	held := state.heldHeaders
	if held != nil {
		if len(body) == 0 && !state.ended {
			return nil
		}
		state.heldHeaders = nil
		headers := held.GetResponseHeaders()
		if headers.Response == nil {
			headers.Response = &ext_proc.CommonResponse{}
		}
		if common.HeaderMutation != nil {
			headers.Response.HeaderMutation = sequenceHeaderMutations(headers.Response.HeaderMutation, common.HeaderMutation)
		}
		if err := sendResponse(stream, held, "response header"); err != nil {
			return err
		}
	} else if len(common.GetHeaderMutation().GetSetHeaders()) > 0 || len(common.GetHeaderMutation().GetRemoveHeaders()) > 0 {
		logging.Debugf("[FullDuplexResponse] Omitting header mutations on body response in FULL_DUPLEX_STREAMED mode per ExtProc specification")
	}
	common.HeaderMutation = nil
	// A held reply was checked against the message limit before its headers
	// went out. Any other part may still outgrow one message.
	for held == nil && len(body) > fullDuplexResponseChunkBytes {
		chunk := buildResponseBodyContinueResponse(streamedBodyMutation(body[:fullDuplexResponseChunkBytes], false), nil)
		if err := sendResponse(stream, chunk, "response body"); err != nil {
			return err
		}
		body = body[fullDuplexResponseChunkBytes:]
	}
	common.BodyMutation = streamedBodyMutation(body, endOfStream)
	return sendResponse(stream, response, "response body")
}

func streamedBodyMutation(body []byte, endOfStream bool) *ext_proc.BodyMutation {
	return &ext_proc.BodyMutation{
		Mutation: &ext_proc.BodyMutation_StreamedResponse{
			StreamedResponse: &ext_proc.StreamedBodyResponse{Body: body, EndOfStream: endOfStream},
		},
	}
}

// fullDuplexReplyBody returns the bytes a body reply gives the client: its
// mutation, else the upstream part.
func fullDuplexReplyBody(common *ext_proc.CommonResponse, part []byte) []byte {
	switch mutation := common.GetBodyMutation().GetMutation().(type) {
	case *ext_proc.BodyMutation_Body:
		return mutation.Body
	case *ext_proc.BodyMutation_ClearBody:
		if mutation.ClearBody {
			return nil
		}
	}
	return part
}
