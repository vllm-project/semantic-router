package extproc

import (
	"context"
	"fmt"
	"net/http"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// A gateway can end a Chat Completions stream at once with finish_reason
// content_filter and no answer, while it answers the same request in full
// when it is not streamed, as one does today for a whole model family; some
// of its models stream their reasoning first. The Router holds what such a
// stream sends its client until the model's first answer: text, a tool call
// or an image. A stream that ends filtered before any answer is asked of the
// same model again, unstreamed, and the client reads that answer as its
// stream, with none of the reasoning held. A stream whose answer reached the
// client is never asked again.

// contentHold is the client frames of a stream before the model's first
// answer, its reasoning included, held until that answer arrives or the
// stream ends.
type contentHold struct {
	frames   []byte
	released bool
	// toEnd holds the answer too, for a guard that can have another model go
	// on from it, for as long as it can still be the one that ends its turn.
	toEnd bool
	// answer is the client's stream of another call's answer, which it gets in
	// place of the frames.
	answer []byte
	// quiet is when the client last got bytes of the held stream, or when
	// the hold began.
	quiet time.Time
}

// holdKeepaliveInterval is how long a held stream stays quiet before its
// client gets an SSE comment. A model can reason for minutes before it
// answers, and clients and proxies give a silent response up: an agent
// client may wait 60 s for the headers, which a proxy can send with the
// first body bytes, and nginx reads for 60 s by default.
const holdKeepaliveInterval = 15 * time.Second

// holdKeepalive is the comment a held stream sends; an SSE client ignores it.
var holdKeepalive = []byte(": keep-alive\n\n")

// holdsBeforeContent reports whether a stream's frames wait for its first
// answer: a client's stream from a Chat Completions backend, which the
// Router can ask again because the request names its candidate.
func holdsBeforeContent(ctx *RequestContext) bool {
	return ctx.IsStreamingResponse && ctx.TargetFormat == llmprotocol.OpenAIChatV1 &&
		ctx.SemanticRequest != nil && ctx.SemanticRequest.Stream && ctx.VSRSelectedCandidate != nil &&
		!ctx.LooperRequest && !ctx.LooperStreamingActive && !ctx.UpstreamResponseGzip
}

// startContentHold decides, at a stream's first part, whether its frames wait
// for its first answer, or for its end.
func (r *OpenAIRouter) startContentHold(ctx *RequestContext) {
	if ctx.contentHold == nil {
		toEnd := !ctx.UpstreamResponseGzip && r.escalates(ctx)
		ctx.contentHold = &contentHold{released: !toEnd && !holdsBeforeContent(ctx), toEnd: toEnd}
	}
}

// pass is what the client receives for one part of a stream: nothing but a
// keepalive while its frames wait, then every frame held with the part's own,
// once they no longer do, the stream fails or it ends, or the answer of
// another call that took the stream's place.
func (hold *contentHold) pass(ctx *RequestContext, response *ext_proc.ProcessingResponse, part []byte, endOfStream bool) *ext_proc.ProcessingResponse {
	if hold == nil || hold.released {
		return response
	}
	hold.frames = append(hold.frames, clientStreamBytes(response, part)...)
	if !endOfStream && !ctx.StreamingAborted && hold.waits(ctx.SemanticStreamState) {
		return heldStreamPart(hold.keepalive(ctx, time.Now()))
	}
	frames := hold.frames
	if hold.answer != nil {
		frames = hold.answer
	}
	hold.frames, hold.answer, hold.released = nil, nil, true
	return heldStreamPart(frames)
}

// waits reports whether the frames of a stream still wait for its answer or,
// held to its end, for the rest of one that can end its turn.
func (hold *contentHold) waits(state *semanticResponseStreamState) bool {
	if state == nil || !state.sawAnswer {
		return true
	}
	return hold.toEnd && state.mayEndTurn() && len(hold.frames) <= responseGuardHoldLimit
}

// guardHoldsStream reports whether the Router holds a streamed answer until
// the guard has read it.
func (ctx *RequestContext) guardHoldsStream() bool {
	hold := ctx.contentHold
	return ctx.ResponseGuardHold != nil || hold != nil && hold.toEnd && !hold.released
}

// keepalive is what a held stream sends its client at now: an SSE comment
// once it has been quiet for holdKeepaliveInterval, else nothing.
func (hold *contentHold) keepalive(ctx *RequestContext, now time.Time) []byte {
	switch ctx.SourceFormat {
	case llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1:
	default:
		return nil
	}
	if hold.quiet.IsZero() {
		hold.quiet = now
		return nil
	}
	if now.Sub(hold.quiet) < holdKeepaliveInterval {
		return nil
	}
	hold.quiet = now
	return holdKeepalive
}

// replayFilteredEmptyStream asks the model again, unstreamed, for the answer
// of a held stream that ended content_filter with no answer, settles the
// stream with that answer and holds it as the client's stream. It returns
// false, and settles nothing, for any other stream or when the second call
// gives no answer: the client then receives the stream as it was.
func (r *OpenAIRouter) replayFilteredEmptyStream(ctx *RequestContext, streamErr error) bool {
	hold, state := ctx.contentHold, ctx.SemanticStreamState
	if hold == nil || hold.released || !holdsBeforeContent(ctx) || streamErr != nil || ctx.StreamingAborted ||
		state == nil || state.sawAnswer || !state.delivered() || state.stop != llmprotocol.StopContentFilter {
		return false
	}
	started := time.Now()
	fields := map[string]interface{}{"request_id": ctx.RequestID, "model": ctx.VSRSelectedModel}
	answer, err := r.unstreamedAnswer(ctx)
	var frames []byte
	if err == nil {
		// Both calls were made and paid for, so the answer reports both when
		// each counted.
		if usage, addErr := llmprotocol.AddUsage(state.usage, answer.Usage); addErr == nil && usage.State == llmprotocol.UsageAvailable {
			answer.Usage = usage
		}
		frames, err = r.encodeReplayedStream(ctx, answer)
	}
	fields["duration_ms"] = time.Since(started).Milliseconds()
	if err != nil {
		addStreamFailureReason(fields, "error", err, true)
		logging.ComponentWarnEvent("extproc", "empty_stream_replay_failed", fields)
		return false
	}
	logging.ComponentEvent("extproc", "empty_stream_replayed", fields)
	hold.answer = frames
	if ctx.BenchmarkInferenceCalls > 0 {
		ctx.BenchmarkInferenceCalls++
	}
	r.finalizeSemanticStreamingResponseWith(ctx, nil, func(*llmprotocol.Response) *llmprotocol.Response {
		ctx.SemanticResponse = answer
		return answer
	})
	return true
}

// unstreamedAnswer sends the request to the model that streamed it again, as
// that model received it but unstreamed, and decodes the answer for the
// client. The stream's rate limit and spend reservation cover both calls.
func (r *OpenAIRouter) unstreamedAnswer(ctx *RequestContext) (*llmprotocol.Response, error) {
	callCtx := ctx.TraceContext
	if callCtx == nil {
		callCtx = context.Background()
	}
	model := candidateModelIdentity(*ctx.VSRSelectedCandidate)
	dispatch, err := r.resolveProviderDispatchForCandidate(model, ctx.VSRSelectedDecisionName, r.candidateReasoningChoice(ctx, model), ctx)
	if err != nil {
		return nil, err
	}
	request, err := r.encodeUnstreamedRequest(dispatch, ctx)
	if err != nil {
		return nil, err
	}
	headers := fallbackRequestHeaders(ctx, dispatch.profile, r.fallbackOrchestratorForContext(ctx))
	var body []byte
	var status int
	if r.fallbackCaller != nil {
		body, status, err = r.fallbackCaller(callCtx, model, request, headers)
	} else {
		// Bounded as the structured output pass's second call is.
		body, status, err = r.dispatchProviderHTTP(callCtx, ctx, dispatch, providerCall{
			name: "empty_stream_replay", body: request, headers: headers,
			timeout: r.structuredOutputTimeout(ctx, dispatch),
		})
	}
	if err != nil {
		return nil, err
	}
	if status < http.StatusOK || status >= http.StatusMultipleChoices {
		return nil, fmt.Errorf("the unstreamed call answered HTTP %d", status)
	}
	engine, err := r.protocolEngineForReply(ctx, resolveResponseVendor(dispatch.profile), ctx.SemanticRequest)
	if err != nil {
		return nil, err
	}
	mutation := clientResponseMutationWithIDs(ctx, dispatch.targetFormat, r.toolCallIDShortener(ctx, func() string { return model }))
	translated, err := engine.TranslateResponse(dispatch.targetFormat, ctx.SourceFormat, body, mutation)
	if err != nil {
		return nil, err
	}
	answer := translated.Response
	answer.ID = heldStreamResponseID(ctx)
	if answer.Model == "" {
		answer.Model = model
	}
	return &answer, nil
}

// encodeUnstreamedRequest encodes the request as the streamed call's was
// encoded, from the request as dispatched, without its stream. Its
// diagnostics were reported with the streamed call's.
func (r *OpenAIRouter) encodeUnstreamedRequest(dispatch *providerDispatch, ctx *RequestContext) ([]byte, error) {
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, err
	}
	format := dispatch.targetFormat
	request := *ctx.SemanticRequest
	request.Stream, request.StreamOptions = false, llmprotocol.StreamOptions{}
	request.Generation++
	model := dispatch.effectiveBackendModel()
	if policyErr := r.applyPromptCachePolicy(&request, ctx, format, model); policyErr != nil {
		return nil, policyErr
	}
	request, _, err = r.projectRequestForBackendWithDiagnostics(ctx, request, model, format)
	if err != nil {
		return nil, err
	}
	if err = r.fitOutputLimit(selectionRequestContext(ctx), &request, format, r.contextWindowSize(model), r.requestTokenizer(ctx, model)); err != nil {
		return nil, err
	}
	r.requestClientStore(ctx, format, &request)
	r.applyAutomaticPromptCache(&request, ctx, format, model)
	encoded, err := engine.EncodeRequest(format, request, ctx.ProtocolEnvelope)
	if err != nil {
		return nil, err
	}
	return r.adaptProviderRequest(encoded.Body, dispatch, ctx)
}

// encodeReplayedStream renders the second call's answer as the client's
// stream, checked as the response-phase fallback checks a candidate's.
func (r *OpenAIRouter) encodeReplayedStream(ctx *RequestContext, answer *llmprotocol.Response) ([]byte, error) {
	frames, err := r.encodeClientStream(ctx, *answer)
	if err != nil {
		return nil, err
	}
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, err
	}
	if err := engine.ValidateEncodedResponse(frames, true); err != nil {
		return nil, err
	}
	return frames, nil
}
