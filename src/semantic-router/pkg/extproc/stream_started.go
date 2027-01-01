package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

var (
	_ routing.ResponseRefusalSession = (*routingSession)(nil)
	_ routing.StreamedAnswerSession  = (*routingSession)(nil)
)

// ResponseStarted tells the standalone gateway when the primary's streamed
// answer has started, read in the backend's wire format. Until it has, the
// call's first-byte timeout runs, so a stream that opens with a role or an
// empty chunk and then stalls fails over before its client receives a byte.
func (s *routingSession) ResponseStarted() func([]byte) bool {
	engine, err := s.router.protocolEngineForBackend(s.ctx)
	if err != nil {
		return nil
	}
	backend, _ := responseWireFormats(s.ctx)
	return streamStarted(s.ctx, engine, backend)
}

// StreamedAnswer lets the standalone gateway ask the primary for a whole answer as a
// stream. A model that writes for longer than the first-byte timeout then isn't taken for
// a stalled one, and a stalled one is still left in time.
func (s *routingSession) StreamedAnswer() *routing.StreamedAnswer {
	engine, err := s.router.protocolEngineForBackend(s.ctx)
	if err != nil {
		return nil
	}
	backend, _ := responseWireFormats(s.ctx)
	return streamedAnswer(s.ctx, engine, backend)
}

// ResponseRefusal tells the standalone gateway whether the primary's
// streamed answer was refused before any of it, read in the backend's wire
// format, for a request whose decision asks another vendor on a refusal
// and has a candidate on one: such a call falls back before its client
// receives a byte (sessionFallback.refused). A Chat backend's stream is
// held and asked again in the response phases instead
// (replayFilteredEmptyStream). Nil for any other request.
func (s *routingSession) ResponseRefusal() func([]byte) (bool, bool) {
	ctx := s.ctx
	if ctx == nil || !ctx.ExpectStreamingResponse || ctx.LooperRequest || ctx.Hop != nil ||
		onRefusal(ctx) != config.OnRefusalSwitchVendor {
		return nil
	}
	backend, _ := responseWireFormats(ctx)
	if backend == llmprotocol.OpenAIChatV1 || s.router.otherVendorCandidate(ctx, s.router.modelVendor(ctx, ctx.VSRSelectedModel)) == nil {
		return nil
	}
	engine, err := s.router.protocolEngineForBackend(ctx)
	if err != nil {
		return nil
	}
	return func(head []byte) (bool, bool) { return engine.StreamRefused(backend, head) }
}

// readCandidate sets ResponseStarted and StreamedAnswer on a fallback candidate's call, in
// its own backend's wire format.
func (s *routingSession) readCandidate(call *routing.Call, candidate *fallbackCandidate) {
	engine, err := s.router.protocolEngineForReply(s.ctx, resolveResponseVendor(candidate.dispatch.profile), s.ctx.SemanticRequest)
	if err != nil {
		return
	}
	call.Started = streamStarted(s.ctx, engine, candidate.dispatch.targetFormat)
	call.Streamed = streamedAnswer(s.ctx, engine, candidate.dispatch.targetFormat)
}

// streamStarted reads the start of a streamed answer in format; nil for a
// request that does not stream.
func streamStarted(ctx *RequestContext, engine *protocolcodec.Engine, format llmprotocol.WireFormat) func([]byte) bool {
	if ctx == nil || !ctx.ExpectStreamingResponse {
		return nil
	}
	return func(head []byte) bool { return engine.StreamStarted(format, head) }
}

// streamedAnswer is nil for a request that streams, and for one that asks for no answer.
func streamedAnswer(ctx *RequestContext, engine *protocolcodec.Engine, format llmprotocol.WireFormat) *routing.StreamedAnswer {
	if ctx == nil || ctx.ExpectStreamingResponse || ctx.SemanticRequest == nil || isCountTokensRequest(ctx) || engine.WholeAnswer(format) == nil {
		return nil
	}
	return &routing.StreamedAnswer{
		Ask:     func(body []byte) []byte { return protocolcodec.AskForStream(format, body) },
		Started: func(head []byte) bool { return engine.StreamStarted(format, head) },
		Read:    func() routing.AnswerReader { return engine.WholeAnswer(format) },
	}
}
