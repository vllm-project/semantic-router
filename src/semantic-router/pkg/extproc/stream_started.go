package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

var _ routing.ResponseRefusalSession = (*routingSession)(nil)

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

// ResponseRefusal tells the standalone gateway whether the primary's
// streamed answer was refused before any of it, read in the backend's wire
// format, for a request whose decision asks another vendor on a refusal
// and has a candidate on one: such a call falls back before its client
// receives a byte (sessionFallback.refused). A Chat backend's stream is
// held and asked again in the response phases instead
// (replayFilteredEmptyStream). Nil for any other request.
func (s *routingSession) ResponseRefusal() func([]byte) (bool, bool) {
	ctx := s.ctx
	if ctx == nil || !ctx.ExpectStreamingResponse || ctx.LooperRequest || ctx.LooperStreamingActive || ctx.Hop != nil ||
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

// candidateStarted is ResponseStarted for a fallback candidate, in its own
// backend's wire format.
func (s *routingSession) candidateStarted(candidate *fallbackCandidate) func([]byte) bool {
	engine, err := s.router.protocolEngineForReply(s.ctx, resolveResponseVendor(candidate.dispatch.profile), s.ctx.SemanticRequest)
	if err != nil {
		return nil
	}
	return streamStarted(s.ctx, engine, candidate.dispatch.targetFormat)
}

// streamStarted reads the start of a streamed answer in format; nil for a
// request that does not stream.
func streamStarted(ctx *RequestContext, engine *protocolcodec.Engine, format llmprotocol.WireFormat) func([]byte) bool {
	if ctx == nil || !ctx.ExpectStreamingResponse {
		return nil
	}
	return func(head []byte) bool { return engine.StreamStarted(format, head) }
}
