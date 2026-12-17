package protocolcodec

import (
	"context"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// StreamStarted reports whether head, the first bytes of a stream in format,
// carries the start of the answer: text, reasoning, a tool call or image
// progress, or a finished item or response, failed ones included. A stream
// that has sent only its opening, such as a role, an empty text part, usage or
// keep-alive comments, has not started. Bytes the format's decoder refuses
// count as started, so the response path reports them as it would.
func (engine *Engine) StreamStarted(format llmprotocol.WireFormat, head []byte) bool {
	pair, err := engine.codec(format)
	if err != nil || !pair.buffered.Capabilities().Supports(llmprotocol.CapabilityStreaming) {
		return true
	}
	decoder := pair.stream.NewDecoder(llmprotocol.StreamContext{
		Context: context.Background(), Source: format, Target: format,
	}, engine.strictStreamPolicy())
	events, _, err := decoder.Push(head)
	return err != nil || slices.ContainsFunc(events, startsAnswer)
}

func startsAnswer(event llmprotocol.Event) bool {
	switch event.Type {
	case llmprotocol.EventOutputTextDelta, llmprotocol.EventReasoningDelta:
		return event.Delta != ""
	case llmprotocol.EventOutputItemStarted:
		return event.ToolCall != nil
	case llmprotocol.EventImageGenerationProgress, llmprotocol.EventOutputItemCompleted,
		llmprotocol.EventResponseCompleted, llmprotocol.EventResponseFailed:
		return true
	default:
		return false
	}
}
