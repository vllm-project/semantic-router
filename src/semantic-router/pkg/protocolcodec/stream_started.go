package protocolcodec

import (
	"context"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// StreamStarted reports whether head, the first bytes of a stream in format,
// carries the start of the answer: text, reasoning, a tool call or image
// progress, or a finished item or response, failed ones included. A reasoning
// item starts it before any reasoning text, which a provider may leave out. A
// stream that has sent only its opening, such as a role, an empty text part,
// usage or keep-alive comments, has not started. Bytes the format's decoder
// refuses count as started, so the response path reports them as it would.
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

// StreamRefused reads head, the first bytes of a stream in format, for the
// provider refusing to answer before any of its answer. It is settled once
// head carries the answer's start (startsAnswer, a refusal's own text left
// out) or the stream's end: a model that has started to reason is no longer
// waited for, since it can reason for minutes and the client would have
// nothing meanwhile. It is refused when the stream, or an output item
// before any of the answer, ended with a content_filter stop, Anthropic's
// refusal among them, or with a refusal's text alone. An item that ends
// otherwise leaves it to the stream's end: Chat names its finish on the item
// and ends the response at [DONE]. Bytes the format's decoder refuses settle
// it unrefused, so the response path reports them as it would.
func (engine *Engine) StreamRefused(format llmprotocol.WireFormat, head []byte) (settled, refused bool) {
	pair, err := engine.codec(format)
	if err != nil || !pair.buffered.Capabilities().Supports(llmprotocol.CapabilityStreaming) {
		return true, false
	}
	decoder := pair.stream.NewDecoder(llmprotocol.StreamContext{
		Context: context.Background(), Source: format, Target: format,
	}, engine.strictStreamPolicy())
	events, _, err := decoder.Push(head)
	if err != nil {
		return true, false
	}
	refusalText := false
	for _, event := range events {
		switch {
		case event.Type == llmprotocol.EventResponseCompleted:
			return true, event.StopReason == llmprotocol.StopContentFilter || refusalText
		case event.Type == llmprotocol.EventResponseFailed:
			return true, false
		case event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal:
			refusalText = refusalText || event.Delta != "" || event.Content.Text != ""
		case event.Type == llmprotocol.EventOutputItemCompleted && event.ToolCall == nil:
			if event.StopReason == llmprotocol.StopContentFilter || refusalText {
				return true, true
			}
		case startsAnswer(event):
			return true, false
		}
	}
	return false, false
}

func startsAnswer(event llmprotocol.Event) bool {
	switch event.Type {
	case llmprotocol.EventOutputTextDelta, llmprotocol.EventReasoningDelta:
		return event.Delta != ""
	case llmprotocol.EventOutputItemStarted:
		// Claude sends its thinking block's start and then no text while it
		// thinks, unless the request asks for a summary; OpenAI's Responses
		// API does the same with its reasoning item. A Chat stream names no
		// kind on its item's start.
		return event.ToolCall != nil || event.Content != nil && event.Content.Kind == llmprotocol.ContentReasoning
	case llmprotocol.EventImageGenerationProgress, llmprotocol.EventOutputItemCompleted,
		llmprotocol.EventResponseCompleted, llmprotocol.EventResponseFailed:
		return true
	default:
		return false
	}
}
