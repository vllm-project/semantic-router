package protocolcodec

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// projectReasoningSignature drops reasoning signatures from a buffered response
// whose client format cannot carry them, but only when the operator accepted
// that loss. Without the opt-in the capability check that follows still
// refuses the response. The reasoning text is kept.
func projectReasoningSignature(
	policy llmprotocol.Policy,
	source, target llmprotocol.WireFormat,
	capabilities llmprotocol.CapabilitySet,
	response *llmprotocol.Response,
) llmprotocol.Diagnostics {
	if capabilities.Supports(llmprotocol.CapabilityReasoningSignature) ||
		!slices.Contains(policy.AllowedLossyFields, llmprotocol.LossyFieldReasoningSignature) {
		return nil
	}
	output, dropped := withoutReasoningSignatures(response.Output)
	var alternatives [][]llmprotocol.OutputItem
	for index, items := range response.Alternatives {
		projected, droppedAlternative := withoutReasoningSignatures(items)
		if !droppedAlternative {
			continue
		}
		if alternatives == nil {
			alternatives = append([][]llmprotocol.OutputItem(nil), response.Alternatives...)
		}
		alternatives[index], dropped = projected, true
	}
	if !dropped {
		return nil
	}
	response.Output = output
	if alternatives != nil {
		response.Alternatives = alternatives
	}
	return reasoningSignatureDropped(source, target)
}

func reasoningSignatureDropped(source, target llmprotocol.WireFormat) llmprotocol.Diagnostics {
	return llmprotocol.Diagnostics{{
		Source: source, Target: target, Field: llmprotocol.LossyFieldReasoningSignature,
		Action: llmprotocol.DiagnosticApproximated,
		Reason: "the client format cannot carry a reasoning signature; the reasoning text is kept",
	}}
}

// withoutReasoningSignatures never edits the caller's slices. A redacted block is
// nothing but such state and goes.
func withoutReasoningSignatures(items []llmprotocol.OutputItem) ([]llmprotocol.OutputItem, bool) {
	dropped := false
	projected := make([]llmprotocol.OutputItem, 0, len(items))
	for _, item := range items {
		content := make([]llmprotocol.Content, 0, len(item.Content))
		for _, block := range item.Content {
			signed := block.Kind == llmprotocol.ContentReasoning && block.Signature != ""
			dropped = dropped || signed
			if llmprotocol.IsRedactedReasoning(block) {
				continue
			}
			if signed {
				block.Signature = ""
			}
			content = append(content, block)
		}
		item.Content = content
		projected = append(projected, item)
	}
	return projected, dropped
}

// omitRedactedReasoning is what projectReasoningSignature does with a redacted block
// of a stream, which comes whole with its start: all of its events stay out.
func (engine *StreamEngine) omitRedactedReasoning(event *llmprotocol.Event) (llmprotocol.Diagnostics, bool) {
	if !engine.dropsSignatures || !isOutputItemEvent(event.Type) {
		return nil, false
	}
	if event.Type == llmprotocol.EventOutputItemStarted && event.Content != nil && llmprotocol.IsRedactedReasoning(*event.Content) {
		engine.redacted = map[int]bool{event.ItemIndex: true}
		return reasoningSignatureDropped(engine.sourceFormat, engine.targetFormat), true
	}
	return nil, engine.redacted[event.ItemIndex]
}
