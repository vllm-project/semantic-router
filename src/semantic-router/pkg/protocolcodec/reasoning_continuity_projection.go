package protocolcodec

import (
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// rejectReasoningContinuity guards codecs that cannot carry continuity blocks
// when they are called directly; the engine projects replies before them.
func rejectReasoningContinuity(format llmprotocol.WireFormat, required llmprotocol.CapabilitySet) error {
	if !required.Supports(llmprotocol.CapabilityReasoningContinuity) {
		return nil
	}
	return llmprotocol.RequireCapabilities(format, llmprotocol.Capabilities(), llmprotocol.Capabilities(llmprotocol.CapabilityReasoningContinuity))
}

// projectReasoningContinuity drops reply blocks the client cannot represent.
// Other request continuity remains fail-closed; Responses blobs are dropped
// by request encoders for formats that cannot carry them.
func projectReasoningContinuity(
	source, target llmprotocol.WireFormat,
	capabilities llmprotocol.CapabilitySet,
	response *llmprotocol.Response,
) llmprotocol.Diagnostics {
	output, _, dropped := projectReasoningItems(response.Output, target, capabilities)
	var alternatives [][]llmprotocol.OutputItem
	for index, items := range response.Alternatives {
		projected, changed, droppedAlternative := projectReasoningItems(items, target, capabilities)
		if !changed {
			continue
		}
		if alternatives == nil {
			alternatives = append([][]llmprotocol.OutputItem(nil), response.Alternatives...)
		}
		alternatives[index], dropped = projected, dropped || droppedAlternative
	}
	response.Output = output
	if alternatives != nil {
		response.Alternatives = alternatives
	}
	if !dropped {
		return nil
	}
	return reasoningContinuityDropped(source, target)
}

// projectReasoningContinuityEvent is the streaming counterpart. The returned
// error omits a delta that carries only a continuity block; the caller reports
// the drop once per stream.
func projectReasoningContinuityEvent(target llmprotocol.WireFormat, capabilities llmprotocol.CapabilitySet, event llmprotocol.Event) error {
	if event.Content == nil || reasoningDetailRepresentable(event.Content.ReasoningDetail, target, capabilities) {
		return nil
	}
	return ErrOmitStreamEvent
}

func reasoningContinuityDropped(source, target llmprotocol.WireFormat) llmprotocol.Diagnostics {
	return llmprotocol.Diagnostics{{
		Source: source, Target: target,
		Field:  "reasoning_details",
		Action: llmprotocol.DiagnosticDropped,
		Reason: "typed reasoning continuity blocks have no representation in the client format; the reasoning text is kept",
	}}
}

// Project a private copy only when the client needs a different wire
// representation. An item left without content is omitted.
func projectReasoningItems(items []llmprotocol.OutputItem, target llmprotocol.WireFormat, capabilities llmprotocol.CapabilitySet) (kept []llmprotocol.OutputItem, changed, dropped bool) {
	for index, item := range items {
		content, lost := projectReasoningContent(item.Content, target, capabilities)
		if content != nil {
			if !changed {
				kept = slices.Clone(items)[:index]
				changed = true
			}
			dropped = dropped || lost
			if len(content) == 0 {
				continue
			}
			item.Content = content
		}
		if changed {
			kept = append(kept, item)
		}
	}
	if !changed {
		kept = items
	}
	return kept, changed, dropped
}

// A nil slice means every detail already fits the client.
func projectReasoningContent(blocks []llmprotocol.Content, target llmprotocol.WireFormat, capabilities llmprotocol.CapabilitySet) ([]llmprotocol.Content, bool) {
	var content []llmprotocol.Content
	var signed strings.Builder
	dropped := false
	for i, block := range blocks {
		if !reasoningDetailRepresentable(block.ReasoningDetail, target, capabilities) {
			if content == nil {
				content = slices.Clone(blocks)[:i]
			}
			thinking, ok := claudeThinking(block.ReasoningDetail)
			if target != llmprotocol.AnthropicMessagesV1 || !ok {
				dropped = true
				continue
			}
			signed.WriteString(thinking.Text)
			block = thinking
		} else if signed.Len() > 0 && block.Kind == llmprotocol.ContentReasoning && block.Signature == "" {
			text, before := thinkingDisplay(block.Text, signed.String())
			if text == "" {
				continue
			}
			block.Text = text
			if before {
				content = slices.Insert(content, 0, block)
				continue
			}
		}
		if content != nil {
			content = append(content, block)
		}
	}
	return content, dropped
}

// A Claude signature covers the exact text. Never attach it to the display
// string or interpret data from another format as redacted thinking.
func claudeThinking(detail *llmprotocol.ReasoningDetail) (llmprotocol.Content, bool) {
	if !detail.Format.Set() || detail.Format.Value != llmprotocol.ReasoningFormatAnthropicClaude {
		return llmprotocol.Content{}, false
	}
	switch detail.Type {
	case llmprotocol.ReasoningDetailText:
		// Claude can withhold the text and return only its signature.
		// Messages represents absent or null text with an empty string.
		if detail.Signature.Set() && detail.Signature.Value != "" {
			return llmprotocol.Content{
				Kind: llmprotocol.ContentReasoning, Reasoning: llmprotocol.ReasoningScopeText,
				Text: detail.Text.Value, Signature: detail.Signature.Value,
			}, true
		}
	case llmprotocol.ReasoningDetailEncrypted:
		if detail.Data.Set() && detail.Data.Value != "" {
			return llmprotocol.Content{
				Kind: llmprotocol.ContentReasoning, Reasoning: llmprotocol.ReasoningScopeRedacted,
				Signature: detail.Data.Value,
			}, true
		}
	}
	return llmprotocol.Content{}, false
}

// OpenRouter mirrors signed text in reasoning. A mixed reply can also
// display a summary before the signed text. Keep that text in its place.
func thinkingDisplay(display, signed string) (text string, before bool) {
	if rest, ok := strings.CutPrefix(display, signed); ok {
		return rest, false
	}
	if rest, ok := strings.CutSuffix(display, signed); ok {
		return rest, true
	}
	return display, false
}

func reasoningDetailRepresentable(detail *llmprotocol.ReasoningDetail, target llmprotocol.WireFormat, capabilities llmprotocol.CapabilitySet) bool {
	if detail == nil {
		return true
	}
	if llmprotocol.IsResponsesReasoning(detail) {
		return target == llmprotocol.OpenAIResponsesV1
	}
	return capabilities.Supports(llmprotocol.CapabilityReasoningContinuity)
}

// requireReasoningRepresentation guards direct codec calls after the capability
// check: continuity wire representations are not interchangeable.
func requireReasoningRepresentation(target llmprotocol.WireFormat, contents []llmprotocol.Content) error {
	capabilities := llmprotocol.Capabilities()
	if target == llmprotocol.OpenAIChatV1 {
		capabilities = (OpenAIChatCodec{}).Capabilities()
	}
	for _, content := range contents {
		if !reasoningDetailRepresentable(content.ReasoningDetail, target, capabilities) {
			return rejectReasoningContinuity(target, llmprotocol.Capabilities(llmprotocol.CapabilityReasoningContinuity))
		}
	}
	return nil
}
