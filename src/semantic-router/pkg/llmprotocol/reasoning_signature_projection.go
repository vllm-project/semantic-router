package llmprotocol

import (
	"fmt"
	"slices"
)

// ProjectReasoningSignatures sends the signed reasoning in a request's history
// to a backend whose wire format cannot carry the signature: each block keeps
// its text and loses its signature. A redacted block has no text and stays out,
// and so does a message that held nothing else. A Messages client sends back the
// thinking an Anthropic backend signed, so without this a session that moves to
// another backend fails on every later call. A Messages target keeps the signatures.
// The caller applies it only when the operator lists
// LossyFieldReasoningSignature and the target lacks
// CapabilityReasoningSignature, and must report the returned diagnostic.
func ProjectReasoningSignatures(request Request, target WireFormat) (Request, Diagnostics) {
	if target == AnthropicMessagesV1 {
		return request, nil
	}
	messages, changed := make([]Message, 0, len(request.Messages)), false
	for _, message := range request.Messages {
		if content, unsigned := withoutReasoningSignatures(message.Content); unsigned {
			changed = true
			if len(content) == 0 {
				continue
			}
			message.Content = content
		}
		messages = append(messages, message)
	}
	if !changed {
		return request, nil
	}
	projected := request
	projected.Messages = messages
	projected.Generation++ // The source envelope still carries the signatures.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  LossyFieldReasoningSignature,
		Action: DiagnosticApproximated,
		Reason: "the selected backend cannot accept a reasoning signature; the reasoning text is kept",
	}}
}

// DropSignedReasoning removes signed and redacted reasoning blocks from a
// request's history, for internal paths whose output goes neither back to a
// client nor to the model that signed the thinking, such as the Router
// Memory extractor's Chat history. There a signature or redacted block
// carries nothing the reader can use, so it goes without any lossy opt-in,
// unlike dispatch, where ProjectReasoningSignatures and
// RefuseReasoningSignatures keep the operator's gate. A message left with no
// content goes too. The caller's history is never edited, and the drop is
// reported once however many blocks went.
func DropSignedReasoning(request Request, target WireFormat) (Request, Diagnostics) {
	var messages []Message
	for i, message := range request.Messages {
		content, dropped := withoutSignedReasoning(message.Content)
		if !dropped {
			continue
		}
		if messages == nil {
			messages = append([]Message(nil), request.Messages...)
		}
		messages[i].Content = content
	}
	if messages == nil {
		return request, nil
	}
	projected := request
	projected.Messages = slices.DeleteFunc(messages, func(message Message) bool { return len(message.Content) == 0 })
	projected.Generation++ // The source envelope still carries the signatures.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  LossyFieldReasoningSignature,
		Action: DiagnosticDropped,
		Reason: "signed and redacted reasoning is left out of the internal memory history",
	}}
}

// withoutSignedReasoning copies contents without their signed or redacted
// reasoning blocks, those inside tool results included, and reports whether
// any went. It never edits the caller's slices.
func withoutSignedReasoning(contents []Content) ([]Content, bool) {
	var out []Content
	for i, content := range contents {
		switch {
		case content.Kind == ContentReasoning &&
			(content.Signature != "" || content.Reasoning == ReasoningScopeRedacted):
			if out == nil {
				out = append(make([]Content, 0, len(contents)), contents[:i]...)
			}
			continue
		case content.Kind == ContentToolResult && content.ToolResult != nil:
			nested, dropped := withoutSignedReasoning(content.ToolResult.Content)
			if !dropped {
				break
			}
			result := *content.ToolResult
			result.Content = nested
			content.ToolResult = &result
			if out == nil {
				out = append(make([]Content, 0, len(contents)), contents[:i]...)
			}
		}
		if out != nil {
			out = append(out, content)
		}
	}
	return out, out != nil
}

// ProjectUnsignedReasoning sends a Messages backend the request without the
// reasoning in its history that carries no signature: the summary of an
// OpenAI model's reasoning that a Responses client sends back, a Chat
// client's reasoning_content, or thinking a Messages client got from another
// model. Anthropic takes a thinking block back only with the signature its
// model made, and an Anthropic-compatible gateway answers one without it with
// an empty 500, so the call, and every fallback to a Messages backend, would
// fail. A message left with no content goes too, but not one that sets an
// effort. Other targets get the request as it is.
func ProjectUnsignedReasoning(request Request, target WireFormat) (Request, Diagnostics) {
	if target != AnthropicMessagesV1 {
		return request, nil
	}
	var messages []Message
	for i, message := range request.Messages {
		if !slices.ContainsFunc(message.Content, unsignedReasoning) {
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages)
		}
		messages[i].Content = slices.DeleteFunc(slices.Clone(message.Content), unsignedReasoning)
	}
	if messages == nil {
		return request, nil
	}
	projected := request
	projected.Messages = slices.DeleteFunc(messages, func(message Message) bool { return len(message.Content) == 0 && message.ReasoningEffort == "" })
	projected.Generation++ // The source envelope still carries the reasoning.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  "reasoning",
		Action: DiagnosticDropped,
		Reason: "Anthropic Messages takes back only the thinking its model signed; reasoning without a signature is left out",
	}}
}

// unsignedReasoning is reasoning a Messages backend gets as a thinking block
// without a signature. Redacted thinking carries its data in the signature.
// Typed continuity blocks are left to the encoder, which drops a Responses
// item's encrypted reasoning and refuses the others.
func unsignedReasoning(content Content) bool {
	return content.Kind == ContentReasoning && content.Reasoning != ReasoningScopeRedacted && content.Signature == "" &&
		content.ReasoningDetail == nil
}

// withoutReasoningSignatures copies contents without their reasoning
// signatures and redacted reasoning, those inside tool results included, and
// reports whether there were any. It never edits the caller's slices.
func withoutReasoningSignatures(contents []Content) ([]Content, bool) {
	if !slices.ContainsFunc(contents, carriesReasoningSignature) {
		return contents, false
	}
	out, unsigned := make([]Content, 0, len(contents)), false
	for _, content := range contents {
		switch {
		case IsRedactedReasoning(content):
			unsigned = true
			continue
		case content.Kind == ContentReasoning && content.Signature != "":
			content.Signature, unsigned = "", true
		case content.Kind == ContentToolResult && content.ToolResult != nil:
			if nested, changed := withoutReasoningSignatures(content.ToolResult.Content); changed {
				result := *content.ToolResult
				result.Content = nested
				content.ToolResult, unsigned = &result, true
			}
		}
		out = append(out, content)
	}
	return out, unsigned
}

func carriesReasoningSignature(content Content) bool {
	return IsRedactedReasoning(content) || content.Kind == ContentReasoning && content.Signature != "" ||
		content.Kind == ContentToolResult && content.ToolResult != nil && slices.ContainsFunc(content.ToolResult.Content, carriesReasoningSignature)
}

// IsRedactedReasoning reports reasoning that a Claude's provider redacted: state
// that the model wants back, without a text.
func IsRedactedReasoning(content Content) bool {
	return content.Kind == ContentReasoning && content.Reasoning == ReasoningScopeRedacted
}

// RefuseReasoningSignatures refuses a request whose history holds signed
// reasoning for a backend that cannot accept the signature, naming the first
// signed block as the client sent it. It returns nil for a request without one.
func RefuseReasoningSignatures(request Request) error {
	field, signed := firstReasoningSignature(request.Messages)
	if !signed {
		return nil
	}
	message := "the selected model cannot accept signed thinking in the conversation"
	if field != "" {
		message = field + ": the selected model cannot accept signed thinking"
	}
	return NewError(ErrorUnsupportedFeature, "unsupported_capability", message+OptInHint(LossyFieldReasoningSignature), nil)
}

// firstReasoningSignature names the first signed reasoning block of messages
// as a Messages client sent it, such as messages[1].content[0].signature. The
// name is empty when the client's position of the block is unknown.
func firstReasoningSignature(messages []Message) (string, bool) {
	for at, message := range messages {
		for index, content := range message.Content {
			path, signed := reasoningSignaturePath(content)
			if !signed {
				continue
			}
			if message.SourcePosition == 0 {
				return "", true
			}
			// Decoding splits a client message at its tool results, so the
			// block's index counts the content of the earlier parts as well.
			block := index
			for _, earlier := range messages[:at] {
				if earlier.SourcePosition == message.SourcePosition {
					block += len(earlier.Content)
				}
			}
			return fmt.Sprintf("messages[%d].content[%d]%s", message.SourcePosition-1, block, path), true
		}
	}
	return "", false
}

func reasoningSignaturePath(content Content) (string, bool) {
	if content.Kind == ContentReasoning && content.Signature != "" {
		return ".signature", true
	}
	if content.Kind != ContentToolResult || content.ToolResult == nil {
		return "", false
	}
	for index, nested := range content.ToolResult.Content {
		if path, signed := reasoningSignaturePath(nested); signed {
			return fmt.Sprintf(".content[%d]%s", index, path), true
		}
	}
	return "", false
}
