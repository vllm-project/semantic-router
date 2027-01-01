package llmprotocol

import "slices"

// ProjectResponsesReasoning applies the destination's replay policy to a copy.
// Other continuity formats remain fail-closed at the capability/codec checks.
func ProjectResponsesReasoning(request Request, target WireFormat, openAIHosted bool) (Request, Diagnostics) {
	var diagnostics Diagnostics
	dropped := func(field, reason string) {
		diagnostics = append(diagnostics, Diagnostic{
			Source: request.Trusted.SourceFormat, Target: target,
			Field: field, Action: DiagnosticDropped, Reason: reason,
		})
	}
	mayBeLeftOut := func(part Content) bool {
		switch {
		case part.Kind != ContentReasoning:
			return false
		case IsResponsesReasoning(part.ReasoningDetail):
			return !openAIHosted
		default:
			return openAIHosted && part.ReasoningDetail == nil && part.Signature == ""
		}
	}
	withheld := false
	if request.IncludeEncryptedReasoning && !openAIHosted {
		request.IncludeEncryptedReasoning = false
		withheld = true
		dropped("include", "the destination does not receive Responses encrypted reasoning")
	}
	messages := make([]Message, 0, len(request.Messages))
	for _, message := range request.Messages {
		if !slices.ContainsFunc(message.Content, mayBeLeftOut) {
			messages = append(messages, message)
			continue
		}
		content := make([]Content, 0, len(message.Content))
		for at := 0; at < len(message.Content); {
			block := message.Content[at]
			if block.Kind != ContentReasoning {
				content = append(content, block)
				at++
				continue
			}
			end := at + 1
			for end < len(message.Content) && message.Content[end].Kind == ContentReasoning {
				end++
			}
			hasBlob := false
			for _, part := range message.Content[at:end] {
				hasBlob = hasBlob || IsResponsesReasoning(part.ReasoningDetail)
			}
			for _, part := range message.Content[at:end] {
				switch {
				case IsResponsesReasoning(part.ReasoningDetail):
					if openAIHosted {
						content = append(content, part)
					} else {
						withheld = true
						dropped("input[].encrypted_content", "Responses encrypted reasoning is incompatible with the destination")
					}
				case openAIHosted && part.ReasoningDetail == nil && part.Signature == "":
					if hasBlob && part.Reasoning == ReasoningScopeSummary {
						content = append(content, part)
					} else {
						dropped("input[].reasoning", "OpenAI-hosted Responses requires encrypted reasoning history")
					}
				default:
					content = append(content, part)
				}
			}
			at = end
		}
		if len(content) == len(message.Content) {
			messages = append(messages, message)
			continue
		}
		if len(content) > 0 {
			message.Content = content
			messages = append(messages, message)
		}
	}
	if withheld && target == OpenAIResponsesV1 {
		projected := request
		projected.Messages = messages
		projected, searches := withoutReplayedSearches(projected, target)
		messages = projected.Messages
		diagnostics = append(diagnostics, searches...)
		clearResponsesItemIDs(messages)
	}
	if len(diagnostics) == 0 {
		return request, nil
	}
	request.Messages = messages
	request.Generation++
	return request, diagnostics
}

// withoutReplayedSearches sends a Responses backend that does not receive the
// encrypted reasoning the history without its hosted tool items, such as a
// web_search_call. OpenAI refuses an item a reasoning model returned when the
// reasoning item that produced it is missing ("provided without its required
// 'reasoning' item"), and unlike the other items, a hosted tool item cannot go
// without its id. The answer that used the results stays in the history,
// with its URL citations, which name their URLs.
func withoutReplayedSearches(request Request, target WireFormat) (Request, Diagnostics) {
	projected, dropped := ProjectServerToolHistory(request, target, func(content Content) bool {
		return content.ServerToolFormat() != OpenAIResponsesV1
	})
	for index := range dropped {
		dropped[index].Reason = "hosted tool calls left out for a backend that does not receive the encrypted reasoning they belong to"
	}
	return projected, dropped
}

// clearResponsesItemIDs sends the other items without their ids once the
// encrypted reasoning the client sent or asked for is withheld. A Responses
// backend ties the id of each item in a reply to that reply's reasoning item
// and refuses the id when the reasoning item is missing, as it then is.
// Without an id the item is ordinary input. Reasoning and image generation
// items keep their ids, which the API requires.
func clearResponsesItemIDs(messages []Message) {
	for index := range messages {
		if !requiresResponsesItemID(messages[index].Content) {
			messages[index].ID = ""
		}
	}
}

func requiresResponsesItemID(content []Content) bool {
	for _, block := range content {
		if block.Kind == ContentReasoning || block.Kind == ContentGeneratedImage {
			return true
		}
	}
	return false
}

// WithoutEncryptedReasoning leaves encrypted reasoning out of a request to a
// Responses backend that takes such, with the summaries that belong to it, in the
// messages up to and including the one at last. What a backend would refuse
// without its reasoning goes with it, as in ProjectResponsesReasoning: the ids of
// the other items, and the hosted searches.
func WithoutEncryptedReasoning(request Request, last int) Request {
	messages := make([]Message, 0, len(request.Messages))
	for index, message := range request.Messages {
		encrypted := slices.ContainsFunc(message.Content, func(content Content) bool { return IsResponsesReasoning(content.ReasoningDetail) })
		if index <= last && encrypted {
			message.Content = slices.DeleteFunc(slices.Clone(message.Content), func(content Content) bool { return content.Kind == ContentReasoning })
			if len(message.Content) == 0 {
				continue
			}
		}
		messages = append(messages, message)
	}
	request.Messages = messages
	request, _ = withoutReplayedSearches(request, OpenAIResponsesV1)
	clearResponsesItemIDs(request.Messages)
	request.Generation++
	return request
}
