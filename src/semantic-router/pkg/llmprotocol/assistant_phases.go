package llmprotocol

import "slices"

// NameAssistantPhases tells a GPT which of its earlier messages were remarks on
// the way to a tool call, and which the answer. The model labels them so itself,
// but only the Responses API has a place for the label, so a client of another API
// sends its history without. The model can then take a remark for a final answer
// and stop early:
// https://developers.openai.com/api/docs/guides/reasoning#phase-parameter
// The label follows from the message alone, so it is the same in every request.
func NameAssistantPhases(request Request) Request {
	messages := slices.Clone(request.Messages)
	named := false
	for index := range messages {
		message := &messages[index]
		if message.Role != RoleAssistant || message.Phase != "" ||
			!slices.ContainsFunc(message.Content, func(content Content) bool { return content.Kind == ContentText }) {
			continue
		}
		message.Phase, named = PhaseFinalAnswer, true
		if slices.ContainsFunc(message.Content, func(content Content) bool { return content.ToolCall != nil }) {
			message.Phase = PhaseCommentary
		}
	}
	if !named {
		return request
	}
	request.Messages = messages
	request.Generation++
	return request
}
