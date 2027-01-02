package llmprotocol

import "slices"

// ReasoningHistory is what a Chat Completions backend does with the reasoning
// of earlier replies that a request sends back in reasoning_content. OpenAI's
// API has no such field, so every provider has a rule of its own.
type ReasoningHistory string

const (
	// ReasoningHistoryAccepted takes it where there is any, as vLLM does.
	ReasoningHistoryAccepted ReasoningHistory = "accepted"
	// ReasoningHistoryRefused answers a history that has any with a 400, as
	// Groq does.
	ReasoningHistoryRefused ReasoningHistory = "refused"
	// ReasoningHistoryRequired answers a history in which a reply has none with
	// a 400, as DeepSeek does while its model thinks.
	ReasoningHistoryRequired ReasoningHistory = "required"
)

// ReasoningHistories lists the values a provider or a model can declare.
func ReasoningHistories() []string {
	return []string{string(ReasoningHistoryAccepted), string(ReasoningHistoryRefused), string(ReasoningHistoryRequired)}
}

// ProjectReasoningHistory fits the reasoning in a request's history to what its
// Chat backend takes. A backend that refuses it gets the replies without. One
// that requires it gets a space for a reply that has none: those of another
// model, and those whose reasoning the client dropped or never got. The caller
// must surface the returned diagnostics.
func ProjectReasoningHistory(request Request, target WireFormat, takes ReasoningHistory) (Request, Diagnostics) {
	if target != OpenAIChatV1 {
		return request, nil
	}
	switch takes {
	case ReasoningHistoryRequired:
		if slices.ContainsFunc(request.Messages, func(message Message) bool {
			return message.Role == RoleAssistant && !slices.ContainsFunc(message.Content, func(content Content) bool { return isReasoning(content) && content.Text != "" })
		}) {
			request.BlankReasoning = true
			request.Generation++ // The source envelope still lacks it.
		}
		return request, nil
	case ReasoningHistoryRefused:
		return withoutReasoningHistory(request, target)
	}
	return request, nil
}

func withoutReasoningHistory(request Request, target WireFormat) (Request, Diagnostics) {
	var messages []Message
	for index, message := range request.Messages {
		if message.Role != RoleAssistant || !slices.ContainsFunc(message.Content, isReasoning) {
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages)
		}
		messages[index].Content = slices.DeleteFunc(slices.Clone(message.Content), isReasoning)
	}
	if messages == nil {
		return request, nil
	}
	// A reply that was all reasoning has nothing left to send.
	request.Messages = slices.DeleteFunc(messages, func(message Message) bool {
		return message.Role == RoleAssistant && len(message.Content) == 0
	})
	request.Generation++ // The source envelope still carries the reasoning.
	return request, Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: "reasoning", Action: DiagnosticDropped,
		Reason: "the backend refuses a history with reasoning in it",
	}}
}

func isReasoning(content Content) bool { return content.Kind == ContentReasoning }
