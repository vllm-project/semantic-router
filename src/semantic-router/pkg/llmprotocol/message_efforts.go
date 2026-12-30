package llmprotocol

import "slices"

// ProjectMessageEfforts fits the efforts a client sets in the middle of its
// conversation (Message.ReasoningEffort) to a backend. One that takes them gets
// each where it stands. Any other gets the one in force as the request's own: the
// reply is written as the client asks, though the provider reads the prompt anew.
func ProjectMessageEfforts(request Request, target WireFormat, takes bool) Request {
	if !setsMessageEffort(request) {
		return request
	}
	if takes && target != OpenAIChatV1 {
		request.KeepMessageEfforts = true
		return request
	}
	request.Messages, request.ReasoningEffort = WithoutMessageEfforts(request.Messages), EffortInForce(request)
	request.Generation++
	return request
}

// WithMessageEfforts gives request the efforts of its conversation as fit makes
// them. It never edits the caller's messages.
func WithMessageEfforts(request Request, fit func(effort string) string) Request {
	if !setsMessageEffort(request) {
		return request
	}
	messages, changed := slices.Clone(request.Messages), false
	for index := range messages {
		if asked := messages[index].ReasoningEffort; asked != "" {
			messages[index].ReasoningEffort = fit(asked)
			changed = changed || messages[index].ReasoningEffort != asked
		}
	}
	if changed {
		request.Messages = messages
		request.Generation++
	}
	return request
}

// EffortInForce is the effort a request asks to be answered with: the last one
// its conversation sets, else its own.
func EffortInForce(request Request) string {
	for _, message := range slices.Backward(request.Messages) {
		if message.ReasoningEffort != "" {
			return message.ReasoningEffort
		}
	}
	return request.ReasoningEffort
}

func setsMessageEffort(request Request) bool {
	return slices.ContainsFunc(request.Messages, func(message Message) bool { return message.ReasoningEffort != "" })
}

// WithoutMessageEfforts takes the efforts out of a conversation. A message that
// held only an effort goes with it, since no API has empty messages. It builds a
// new slice, since a clone of a request may share the client's messages.
func WithoutMessageEfforts(messages []Message) []Message {
	if !setsMessageEffort(Request{Messages: messages}) {
		return messages
	}
	kept := make([]Message, 0, len(messages))
	for _, message := range messages {
		if message.ReasoningEffort != "" && len(message.Content) == 0 {
			continue
		}
		message.ReasoningEffort = ""
		kept = append(kept, message)
	}
	return kept
}
