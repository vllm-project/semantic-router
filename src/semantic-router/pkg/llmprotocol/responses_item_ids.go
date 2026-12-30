package llmprotocol

import "slices"

// WithoutItemIDs leaves out the ids of the model's items that drop says, by the
// message they are in, and returns those ids. A Responses backend that gets the
// whole conversation needs none of them: it reads an item, and encrypted reasoning
// as well, by what the item holds. A hosted tool's item and a generated image keep
// theirs, which the API requires.
func WithoutItemIDs(request Request, drop func(message int, id string) bool) (Request, []string) {
	messages := slices.Clone(request.Messages)
	var left []string
	for index := range messages {
		message := &messages[index]
		if message.Role != RoleAssistant || holdsHostedItem(message.Content) {
			continue
		}
		drops := func(id string) bool {
			if id == "" || !drop(index, id) {
				return false
			}
			if len(left) == 0 || left[len(left)-1] != id { // A reasoning item has it twice.
				left = append(left, id)
			}
			return true
		}
		if drops(message.ID) {
			message.ID = ""
		}
		for at, content := range message.Content {
			if detail := content.ReasoningDetail; IsResponsesReasoning(detail) && drops(detail.ID.Value) {
				unnamed := *detail
				unnamed.ID = OptionalString{}
				message.Content = slices.Clone(message.Content)
				message.Content[at].ReasoningDetail = &unnamed
			}
		}
	}
	if left == nil {
		return request, nil
	}
	request.Messages = messages
	request.Generation++
	return request, left
}

func holdsHostedItem(contents []Content) bool {
	return slices.ContainsFunc(contents, func(content Content) bool {
		return content.Kind == ContentGeneratedImage || content.Kind == ContentServerTool
	})
}
