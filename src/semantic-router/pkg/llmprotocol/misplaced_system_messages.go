package llmprotocol

import (
	"fmt"
	"slices"
	"strings"
)

// projectMisplacedSystemMessages sends a Messages backend the system and
// developer messages inside the conversation where Anthropic takes them. It
// takes one only right after a user message, or after an assistant message
// that ends in a server tool's result; one with no content, which only sets
// effort, goes anywhere. Codex sends its developer items after an assistant
// turn, and a Chat client may too, so the backend would refuse the request.
//
// An instruction anywhere else becomes user text in the same place: it opens
// the next user message, after the results that message carries, or becomes
// a user message of its own before an assistant turn or at the end. One right
// after a system message in place joins it. Nothing moves into the top-level
// system and earlier turns are rewritten the same way on every turn, so the
// conversation's cached prefix holds. A message that also sets effort keeps
// an empty system turn in its place for that control.
func projectMisplacedSystemMessages(request Request) (Request, Diagnostics) {
	if !slices.ContainsFunc(request.Messages, isInstructionMessage) {
		return request, nil
	}
	request, _ = omitEmptyInstructionMessages(request)
	projected, diagnostics := ProjectInstructionsAfterToolResults(request, AnthropicMessagesV1)
	messages, asUserText, joined := placeSystemMessagesForMessages(projected.Messages)
	if asUserText == 0 && joined == 0 {
		return projected, diagnostics
	}
	projected.Messages = messages
	projected.Generation++ // The source envelope still carries the messages as the client sent them.
	var reasons []string
	if asUserText > 0 {
		reasons = append(reasons, fmt.Sprintf("%d system messages after an assistant turn sent as user text in place", asUserText))
	}
	if joined > 0 {
		reasons = append(reasons, fmt.Sprintf("%d joined to the system message before them", joined))
	}
	return projected, append(diagnostics, Diagnostic{
		Source: request.Trusted.SourceFormat, Target: AnthropicMessagesV1, Field: LossyFieldSystemMessageRole,
		Action: DiagnosticApproximated, Reason: strings.Join(reasons, ", "),
	})
}

// placeSystemMessagesForMessages returns messages with each instruction where
// a Messages backend takes it, and how many it sent as user text and how many
// it joined to the system message before them.
func placeSystemMessagesForMessages(messages []Message) ([]Message, int, int) {
	placed := make([]Message, 0, len(messages)+1)
	var pending []Content
	asUserText, joined := 0, 0
	for _, message := range messages {
		if isInstructionMessage(message) {
			if emptyText(message.Content) {
				placed = append(placed, message)
				continue
			}
			switch last := len(placed) - 1; {
			case len(pending) == 0 && takesSystemMessageAfter(placed):
				placed = append(placed, message)
				continue
			case len(pending) == 0 && last >= 0 && isInstructionMessage(placed[last]) && takesSystemMessageAfter(placed[:last]):
				placed[last].Content = appendInstructionContent(slices.Clone(placed[last].Content), message.Content)
				joined++
			default:
				pending = appendInstructionContent(pending, message.Content)
				asUserText++
			}
			if message.ReasoningEffort != "" {
				placed = append(placed, Message{ID: message.ID, Role: RoleSystem, ReasoningEffort: message.ReasoningEffort})
			}
			continue
		}
		if len(pending) > 0 {
			switch {
			case message.Role == RoleUser && !carriesToolResults(message):
				message.Content = append(pending, message.Content...)
			case message.Role == RoleUser || message.Role == RoleTool:
				message.Content = append(slices.Clone(message.Content), pending...)
			default:
				placed = append(placed, Message{Role: RoleUser, Content: pending})
			}
			pending = nil
		}
		placed = append(placed, message)
	}
	if len(pending) > 0 {
		placed = append(placed, Message{Role: RoleUser, Content: pending})
	}
	return placed, asUserText, joined
}

// takesSystemMessageAfter reports whether a Messages backend takes a system
// message with content right after messages: after a user message, tool
// results included, or an assistant message that ends in a server tool's
// result.
func takesSystemMessageAfter(messages []Message) bool {
	if len(messages) == 0 {
		return false
	}
	last := messages[len(messages)-1]
	switch last.Role {
	case RoleUser, RoleTool:
		return true
	case RoleAssistant:
		if len(last.Content) == 0 {
			return false
		}
		final := last.Content[len(last.Content)-1]
		return final.Kind == ContentServerTool && final.ServerToolFormat() == AnthropicMessagesV1 &&
			strings.HasSuffix(serverToolType(final.Raw), "_tool_result")
	}
	return false
}

func carriesToolResults(message Message) bool {
	return message.WithToolResults || slices.ContainsFunc(message.Content, isToolResult)
}
