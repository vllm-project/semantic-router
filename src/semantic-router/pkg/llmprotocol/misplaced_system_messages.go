package llmprotocol

import (
	"fmt"
	"slices"
	"strings"
)

// projectMisplacedSystemMessages sends a Messages backend the system and
// developer messages inside the conversation where Anthropic takes them. It
// takes one with content only right after a user message, or after an
// assistant message that ends in a server tool's result, and only right
// before an assistant message or at the end; one with no content, which only
// sets effort, goes anywhere. Codex sends its developer items after an
// assistant turn, and between two user turns after it compacts, and a Chat
// client may too, so the backend would refuse the request.
//
// Instructions in a row are placed together. Where Anthropic takes them, they
// become one system message in place, which also carries the effort the last
// of them sets. Anywhere else their text becomes user text in the same place:
// it opens the next user message, after the results that message carries, or
// becomes a user message of its own before an assistant turn or at the end,
// and each effort keeps an empty system turn in its place. Nothing moves into
// the top-level system and earlier turns are rewritten the same way on every
// turn, so the conversation's cached prefix holds.
func projectMisplacedSystemMessages(request Request) (Request, Diagnostics) {
	if !slices.ContainsFunc(request.Messages, isInstructionMessage) {
		return request, nil
	}
	request, _ = omitEmptyInstructionMessages(request)
	projected, diagnostics := ProjectInstructionsAfterToolResults(request, AnthropicMessagesV1)
	messages, placement := placeSystemMessagesForMessages(projected.Messages)
	if !placement.changed {
		return projected, diagnostics
	}
	projected.Messages = messages
	projected.Generation++ // The source envelope still carries the messages as the client sent them.
	var reasons []string
	if placement.afterAssistant > 0 {
		reasons = append(reasons, fmt.Sprintf("%d system messages after an assistant turn sent as user text in place", placement.afterAssistant))
	}
	if placement.beforeUser > 0 {
		reasons = append(reasons, fmt.Sprintf("%d system messages before a user turn sent as user text in place", placement.beforeUser))
	}
	if placement.joined > 0 {
		reasons = append(reasons, fmt.Sprintf("%d joined to the system message before them", placement.joined))
	}
	if len(reasons) == 0 {
		return projected, diagnostics
	}
	return projected, append(diagnostics, Diagnostic{
		Source: request.Trusted.SourceFormat, Target: AnthropicMessagesV1, Field: LossyFieldSystemMessageRole,
		Action: DiagnosticApproximated, Reason: strings.Join(reasons, ", "),
	})
}

// systemMessagePlacement is what placeSystemMessagesForMessages changed: how
// many instructions it sent as user text because they came after an assistant
// turn, or before a user turn, how many it joined to the instruction before
// them, and whether it changed anything at all, an effort that only moved
// onto the instruction next to it included.
type systemMessagePlacement struct {
	afterAssistant, beforeUser, joined int
	changed                            bool
}

// placeSystemMessagesForMessages returns messages with each run of
// instructions where a Messages backend takes it.
func placeSystemMessagesForMessages(messages []Message) ([]Message, systemMessagePlacement) {
	placed := make([]Message, 0, len(messages)+1)
	var placement systemMessagePlacement
	var pending []Content
	for start := 0; start < len(messages); {
		if message := messages[start]; !isInstructionMessage(message) {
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
			start++
			continue
		}
		end := start + 1
		for end < len(messages) && isInstructionMessage(messages[end]) {
			end++
		}
		run := messages[start:end]
		after := takesSystemMessageAfter(placed)
		switch {
		case !slices.ContainsFunc(run, func(message Message) bool { return !emptyText(message.Content) }):
			placed = append(placed, run...)
		case after && (end == len(messages) || messages[end].Role == RoleAssistant):
			// What a message changes about the conversation is its own, so it
			// isn't joined to another. Anthropic takes them in a row.
			if slices.ContainsFunc(run, func(message Message) bool { return len(message.ToolChanges) > 0 || message.ClearAt != "" }) {
				placed = append(placed, run...)
				break
			}
			joined, count := oneSystemMessage(run)
			placed = append(placed, joined)
			placement.joined += count
			placement.changed = placement.changed || len(run) > 1
		default:
			for _, message := range run {
				if emptyText(message.Content) {
					placed = append(placed, message)
					continue
				}
				pending = appendInstructionContent(pending, message.Content)
				if after {
					placement.beforeUser++
				} else {
					placement.afterAssistant++
				}
				if message.ReasoningEffort != "" {
					placed = append(placed, Message{ID: message.ID, Role: RoleSystem, ReasoningEffort: message.ReasoningEffort})
				}
			}
			placement.changed = true
		}
		start = end
	}
	if len(pending) > 0 {
		placed = append(placed, Message{Role: RoleUser, Content: pending})
	}
	return placed, placement
}

// oneSystemMessage joins a run of instructions into one: the first with text,
// the text of the others after its own, and the effort the last of them sets.
// It returns how many instructions with text it joined to the first.
func oneSystemMessage(run []Message) (Message, int) {
	var joined Message
	count, effort := -1, ""
	for _, message := range run {
		if message.ReasoningEffort != "" {
			effort = message.ReasoningEffort
		}
		if emptyText(message.Content) {
			continue
		}
		if count++; count == 0 {
			joined = message
			joined.Content = slices.Clone(message.Content)
		} else {
			joined.Content = appendInstructionContent(joined.Content, message.Content)
		}
	}
	joined.ReasoningEffort = effort
	return joined, count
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
