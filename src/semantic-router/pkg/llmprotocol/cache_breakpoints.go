package llmprotocol

import (
	"slices"
	"strings"
)

// PlaceCacheBreakpoints marks a request that carries no cache directive with
// prompt-cache breakpoints where Claude Code puts its own: the end of the
// tools and system prefix, and the end of the conversation, the last block of
// the newest message that can carry one. Past the first turn it also marks
// the end of the previous user turn, where the request before this one ended,
// so that request's cache is read however many blocks the newest turn added.
// That is three breakpoints at most, within the four Anthropic Messages takes.
// It returns the marked request, whose changed slices are copies, and how
// many breakpoints it placed. A request that carries a directive anywhere is
// returned as it is, with none placed.
func PlaceCacheBreakpoints(request Request, directive CacheDirective) (Request, int) {
	if RequiredCapabilities(request).Supports(CapabilityCacheDirectives) {
		return request, 0
	}
	placed := 0
	if markPrefixBreakpoint(&request, directive) {
		placed++
	}
	end, ok := lastCacheableBlock(request.Messages, len(request.Messages))
	if !ok {
		return request, placed
	}
	marks := []blockPosition{end}
	if previous, ok := previousTurnEnd(request.Messages, end); ok {
		marks = append(marks, previous)
	}
	request.Messages = slices.Clone(request.Messages)
	for _, at := range marks {
		message := &request.Messages[at.message]
		message.Content = slices.Clone(message.Content)
		message.Content[at.content].Cache = &CacheDirective{Type: directive.Type, TTL: directive.TTL}
		placed++
	}
	return request, placed
}

// markPrefixBreakpoint marks the last text of the system instructions, which
// Messages sends after the tools, so the breakpoint covers both; without
// instruction text it marks the last tool that can carry one.
func markPrefixBreakpoint(request *Request, directive CacheDirective) bool {
	for index := len(request.Instructions) - 1; index >= 0; index-- {
		contents := request.Instructions[index].Content
		for position := len(contents) - 1; position >= 0; position-- {
			if contents[position].Kind != ContentText || strings.TrimSpace(contents[position].Text) == "" {
				continue
			}
			request.Instructions = slices.Clone(request.Instructions)
			request.Instructions[index].Content = slices.Clone(contents)
			request.Instructions[index].Content[position].Cache = &CacheDirective{Type: directive.Type, TTL: directive.TTL}
			return true
		}
	}
	return MarkLastCacheableTool(request, directive)
}

// MarkLastCacheableTool puts a breakpoint on the last tool that has none and can
// carry one, and reports whether there is such a tool. Messages refuses one on a
// tool that waits to be named, and a tool that a message defines
// (Request.ToolChanges) stands behind the prefix the tools begin:
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool#prompt-caching
func MarkLastCacheableTool(request *Request, directive CacheDirective) bool {
	for index := len(request.Tools) - 1; index >= 0; index-- {
		if tool := request.Tools[index]; tool.Cache != nil || tool.DeferLoading || request.ToolChanges.defines(tool.Name) {
			continue
		}
		request.Tools = slices.Clone(request.Tools)
		request.Tools[index].Cache = &CacheDirective{Type: directive.Type, TTL: directive.TTL}
		return true
	}
	return false
}

// blockPosition is a block of a message: its message and its place there.
type blockPosition struct{ message, content int }

// lastCacheableBlock is the last block that can carry a breakpoint in a user,
// assistant or tool message before the message at index before. System and
// developer messages inside the conversation are passed over, since a backend
// may be sent them as something else.
func lastCacheableBlock(messages []Message, before int) (blockPosition, bool) {
	for index := before - 1; index >= 0; index-- {
		if !conversationRole(messages[index].Role) {
			continue
		}
		for position := len(messages[index].Content) - 1; position >= 0; position-- {
			if cacheableBlock(messages[index].Content[position]) {
				return blockPosition{message: index, content: position}, true
			}
		}
	}
	return blockPosition{}, false
}

// previousTurnEnd is where the request before this one ended, when the
// conversation has an assistant turn at or before end: the last block that
// can carry a breakpoint before that turn, whose replies and tool calls came
// after that request.
func previousTurnEnd(messages []Message, end blockPosition) (blockPosition, bool) {
	turn := end.message
	for turn >= 0 && messages[turn].Role != RoleAssistant {
		turn--
	}
	if turn < 0 {
		return blockPosition{}, false
	}
	for turn > 0 && (messages[turn-1].Role == RoleAssistant || !conversationRole(messages[turn-1].Role)) {
		turn--
	}
	return lastCacheableBlock(messages, turn)
}

func conversationRole(role Role) bool {
	return role == RoleUser || role == RoleAssistant || role == RoleTool
}

// cacheableBlock reports a block Anthropic Messages lets a breakpoint mark:
// text with more than whitespace, an image, a document, a tool call or a
// tool result. Thinking and refusals take none, and a server tool's block
// goes to the provider as it was written.
func cacheableBlock(content Content) bool {
	switch content.Kind {
	case ContentText:
		return strings.TrimSpace(content.Text) != ""
	case ContentImage, ContentFile:
		return true
	case ContentToolCall:
		return content.ToolCall != nil
	case ContentToolResult:
		return content.ToolResult != nil
	default:
		return false
	}
}
