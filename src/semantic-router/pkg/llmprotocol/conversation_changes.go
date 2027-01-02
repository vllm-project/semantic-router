package llmprotocol

import (
	"encoding/json"
	"slices"
	"strconv"
	"strings"
)

// An Anthropic client changes its request in the middle of a conversation
// without touching its start, since the prompt cache and the model's earlier
// thinking hold only as long as everything before them does:
//
//   - It declares a tool that the model doesn't see yet (Tool.DeferLoading) and
//     names it later, in the result of a tool search (Content.ToolReference) or
//     in a system message.
//   - It defines a tool in a system message, or takes one back
//     (Message.ToolChanges).
//   - It sends a system message that ends with the user's next message
//     (Message.ClearAt).
//
// https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
//
// Request.Tools always holds what the model can call now, for routing and for
// every backend without these forms.

// ToolChange is one block that changes the tools.
type ToolChange struct {
	Raw     json.RawMessage // as sent
	Name    string
	Removes bool
}

// ToolChanges is how a request's tools became what they are.
type ToolChanges struct {
	// Declared are the tools in the client's own list, before the changes.
	Declared []Tool
	// Offered are the tools that a block offers, which wait no longer.
	Offered []string `json:",omitempty"`
	// Names are those of Request.Tools after the changes, and Blocks how many
	// blocks made them. A request in which a filter or a projection changed
	// either no longer goes out in the client's form.
	Names  []string
	Blocks int
}

// defines reports whether a message defines the tool, which the client's own
// list then doesn't have.
func (changes *ToolChanges) defines(name string) bool {
	return changes != nil && !slices.ContainsFunc(changes.Declared, func(tool Tool) bool { return tool.Name == name })
}

// ConversationForms says which of these forms a backend takes as they are.
type ConversationForms struct {
	// DeferredTools are the tools that wait and their references. They need no
	// beta header.
	DeferredTools bool `json:",omitempty"`
	// Changes are ToolChanges and Message.ClearAt. Each has a beta header, which a
	// gateway in front of the provider may not pass on.
	Changes bool `json:",omitempty"`
	// AdditionalTools is OpenAI's form for a tool that joins later, an
	// additional_tools item in the input of a Responses request:
	// https://developers.openai.com/api/docs/guides/prompt-caching
	AdditionalTools bool `json:",omitempty"`
}

// on are the forms that the API of a target has at all.
func (forms ConversationForms) on(target WireFormat) ConversationForms {
	switch target {
	case AnthropicMessagesV1:
		return ConversationForms{DeferredTools: forms.DeferredTools, Changes: forms.Changes}
	case OpenAIResponsesV1:
		return ConversationForms{AdditionalTools: forms.AdditionalTools}
	default:
		return ConversationForms{}
	}
}

// ProjectConversationChanges sends a backend the changes of the conversation in
// the form it takes: as the client sent them where a Messages backend takes them
// so. Without Changes it gets the tools the model can call now, and a system
// message that stays. With AdditionalTools each tool that waited joins where the
// conversation first names it. Without either it gets each tool in full, and a
// referenced one as its name. That is what the client asked not to send, so the
// operator has to accept the loss (LossyFieldToolDeferLoading). The caller must
// report the returned diagnostics.
func ProjectConversationChanges(request Request, target WireFormat, takes ConversationForms, accepted []string) (Request, Diagnostics, error) {
	takes = takes.on(target)
	flagged, referenced := defersTools(request)
	clears := slices.ContainsFunc(request.Messages, func(message Message) bool { return message.ClearAt != "" })
	if !flagged && !referenced && !clears && request.ToolChanges == nil {
		return request, nil, nil
	}
	var diagnostics Diagnostics
	lost := func(field string, action DiagnosticAction, reason string) {
		diagnostics = append(diagnostics, Diagnostic{Source: request.Trusted.SourceFormat, Target: target, Field: field, Action: action, Reason: reason})
	}
	joins := takes.AdditionalTools && !searchedByAnthropic(request)
	inFull := !takes.DeferredTools && !joins && (flagged || referenced)
	if inFull {
		if !slices.Contains(accepted, LossyFieldToolDeferLoading) {
			return request, nil, refuseDeferredTools(referenced)
		}
		lost(LossyFieldToolDeferLoading, DiagnosticDropped,
			"tools are sent in full instead of loading on demand and tool references reach the backend as the tool name")
	}
	if clears && !takes.Changes {
		lost("messages[].clear_at", DiagnosticApproximated, "the backend can't end a system message, so it stays in force")
	}
	projected := request
	if joins {
		projected = joinTools(projected)
	}
	projected = WithoutBrokenToolChanges(projected)
	if !takes.Changes && (clears || projected.ToolChanges != nil) {
		projected = withoutToolChanges(projected)
		for index := range projected.Messages {
			projected.Messages[index].ClearAt = ""
		}
		projected.Generation++ // The source envelope still has the client's forms.
	}
	if inFull || joins {
		projected = withoutDeferredTools(projected)
	} else {
		projected = withoutLostTools(projected)
	}
	projected.KeepConversationForms = takes
	return projected, diagnostics, nil
}

// searchedByAnthropic reports whether the client leaves the search for tools to
// Anthropic, so that nothing would find them anywhere else.
func searchedByAnthropic(request Request) bool {
	return slices.ContainsFunc(request.Tools, func(tool Tool) bool {
		return tool.Kind == ToolKindServer && strings.HasPrefix(tool.Name, "tool_search_tool")
	})
}

// joinTools has each tool that waited, and each that a message defines, join
// right after the message that first names it. The results of one reply's calls
// stay together. A tool that nothing has named is left out: the model doesn't
// know it yet. One whose message is gone stands in the list. All of this follows
// from the conversation alone, so a tool joins at the same place in every later
// request.
func joinTools(request Request) Request {
	waiting := map[string]bool{}
	for _, tool := range request.Tools {
		waiting[tool.Name] = tool.DeferLoading && tool.Name != request.ToolChoice.Name || request.ToolChanges.defines(tool.Name)
	}
	request.Messages = slices.Clone(request.Messages)
	var joining []string
	for index := range request.Messages {
		message := &request.Messages[index]
		for _, name := range toolsNamedIn(*message) {
			if waiting[name] {
				waiting[name] = false
				joining = append(joining, name)
			}
		}
		message.ToolChanges = nil
		if index+1 == len(request.Messages) || message.Role != RoleTool || request.Messages[index+1].Role != RoleTool {
			message.JoiningTools, joining = joining, nil
		}
	}
	request.Tools = slices.DeleteFunc(slices.Clone(request.Tools), func(tool Tool) bool {
		return waiting[tool.Name] && (request.ToolChanges == nil || !slices.Contains(request.ToolChanges.Offered, tool.Name))
	})
	request.ToolChanges = nil // The tools are those of now, each where it joins.
	request.Generation++
	return request
}

// toolsNamedIn are the tools a message brings to the model.
func toolsNamedIn(message Message) []string {
	var names []string
	refersToTools(message.Content, func(name string) bool {
		names = append(names, name)
		return false
	})
	for _, change := range message.ToolChanges {
		if !change.Removes {
			names = append(names, change.Name)
		}
	}
	return names
}

func refuseDeferredTools(referenced bool) error {
	if referenced {
		return NewError(ErrorUnsupportedFeature, "unsupported_content", "Anthropic content type "+strconv.Quote("tool_reference")+" is unsupported", nil)
	}
	return NewError(ErrorUnsupportedFeature, "unsupported_tools_defer_loading",
		LossyFieldToolDeferLoading+" is not supported by the Router"+OptInHint(LossyFieldToolDeferLoading), nil)
}

// defersTools reports whether the client declared tools for later, and whether
// it named any since.
func defersTools(request Request) (flagged, referenced bool) {
	flagged = slices.ContainsFunc(request.Tools, func(tool Tool) bool { return tool.DeferLoading })
	if changes := request.ToolChanges; changes != nil {
		flagged = flagged || slices.ContainsFunc(changes.Declared, func(tool Tool) bool { return tool.DeferLoading })
	}
	return flagged, slices.ContainsFunc(request.Messages, func(message Message) bool { return refersToTools(message.Content, anyTool) })
}

func anyTool(string) bool { return true }

// refersToTools reports whether contents name one of these tools.
func refersToTools(contents []Content, these func(name string) bool) bool {
	return slices.ContainsFunc(contents, func(content Content) bool {
		return content.ToolReference != "" && these(content.ToolReference) || content.ToolResult != nil && refersToTools(content.ToolResult.Content, these)
	})
}

// withoutDeferredTools sends every tool in full and each reference as a name.
func withoutDeferredTools(request Request) Request {
	request.Tools = slices.Clone(request.Tools)
	for index := range request.Tools {
		request.Tools[index].DeferLoading = false
	}
	request.Generation++ // The source envelope still has the client's forms.
	return withoutToolReferences(request, anyTool)
}

// withoutLostTools mends what a tool filter of the Router's leaves behind, since
// Anthropic refuses both: a reference to a tool that is gone, and tools that all
// wait with nothing left to search for them.
func withoutLostTools(request Request) Request {
	tools := request.Tools
	if request.ToolChanges != nil {
		tools = request.ToolChanges.Declared
	} else if len(tools) > 0 && !slices.ContainsFunc(tools, func(tool Tool) bool { return !tool.DeferLoading }) {
		return withoutDeferredTools(request)
	}
	return withoutToolReferences(request, func(name string) bool {
		return !slices.ContainsFunc(tools, func(tool Tool) bool { return tool.Name == name })
	})
}

// withoutToolReferences turns the references to these tools into text, their
// names. It never edits the caller's messages.
func withoutToolReferences(request Request, these func(name string) bool) Request {
	if !slices.ContainsFunc(request.Messages, func(message Message) bool { return refersToTools(message.Content, these) }) {
		return request
	}
	request.Messages = slices.Clone(request.Messages)
	for index := range request.Messages {
		request.Messages[index].Content = asToolNames(request.Messages[index].Content, these)
	}
	request.Generation++ // The source envelope still has the references.
	return request
}

func asToolNames(contents []Content, these func(name string) bool) []Content {
	if !refersToTools(contents, these) {
		return contents
	}
	plain := slices.Clone(contents)
	for index := range plain {
		if these(plain[index].ToolReference) {
			plain[index].ToolReference = ""
		}
		if result := plain[index].ToolResult; result != nil {
			copied := *result
			copied.Content = asToolNames(result.Content, these)
			plain[index].ToolResult = &copied
		}
	}
	return plain
}

// WithoutBrokenToolChanges gives up the client's form of its tool changes once
// it no longer says what the model can call: a filter took a tool out, or a
// block went with a message that was left out. The tools then go out as they
// are now, and those a block offered by name no longer wait for one.
func WithoutBrokenToolChanges(request Request) Request {
	changes := request.ToolChanges
	if changes == nil {
		return request
	}
	blocks := 0
	for _, message := range request.Messages {
		blocks += len(message.ToolChanges)
	}
	if blocks == changes.Blocks && slices.EqualFunc(request.Tools, changes.Names, func(tool Tool, name string) bool { return tool.Name == name }) {
		return request
	}
	projected := withoutToolChanges(request)
	projected.Generation++ // The source envelope still has the blocks.
	return projected
}

// withoutToolChanges never edits the caller's tools or messages.
func withoutToolChanges(request Request) Request {
	request.Tools = slices.Clone(request.Tools)
	if request.ToolChanges != nil {
		for index := range request.Tools {
			request.Tools[index].DeferLoading = request.Tools[index].DeferLoading && !slices.Contains(request.ToolChanges.Offered, request.Tools[index].Name)
		}
	}
	request.ToolChanges = nil
	request.Messages = slices.Clone(request.Messages)
	for index := range request.Messages {
		request.Messages[index].ToolChanges = nil
	}
	return request
}
