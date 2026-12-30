package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// anthropicToolChangeWire is a tool_addition or tool_removal block. An addition
// defines its tool or names one of the request's; a removal names one:
// https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#mid-conversation-tool-changes
type anthropicToolChangeWire struct {
	Type string `json:"type"`
	Tool struct {
		Type       string          `json:"type"`
		Name       string          `json:"name,omitempty"`
		Definition json.RawMessage `json:"definition,omitempty"`
	} `json:"tool"`
	CacheControl *anthropicCacheControlWire `json:"cache_control,omitempty"`
}

// anthropicToolChange is such a block as sent, and what it does to the tools.
type anthropicToolChange struct {
	raw     json.RawMessage
	defines *llmprotocol.Tool
	name    string
	removes bool
}

// takeAnthropicToolChanges takes the blocks that change the tools out of a
// system message: the message without them, nil when nothing else is left, and
// the changes in their order.
func takeAnthropicToolChanges(
	wire anthropicMessageWire,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) (*anthropicMessageWire, []anthropicToolChange, error) {
	var blocks []json.RawMessage
	if wire.Role != "system" || json.Unmarshal(wire.Content, &blocks) != nil {
		return &wire, nil, nil
	}
	var changes []anthropicToolChange
	rest := make([]json.RawMessage, 0, len(blocks))
	for _, block := range blocks {
		typeName, _ := anthropicContentDiscriminator(block)
		if typeName != "tool_addition" && typeName != "tool_removal" {
			rest = append(rest, block)
			continue
		}
		change, err := decodeAnthropicToolChange(block, policy, diagnostics)
		if err != nil {
			return nil, nil, err
		}
		changes = append(changes, change)
	}
	if len(changes) == 0 {
		return &wire, nil, nil
	}
	if len(rest) == 0 && wire.OutputConfig == nil {
		return nil, changes, nil
	}
	content, err := json.Marshal(rest)
	if err != nil {
		return nil, nil, err
	}
	wire.Content = content
	return &wire, changes, nil
}

func decodeAnthropicToolChange(block json.RawMessage, policy llmprotocol.Policy, diagnostics *llmprotocol.Diagnostics) (anthropicToolChange, error) {
	var wire anthropicToolChangeWire
	if err := decodeWireValue(block, &wire, policy); err != nil {
		return anthropicToolChange{}, err
	}
	change := anthropicToolChange{raw: bytes.Clone(bytes.TrimSpace(block)), name: wire.Tool.Name, removes: wire.Type == "tool_removal"}
	switch {
	case wire.Tool.Type == "tool_reference" && wire.Tool.Name != "" && len(wire.Tool.Definition) == 0:
		return change, nil
	case wire.Tool.Type == "tool_definition" && !change.removes && wire.Tool.Name == "":
		tool, err := decodeAnthropicTool(wire.Tool.Definition, policy, diagnostics)
		if err != nil {
			return anthropicToolChange{}, err
		}
		if tool.Cache == nil {
			tool.Cache = decodeAnthropicCacheControl(wire.CacheControl)
		}
		change.defines, change.name = &tool, tool.Name
		return change, nil
	case change.removes:
		return anthropicToolChange{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_tool_removal", "Anthropic tool_removal must name a tool with a tool_reference", nil)
	default:
		return anthropicToolChange{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_tool_addition", "Anthropic tool_addition must carry a tool_definition or name a tool with a tool_reference", nil)
	}
}

// keepAnthropicToolChanges keeps the blocks where they stood: in message, the
// neutral form of what else their system message holds, or behind the message
// before it. It reports false when there is none to keep them at.
func keepAnthropicToolChanges(earlier, message []llmprotocol.Message, changes []anthropicToolChange) bool {
	holder := message
	if len(holder) == 0 {
		holder = earlier
	}
	if len(holder) == 0 {
		return len(changes) == 0
	}
	last := &holder[len(holder)-1]
	for _, change := range changes {
		last.ToolChanges = append(last.ToolChanges, llmprotocol.ToolChange{Raw: change.raw, Name: change.name, Removes: change.removes})
	}
	return true
}

// applyAnthropicToolChanges makes the request's tools what the model can call
// after the changes. A later definition of a name takes the place of an earlier
// one. inPlace says that every block was kept where it stood.
func applyAnthropicToolChanges(request *llmprotocol.Request, changes []anthropicToolChange, inPlace bool) error {
	if len(changes) == 0 {
		return nil
	}
	declared := request.Tools
	known := map[string]llmprotocol.Tool{}
	for _, tool := range declared {
		known[tool.Name] = tool
	}
	summary := &llmprotocol.ToolChanges{Declared: declared, Blocks: len(changes)}
	tools := slices.Clone(declared)
	for _, change := range changes {
		at := slices.IndexFunc(tools, func(tool llmprotocol.Tool) bool { return tool.Name == change.name })
		if change.defines != nil {
			known[change.name] = *change.defines
		}
		tool, found := known[change.name]
		switch {
		case !found:
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "tool_reference_unresolved",
				fmt.Sprintf("a tool change in a system message names the tool %q, which the request does not declare", change.name), nil)
		case change.removes && at >= 0:
			tools = slices.Delete(tools, at, at+1)
		case change.removes:
		case at >= 0:
			tools[at] = tool
		default:
			tools = append(tools, tool)
		}
		if !change.removes && !slices.Contains(summary.Offered, change.name) {
			summary.Offered = append(summary.Offered, change.name)
		}
	}
	request.Tools = tools
	if !inPlace {
		for index := range request.Messages {
			request.Messages[index].ToolChanges = nil
		}
		return nil
	}
	for _, tool := range tools {
		summary.Names = append(summary.Names, tool.Name)
	}
	request.ToolChanges = summary
	return nil
}

// decodeAnthropicDeferLoading reads whether a tool waits to be named.
func decodeAnthropicDeferLoading(raw json.RawMessage) (bool, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return false, nil
	}
	var deferred bool
	if json.Unmarshal(trimmed, &deferred) != nil {
		return false, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool", "Anthropic tool defer_loading must be true or false", nil)
	}
	return deferred, nil
}

// decodeAnthropicClearAt reads when a system message stops being read.
func decodeAnthropicClearAt(wire anthropicMessageWire) error {
	switch {
	case wire.ClearAt == "":
		return nil
	case wire.Role != "system":
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_clear_at", "clear_at is only permitted on system messages", nil)
	case wire.ClearAt != "next_user_message" && wire.ClearAt != "never":
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_clear_at", "clear_at must be next_user_message or never", nil)
	}
	return nil
}

type anthropicToolReferenceWire struct {
	Type         string                     `json:"type"`
	ToolName     string                     `json:"tool_name"`
	CacheControl *anthropicCacheControlWire `json:"cache_control,omitempty"`
}

// decodeAnthropicToolReference reads a tool search result that names a deferred
// tool (llmprotocol.ProjectConversationChanges).
func decodeAnthropicToolReference(body json.RawMessage, policy llmprotocol.Policy) (llmprotocol.Content, bool, error) {
	var reference anthropicToolReferenceWire
	if typeName, _ := anthropicContentDiscriminator(body); typeName != "tool_reference" {
		return llmprotocol.Content{}, false, nil
	}
	if err := decodeWireValue(body, &reference, policy); err != nil {
		return llmprotocol.Content{}, true, err
	}
	if reference.ToolName == "" {
		return llmprotocol.Content{}, true, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_content_variant", "Anthropic tool_reference requires tool_name", nil)
	}
	return llmprotocol.Content{
		Kind: llmprotocol.ContentText, Text: reference.ToolName, ToolReference: reference.ToolName, Cache: decodeAnthropicCacheControl(reference.CacheControl),
	}, true, nil
}

func encodeAnthropicToolReference(content llmprotocol.Content) (anthropicContentWire, error) {
	raw, err := json.Marshal(anthropicToolReferenceWire{Type: "tool_reference", ToolName: content.ToolReference, CacheControl: encodeAnthropicCacheControl(content.Cache)})
	return anthropicContentWire{raw: raw}, err
}

// projectConversationChanges fits the changes of a conversation to a format. A
// backend projection has said by then which of them the backend takes as sent
// (KeepConversationForms). Nobody else knows, so it gets them translated.
func projectConversationChanges(request llmprotocol.Request, format llmprotocol.WireFormat, policy llmprotocol.Policy) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	return llmprotocol.ProjectConversationChanges(request, format, request.KeepConversationForms, policy.AllowedLossyFields)
}

// anthropicRequestTools are the tools a Messages backend gets in the request's
// own list. With the changes in place those are the client's, with the cache
// boundaries the Router has set since.
func anthropicRequestTools(request llmprotocol.Request) []llmprotocol.Tool {
	if request.ToolChanges == nil {
		return request.Tools
	}
	tools := slices.Clone(request.ToolChanges.Declared)
	for index := range tools {
		at := slices.IndexFunc(request.Tools, func(tool llmprotocol.Tool) bool { return tool.Name == tools[index].Name })
		if at >= 0 && request.Tools[at].Cache != nil {
			tools[index].Cache = request.Tools[at].Cache
		}
	}
	return tools
}

// appendAnthropicToolChanges writes a message's tool changes: into its own
// content if it is a system message, else as a system message behind it.
func appendAnthropicToolChanges(messages []anthropicMessageWire, changes []llmprotocol.ToolChange) ([]anthropicMessageWire, error) {
	if len(changes) == 0 {
		return messages, nil
	}
	if len(messages) == 0 || messages[len(messages)-1].Role != "system" {
		messages = append(messages, anthropicMessageWire{Role: "system", Content: json.RawMessage("[]")})
	}
	system := &messages[len(messages)-1]
	var blocks []json.RawMessage
	if err := json.Unmarshal(system.Content, &blocks); err != nil {
		return nil, err
	}
	for _, change := range changes {
		blocks = append(blocks, change.Raw)
	}
	content, err := json.Marshal(blocks)
	system.Content = content
	return messages, err
}
