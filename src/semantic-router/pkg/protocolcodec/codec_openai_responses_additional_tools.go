package protocolcodec

import (
	"bytes"
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// In its Responses lite mode, which its catalog turns on for the gpt-6 and
// gpt-5.6 models, Codex declares its tools in an additional_tools input item
// instead of the request's tools: {"type": "additional_tools", "id": "at_…",
// "role": "developer", "tools": [...]}, the first item of the input, its
// function tools grouped in a "functions" namespace. This was checked with
// Codex CLI 0.179.0.
const responsesAdditionalToolsItem = "additional_tools"

type responsesAdditionalToolsWire struct {
	Type  string            `json:"type"`
	ID    string            `json:"id,omitempty"`
	Role  string            `json:"role"`
	Tools []json.RawMessage `json:"tools"`
}

func isResponsesAdditionalToolsItem(body json.RawMessage) bool {
	return responsesItemType(body) == responsesAdditionalToolsItem
}

func responsesItemType(body json.RawMessage) string {
	var discriminator struct {
		Type string `json:"type"`
	}
	_ = json.Unmarshal(body, &discriminator)
	return discriminator.Type
}

// decodeResponsesAdditionalToolsItem keeps an additional_tools item as sent and
// where it stood. Its tools join the request's once the top-level tools are
// decoded (decodeResponsesInputItemTools).
func decodeResponsesAdditionalToolsItem(body json.RawMessage, request *llmprotocol.Request, policy llmprotocol.Policy) error {
	var wire responsesAdditionalToolsWire
	if err := decodeWireValue(body, &wire, policy); err != nil {
		return err
	}
	if role, err := canonicalRole(wire.Role); err != nil || (role != llmprotocol.RoleDeveloper && role != llmprotocol.RoleSystem) {
		return responsesItemDecodeError(false, "additional_tools item must have the developer or system role", err)
	}
	if wire.Tools == nil {
		return responsesItemDecodeError(false, "additional_tools item is missing required field: tools", nil)
	}
	request.InputToolItems = append(request.InputToolItems, llmprotocol.InputToolItem{
		Raw:          append(json.RawMessage(nil), bytes.TrimSpace(body)...),
		Instructions: len(request.Instructions),
		Messages:     len(request.Messages),
	})
	// Only a backend that keeps namespaces receives the item; every other one
	// receives its tools among the top-level tools, so the source bytes no
	// longer stand for the request.
	request.Generation++
	return nil
}

// decodeResponsesInputItemTools adds the tools of each additional_tools item to
// the request's, after the top-level ones. A later definition of a name takes
// the place of an earlier one, so no name is declared twice.
func decodeResponsesInputItemTools(request *llmprotocol.Request, policy llmprotocol.Policy, diagnostics *llmprotocol.Diagnostics) error {
	if len(request.InputToolItems) == 0 {
		return nil
	}
	for index := range request.InputToolItems {
		item := &request.InputToolItems[index]
		var wire responsesAdditionalToolsWire
		if err := json.Unmarshal(item.Raw, &wire); err != nil {
			return responsesItemDecodeError(false, "additional_tools item is invalid", err)
		}
		var declared llmprotocol.Request
		for _, body := range wire.Tools {
			if err := decodeResponsesTool(body, &declared, policy, diagnostics); err != nil {
				return err
			}
		}
		if declared.ImageGeneration != nil {
			return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_tool", "an additional_tools item cannot declare image generation", nil)
		}
		for _, tool := range declared.Tools {
			tool.InputItem = index + 1
			item.Names = append(item.Names, tool.Name)
			mergeInputItemTool(request, tool)
		}
	}
	return claimResponsesToolNames(request)
}

func mergeInputItemTool(request *llmprotocol.Request, tool llmprotocol.Tool) {
	for index := range request.Tools {
		if request.Tools[index].Name != tool.Name {
			continue
		}
		tool.Replaced = request.Tools[index].Replaced
		if request.Tools[index].InputItem == 0 {
			replaced := request.Tools[index]
			tool.Replaced = &replaced
		}
		request.Tools[index] = tool
		return
	}
	request.Tools = append(request.Tools, tool)
}

// keepsInputToolItems reports whether a request's additional_tools items reach
// a Responses backend in place: one that keeps namespaces, as an OpenAI-hosted
// backend reads them, while every tool the items declare is still among the
// request's tools. A backend that doesn't, or a request a tool filter changed,
// gets the items' tools among the top-level tools instead.
func keepsInputToolItems(request llmprotocol.Request) bool {
	if !request.KeepToolNamespaces || len(request.InputToolItems) == 0 {
		return false
	}
	present := make(map[string]bool, len(request.Tools))
	for _, tool := range request.Tools {
		present[tool.Name] = true
	}
	for _, item := range request.InputToolItems {
		for _, name := range item.Names {
			if !present[name] {
				return false
			}
		}
	}
	return true
}

// inputToolItemPlacer appends each additional_tools item where it stood, as the
// instruction blocks and messages before it are encoded.
type inputToolItemPlacer struct {
	items  []llmprotocol.InputToolItem
	placed []bool
}

func newInputToolItemPlacer(request llmprotocol.Request) inputToolItemPlacer {
	if !keepsInputToolItems(request) {
		return inputToolItemPlacer{}
	}
	return inputToolItemPlacer{items: request.InputToolItems, placed: make([]bool, len(request.InputToolItems))}
}

// afterInstructions appends the items that stood after n instruction blocks,
// before any message.
func (placer inputToolItemPlacer) afterInstructions(items []responsesItemWire, n int) []responsesItemWire {
	return placer.append(items, func(item llmprotocol.InputToolItem) bool { return item.Messages == 0 && item.Instructions <= n })
}

// afterMessages appends the items that stood after n messages; 0 places every
// item that stood before the first message.
func (placer inputToolItemPlacer) afterMessages(items []responsesItemWire, n int) []responsesItemWire {
	return placer.append(items, func(item llmprotocol.InputToolItem) bool { return item.Messages <= n })
}

// rest appends the items not placed yet, whose place the Router's own changes
// to the input took away.
func (placer inputToolItemPlacer) rest(items []responsesItemWire) []responsesItemWire {
	return placer.append(items, func(llmprotocol.InputToolItem) bool { return true })
}

func (placer inputToolItemPlacer) append(items []responsesItemWire, due func(llmprotocol.InputToolItem) bool) []responsesItemWire {
	for index, item := range placer.items {
		if !placer.placed[index] && due(item) {
			items = append(items, responsesItemWire{Type: responsesAdditionalToolsItem, raw: item.Raw})
			placer.placed[index] = true
		}
	}
	return items
}

// joiningTools are the names of the tools that join a request's conversation
// where a message names them (llmprotocol.Message.JoiningTools), instead of
// standing in its own list.
func joiningTools(request llmprotocol.Request) map[string]bool {
	joining := map[string]bool{}
	for _, message := range request.Messages {
		for _, name := range message.JoiningTools {
			joining[name] = true
		}
	}
	return joining
}

// appendJoiningTools has the tools that join behind a message do so, in an
// additional_tools item.
func appendJoiningTools(items []responsesItemWire, request llmprotocol.Request, message llmprotocol.Message) []responsesItemWire {
	var tools []json.RawMessage
	for _, name := range message.JoiningTools {
		for _, tool := range request.Tools {
			if tool.Name == name {
				definition, _ := json.Marshal(encodeResponsesTool(tool))
				tools = append(tools, definition)
			}
		}
	}
	if len(tools) == 0 {
		return items
	}
	item, _ := json.Marshal(responsesAdditionalToolsWire{Type: responsesAdditionalToolsItem, Role: string(llmprotocol.RoleDeveloper), Tools: tools})
	return append(items, responsesItemWire{Type: responsesAdditionalToolsItem, raw: item})
}
