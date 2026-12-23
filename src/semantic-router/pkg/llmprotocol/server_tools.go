package llmprotocol

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// UsesServerTools reports whether a request declares a tool its provider
// defines, or holds a block such a tool left in an earlier turn.
func UsesServerTools(request Request) bool {
	return RequiredCapabilities(request).Supports(CapabilityServerTools)
}

// ServerToolFormat is the wire format a server tool's definition is written in.
func (tool Tool) ServerToolFormat() WireFormat {
	if tool.RawFormat == "" {
		return AnthropicMessagesV1
	}
	return tool.RawFormat
}

// ServerToolFormat is the wire format a server tool block, or the citations
// on text, is written in.
func (content Content) ServerToolFormat() WireFormat {
	if content.RawFormat == "" {
		return AnthropicMessagesV1
	}
	return content.RawFormat
}

// IsServerToolContent reports whether a block is a server tool's call or
// result, or text carrying the citations a server tool attached to it.
func IsServerToolContent(content Content) bool {
	return serverToolContentCapability(content) != 0
}

func validateServerTool(tool Tool, limits Limits) error {
	if strings.TrimSpace(tool.Name) == "" || len(tool.InputSchema) != 0 || tool.Strict != nil ||
		tool.CustomFormat != nil || tool.Description != "" {
		return NewError(ErrorInvalidRequest, "invalid_tool", "a server tool needs a name and keeps the rest of its definition as sent", nil)
	}
	if exceeds(tool.Name, limits.ToolNameBytes) {
		return NewError(ErrorInvalidRequest, "tool_text_limit", "tool name exceeds the configured limit", nil)
	}
	if ValidateJSONObject(tool.Raw, limits.JSONDepth) != nil {
		return NewError(ErrorInvalidRequest, "invalid_tool", "a server tool definition must be a JSON object", nil)
	}
	return validateCacheDirective(tool.Cache)
}

// validateRawContent keeps Raw to the two kinds that carry it: a server tool
// block, which holds nothing else, and text, whose citations it is.
func validateRawContent(content Content, limits Limits) error {
	switch {
	case content.Kind == ContentServerTool:
		if content.Text != "" || len(content.Citations) != 0 || content.Cache != nil || hasNonTextFields(content) ||
			content.Signature != "" || ValidateJSONObject(content.Raw, limits.JSONDepth) != nil {
			return NewError(ErrorInvalidRequest, "invalid_content", "a server tool block holds only its provider block", nil)
		}
	case len(content.Raw) == 0:
	case content.Kind != ContentText || !isJSONArray(content.Raw):
		return NewError(ErrorInvalidRequest, "invalid_content", "only text may carry server tool citations, as a JSON array", nil)
	}
	return nil
}

func isJSONArray(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && trimmed[0] == '[' && json.Valid(trimmed)
}

// ProjectServerToolHistory sends a backend the conversation without the server
// tool blocks it cannot read, which readable names (nil reads none): each such
// call and result is dropped and cited text keeps its text without the
// citations. Another provider's model could not read the results, which the
// provider that ran the search keeps or encrypts, and the answer that used
// them stays in the history.
func ProjectServerToolHistory(request Request, target WireFormat, readable func(Content) bool) (Request, Diagnostics) {
	dropped := false
	messages := make([]Message, 0, len(request.Messages))
	for _, message := range request.Messages {
		contents := make([]Content, 0, len(message.Content))
		for _, content := range message.Content {
			switch {
			case !IsServerToolContent(content), readable != nil && readable(content):
			case content.Kind == ContentText:
				content.Raw, dropped = nil, true
			default:
				dropped = true
				continue
			}
			contents = append(contents, content)
		}
		if len(contents) == 0 && message.ReasoningEffort == "" {
			continue
		}
		message.Content = contents
		messages = append(messages, message)
	}
	if !dropped {
		return request, nil
	}
	projected := request
	projected.Messages = messages
	projected.Generation++ // The source envelope still carries the blocks.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: "content.server_tool", Action: DiagnosticDropped,
		Reason: "server tool calls, results and citations left out for a backend that cannot read them",
	}}
}

// ProjectServerToolsForFormat sends target the server tools and blocks its
// wire format can carry, as ProjectServerTools does for a backend that runs
// the server tools of its own format:
//   - A hosted web search tool written for the Responses API reaches a
//     Responses backend as written, and a Messages one as Anthropic's web
//     search. A Chat target leaves it out when the operator accepts
//     LossyFieldWebSearchTool, and refuses the request otherwise.
//   - Anthropic's web search reaches a Responses backend as OpenAI's, and
//     its other server tools reach no Responses backend.
//   - The blocks either vendor's tools left in an earlier turn go only to a
//     backend of their own format.
//
// Whether a Responses backend runs hosted tools is the Router's to decide; a
// format alone cannot say.
func ProjectServerToolsForFormat(request Request, target WireFormat, policy Policy) (Request, Diagnostics, error) {
	if !UsesServerTools(request) {
		return request, nil, nil
	}
	runs := func(format WireFormat) bool { return format == target }
	projected, diagnostics, err := ProjectServerTools(request, target, policy.AllowedLossyFields, runs, func(tool Tool) error {
		switch {
		case tool.ServerToolFormat() == OpenAIResponsesV1:
			return HostedToolRefusal(tool, target, ServerToolPurpose(request))
		case target == OpenAIResponsesV1:
			return NewError(ErrorUnsupportedFeature, "unsupported_server_tool", fmt.Sprintf(
				"Anthropic tool %q (%s) runs only on an Anthropic backend, and this request goes to the %s API",
				tool.Name, serverToolType(tool.Raw), target.APIName()), nil)
		}
		// A Chat target refuses an Anthropic tool for the capability it lacks.
		return nil
	})
	if err != nil {
		return request, nil, err
	}
	// Anthropic blocks stay for every format but Responses, so a Chat target
	// still refuses them for the capability it lacks.
	projected, history := ProjectServerToolHistory(projected, target, func(content Content) bool {
		format := content.ServerToolFormat()
		return format == target || format == AnthropicMessagesV1 && target != OpenAIResponsesV1
	})
	return projected, append(diagnostics, history...), nil
}

// HostedToolRefusal refuses a hosted tool written for the Responses API on a
// backend that does not run it, naming the setting that accepts the loss, or
// saying that it never drops the tool a request is made for.
func HostedToolRefusal(tool Tool, target WireFormat, purpose bool) error {
	return NewError(ErrorUnsupportedFeature, "unsupported_tool", fmt.Sprintf(
		"Responses tool type %q runs only on a Responses backend that runs hosted tools, or as Anthropic's web search, and this request's backend does not (the %s API)%s",
		serverToolType(tool.Raw), target.APIName(), WebSearchHint(purpose)), nil)
}

// ServerToolType is the type a server tool's definition names, such as
// web_search_20250305.
func ServerToolType(tool Tool) string {
	return serverToolType(tool.Raw)
}

func serverToolType(raw json.RawMessage) string {
	var definition struct {
		Type string `json:"type"`
	}
	_ = json.Unmarshal(raw, &definition)
	return definition.Type
}

// AppendCitations adds the citations a streamed text delta carries to those
// its block already has. Both are JSON arrays.
func AppendCitations(current, next json.RawMessage) json.RawMessage {
	if len(next) == 0 {
		return current
	}
	var left, right []json.RawMessage
	_ = json.Unmarshal(current, &left)
	if json.Unmarshal(next, &right) != nil {
		return current
	}
	joined, _ := json.Marshal(append(left, right...))
	return joined
}
