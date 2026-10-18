package protocolcodec

import (
	"encoding/json"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/wirejson"
)

func (OpenAIChatCodec) EncodeRequest(request llmprotocol.Request, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	request, projectionDiagnostics := llmprotocol.ProjectResponsesReasoning(request, llmprotocol.OpenAIChatV1, false)
	request, placementDiagnostics := llmprotocol.ProjectInstructionsAfterToolResults(request, llmprotocol.OpenAIChatV1)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, placementDiagnostics, policy.Limits.Diagnostics)
	for _, message := range request.Messages {
		if err := requireReasoningRepresentation(llmprotocol.OpenAIChatV1, message.Content); err != nil {
			return nil, projectionDiagnostics, err
		}
	}
	if envelope.CanReplay(llmprotocol.OpenAIChatV1, request.Generation, policy, false) {
		return append([]byte(nil), envelope.Request...), projectionDiagnostics, nil
	}
	if request.ReasoningDisplay != "" {
		return nil, projectionDiagnostics, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_reasoning_display",
			"Chat Completions cannot represent reasoning display controls",
			nil,
		)
	}
	if request.Sampling.MaxOutputTokens != nil && *request.Sampling.MaxOutputTokens < 0 {
		return nil, projectionDiagnostics, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_chat_max_output_tokens",
			"Chat Completions cannot represent a negative output token limit",
			nil,
		)
	}
	if len(request.Sampling.Stop) > 4 {
		return nil, projectionDiagnostics, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_chat_stop_sequence_limit",
			"Chat Completions cannot represent more than four stop sequences",
			nil,
		)
	}
	diagnostics, validationErr := chatRequestDiagnostics(request, policy)
	diagnostics = appendDiagnostics(projectionDiagnostics, diagnostics, policy.Limits.Diagnostics)
	if validationErr != nil {
		return nil, diagnostics, validationErr
	}
	wire := encodeChatBaseRequest(request)
	if encodeErr := appendChatMessages(&wire, request); encodeErr != nil {
		return nil, diagnostics, encodeErr
	}
	if len(wire.Messages) == 0 {
		return nil, diagnostics, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"chat_messages_required",
			"Chat Completions requires at least one conversation message",
			nil,
		)
	}
	appendChatTools(&wire, request.Tools)
	if encodeErr := encodeChatRequestOptions(&wire, request); encodeErr != nil {
		return nil, diagnostics, encodeErr
	}
	body, encodeErr := marshalWire(wire)
	if encodeErr != nil {
		return nil, diagnostics, encodeErr
	}
	if len(envelope.RequestPassthrough) > 0 {
		body, encodeErr = mergeChatPassthrough(body, envelope.RequestPassthrough)
	}
	return body, diagnostics, encodeErr
}

// mergeChatPassthrough restores top-level fields the neutral contract does not
// model. Fields the encoder produced win, so model selection and every other
// semantic mutation are never overwritten by the original request.
func mergeChatPassthrough(body []byte, passthrough map[string]json.RawMessage) ([]byte, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(body, &fields); err != nil {
		return nil, err
	}
	for name, raw := range passthrough {
		if current, exists := fields[name]; exists {
			if name == "stream_options" {
				var options map[string]json.RawMessage
				if err := json.Unmarshal(raw, &options); err != nil {
					return nil, err
				}
				if err := json.Unmarshal(current, &options); err != nil {
					return nil, err
				}
				merged, err := json.Marshal(options)
				if err != nil {
					return nil, err
				}
				fields[name] = merged
			}
			continue
		}
		fields[name] = raw
	}
	return json.Marshal(fields)
}

func chatRequestDiagnostics(request llmprotocol.Request, policy llmprotocol.Policy) (llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	if err := appendToolResultErrorLoss(&diagnostics, request, policy, llmprotocol.OpenAIChatV1); err != nil {
		return diagnostics, err
	}
	appendToolResultImagesMoved(&diagnostics, request, policy)
	for _, message := range request.Messages {
		if message.ReasoningEffort != "" {
			appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat,
				"messages[].output_config.effort", "Chat Completions cannot apply Anthropic per-message effort")
		}
	}
	if request.ReasoningContext != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "reasoning.context", "Chat Completions cannot choose which turns' reasoning a model reads")
	}
	if request.ReasoningPrefixMismatch != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "thinking.block_binding", "only Anthropic binds thinking to its conversation")
	}
	if len(request.Safeguards) > 0 {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "safeguards", "only Anthropic reviews auto mode's classifier context")
	}
	if len(request.ContextManagement) > 0 {
		if err := appendLossy(&diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.OpenAIChatV1,
			"context_management", "Chat Completions cannot apply Anthropic context edits"); err != nil {
			return diagnostics, err
		}
	}
	if request.PreviousResponseID == "" && request.ConversationID == "" && request.Truncation != llmprotocol.TruncationAuto {
		return diagnostics, nil
	}
	err := appendLossy(
		&diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.OpenAIChatV1,
		"conversation_state", "Chat Completions has no stateful response reference",
	)
	return diagnostics, err
}

// appendToolResultImagesMoved reports that the images of tool results reach
// the model in a user message after the tool messages, once per request.
func appendToolResultImagesMoved(diagnostics *llmprotocol.Diagnostics, request llmprotocol.Request, policy llmprotocol.Policy) {
	for _, message := range request.Messages {
		for _, content := range message.Content {
			if content.Kind != llmprotocol.ContentToolResult || content.ToolResult == nil {
				continue
			}
			for _, part := range content.ToolResult.Content {
				if part.Kind != llmprotocol.ContentImage {
					continue
				}
				if len(*diagnostics) < policy.Limits.Diagnostics {
					*diagnostics = append(*diagnostics, llmprotocol.Diagnostic{
						Source: request.Trusted.SourceFormat, Target: llmprotocol.OpenAIChatV1,
						Field: "messages[].content.tool_result.image", Action: llmprotocol.DiagnosticApproximated,
						Reason: "Chat Completions tool messages carry text only; the tool results' images were sent in a user message after them",
					})
				}
				return
			}
		}
	}
}

func encodeChatBaseRequest(request llmprotocol.Request) chatRequestWire {
	wire := chatRequestWire{
		Model: request.Model, Stream: request.Stream, Metadata: request.Metadata,
		Store: request.Store, User: request.EndUserID,
		ParallelToolCalls: request.ParallelToolCalls, CandidateCount: request.CandidateCount,
		Temperature: request.Sampling.Temperature, TopP: request.Sampling.TopP,
		MaxCompletionTokens: request.Sampling.MaxOutputTokens, Seed: request.Sampling.Seed,
		FrequencyPenalty: request.Sampling.FrequencyPenalty, PresencePenalty: request.Sampling.PresencePenalty,
		ReasoningEffort: request.ReasoningEffort, ReasoningBudget: request.ReasoningBudgetTokens,
		ChatTemplateKwargs: request.ChatTemplateKwargs, CacheSalt: request.CacheSalt,
		TopK: request.Sampling.TopK, MinP: request.Sampling.MinP, LogitBias: request.Sampling.LogitBias,
		RepetitionPenalty: request.Sampling.RepetitionPenalty, PromptCacheKey: request.PromptCacheKey,
		PromptCacheRetention: encodePromptCacheRetention(request.PromptCacheRetention),
	}
	if request.TextVerbosity != "" {
		wire.Verbosity, _ = json.Marshal(request.TextVerbosity)
	}
	if request.Stream && (request.StreamOptions.IncludeUsage != nil || request.StreamOptions.IncludeObfuscation != nil) {
		wire.StreamOptions = &chatStreamOptionsWire{
			IncludeUsage:       request.StreamOptions.IncludeUsage,
			IncludeObfuscation: request.StreamOptions.IncludeObfuscation,
		}
	}
	return wire
}

// chatToolResultImagesNote opens the user message that carries the images of
// the tool results before it.
const chatToolResultImagesNote = "The tool results above returned these images."

// chatToolResultImagesFollow is the text of a tool message whose result holds
// only images.
const chatToolResultImagesFollow = "The tool returned images, which follow in the next message."

// blankChatReasoning stands for the reasoning of a reply that has none. DeepSeek
// V4 Pro and Reflection's Beam refuse an empty string as they do a missing
// field, and take a space:
// https://github.com/NousResearch/hermes-agent/pull/17341
// https://github.com/cline/cline/pull/15530
const blankChatReasoning = " "

func appendChatMessages(wire *chatRequestWire, request llmprotocol.Request) error {
	for _, instruction := range request.Instructions {
		encoded, err := encodeChatMessage(llmprotocol.Message{
			Role: instruction.Role, Content: instruction.Content,
			Name: instruction.Name, Unknown: instruction.Unknown,
		})
		if err != nil {
			return err
		}
		wire.Messages = append(wire.Messages, encoded)
	}
	// A Chat tool message carries text only, and the tool messages answering
	// one assistant turn must follow it unbroken, so the images of a run of
	// tool results go in one user message right after the run.
	var toolImages []chatContentWire
	flushToolImages := func() {
		if len(toolImages) == 0 {
			return
		}
		content, _ := wirejson.Marshal(append([]chatContentWire{{Type: "text", Text: chatToolResultImagesNote}}, toolImages...))
		wire.Messages = append(wire.Messages, chatMessageWire{Role: string(llmprotocol.RoleUser), Content: content})
		toolImages = nil
	}
	for _, message := range responsesAssistantTurns(request) {
		if len(message.Content) == 0 && message.ReasoningEffort != "" {
			continue
		}
		if message.Role != llmprotocol.RoleTool {
			flushToolImages()
		}
		encoded, images, err := encodeChatMessageWithToolImages(message)
		if err != nil {
			return err
		}
		if request.BlankReasoning && message.Role == llmprotocol.RoleAssistant && (encoded.Reasoning == nil || *encoded.Reasoning == "") {
			blank := blankChatReasoning
			encoded.Reasoning = &blank
		}
		wire.Messages = append(wire.Messages, encoded)
		toolImages = append(toolImages, images...)
	}
	flushToolImages()
	return nil
}

func appendChatTools(wire *chatRequestWire, tools []llmprotocol.Tool) {
	for _, tool := range tools {
		if tool.Kind == llmprotocol.ToolKindCustom {
			wire.Tools = append(wire.Tools, encodeChatCustomTool(tool))
			continue
		}
		wire.Tools = append(wire.Tools, chatToolWire{Type: "function", Function: chatFunctionDefinitionWire{
			Name: tool.Name, Description: tool.Description, Parameters: tool.InputSchema, Strict: tool.Strict,
		}, CacheControl: encodeAnthropicCacheControl(tool.Cache)})
	}
}

func encodeChatRequestOptions(wire *chatRequestWire, request llmprotocol.Request) error {
	wire.ToolChoice = encodeChatToolChoice(request.ToolChoice)
	if len(request.Sampling.Stop) == 1 {
		wire.Stop, _ = json.Marshal(request.Sampling.Stop[0])
	} else if len(request.Sampling.Stop) > 1 {
		wire.Stop, _ = json.Marshal(request.Sampling.Stop)
	}
	output, err := encodeChatOutputFormat(request.OutputFormat)
	if err != nil {
		return err
	}
	wire.ResponseFormat = output
	return nil
}

func encodeChatMessage(message llmprotocol.Message) (chatMessageWire, error) {
	wire, images, err := encodeChatMessageWithToolImages(message)
	if err == nil && len(images) > 0 {
		return chatMessageWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "tool_result_media", "chat tool results support text only", nil)
	}
	return wire, err
}

// encodeChatMessageWithToolImages encodes one message and returns, apart, the
// images its tool result holds, which a Chat tool message cannot carry.
func encodeChatMessageWithToolImages(message llmprotocol.Message) (chatMessageWire, []chatContentWire, error) {
	role, err := wireRole(message.Role)
	if err != nil {
		return chatMessageWire{}, nil, err
	}
	wire := chatMessageWire{ID: message.ID, Role: role, Unknown: message.Unknown}
	if message.Name != "" {
		wire.Name, _ = wirejson.Marshal(message.Name)
	}
	state := chatMessageEncodingState{wire: &wire, parts: make([]chatContentWire, 0, len(message.Content))}
	for _, content := range message.Content {
		if err := state.appendContent(content); err != nil {
			return chatMessageWire{}, nil, err
		}
	}
	if state.citationTextBlocks > 1 {
		return chatMessageWire{}, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "citation_text_ambiguous", "Chat Completions citations require one text block", nil)
	}
	if len(state.parts) == 1 && state.parts[0].Type == "text" && state.parts[0].CacheControl == nil {
		wire.Content, _ = wirejson.Marshal(state.parts[0].Text)
	} else if len(state.parts) > 0 {
		wire.Content, _ = wirejson.Marshal(state.parts)
	} else if message.Role == llmprotocol.RoleTool {
		// Chat tool messages require content even when the result has no parts.
		wire.Content = json.RawMessage(`""`)
	}
	return wire, state.toolImages, nil
}

type chatMessageEncodingState struct {
	wire               *chatMessageWire
	parts              []chatContentWire
	toolImages         []chatContentWire
	citationTextBlocks int
}

func (state *chatMessageEncodingState) appendContent(content llmprotocol.Content) error {
	switch content.Kind {
	case llmprotocol.ContentText:
		state.appendText(content)
	case llmprotocol.ContentRefusal:
		return appendChatTextField(&state.wire.Refusal, content)
	case llmprotocol.ContentReasoning:
		if content.ReasoningDetail != nil {
			state.wire.ReasoningDetails = append(state.wire.ReasoningDetails, encodeChatReasoningDetail(*content.ReasoningDetail))
			return nil
		}
		return appendChatTextField(&state.wire.Reasoning, content)
	case llmprotocol.ContentImage:
		return state.appendImage(content)
	case llmprotocol.ContentAudio:
		return state.appendAudio(content)
	case llmprotocol.ContentFile:
		return state.appendFile(content)
	case llmprotocol.ContentToolCall:
		return state.appendCachelessToolCall(content)
	case llmprotocol.ContentToolResult:
		return state.appendToolResultContent(content)
	default:
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "content cannot be encoded as chat", nil)
	}
	return nil
}

func appendChatTextField(target **string, content llmprotocol.Content) error {
	if content.Cache != nil {
		return unsupportedChatCacheDirective(string(content.Kind))
	}
	if *target == nil {
		*target = new(string)
	}
	**target += content.Text
	return nil
}

func (state *chatMessageEncodingState) appendCachelessToolCall(content llmprotocol.Content) error {
	if content.Cache != nil {
		return unsupportedChatCacheDirective(string(content.Kind))
	}
	return state.appendToolCall(content.ToolCall)
}

func (state *chatMessageEncodingState) appendToolResultContent(content llmprotocol.Content) error {
	return state.appendToolResult(content.ToolResult, content.Cache)
}

func (state *chatMessageEncodingState) appendText(content llmprotocol.Content) {
	state.parts = append(state.parts, chatContentWire{Type: "text", Text: content.Text, CacheControl: encodeAnthropicCacheControl(content.Cache)})
	if len(content.Citations) > 0 {
		state.citationTextBlocks++
		state.wire.Annotations = append(state.wire.Annotations, encodeChatAnnotations(content.Citations)...)
	}
}

func (state *chatMessageEncodingState) appendImage(content llmprotocol.Content) error {
	part, err := chatImagePart(content)
	if err != nil {
		return err
	}
	state.parts = append(state.parts, part)
	return nil
}

func chatImagePart(content llmprotocol.Content) (chatContentWire, error) {
	if content.FileID != "" {
		return chatContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "image_file_id", "Chat Completions cannot encode image file IDs", nil)
	}
	imageURL := content.URL
	if content.Data != "" {
		if !strings.HasPrefix(content.MediaType, "image/") {
			return chatContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "image_media_type", "inline Chat images require an image media type", nil)
		}
		imageURL = "data:" + content.MediaType + ";base64," + content.Data
	}
	if imageURL == "" {
		return chatContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "image_source", "Chat images require a URL or inline data", nil)
	}
	return chatContentWire{Type: "image_url", ImageURL: &chatImageURLWire{URL: imageURL, Detail: content.Detail}, CacheControl: encodeAnthropicCacheControl(content.Cache)}, nil
}

func (state *chatMessageEncodingState) appendFile(content llmprotocol.Content) error {
	if content.Detail != "" {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "file_detail", "Chat Completions cannot encode file detail", nil)
	}
	if content.URL != "" {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "file_url", "Chat Completions cannot encode file URLs", nil)
	}
	file := &chatFileWire{Filename: content.Filename, FileID: content.FileID}
	if content.Data != "" {
		if content.MediaType == "" {
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "file_media_type", "inline Chat files require a media type", nil)
		}
		file.FileData = "data:" + content.MediaType + ";base64," + content.Data
	}
	state.parts = append(state.parts, chatContentWire{Type: "file", File: file, CacheControl: encodeAnthropicCacheControl(content.Cache)})
	return nil
}

func (state *chatMessageEncodingState) appendToolCall(call *llmprotocol.ToolCall) error {
	if call == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_call", "tool call content is invalid", nil)
	}
	state.wire.ToolCalls = append(state.wire.ToolCalls, encodeChatToolCall(*call))
	return nil
}

func (state *chatMessageEncodingState) appendToolResult(result *llmprotocol.ToolResult, outerCache *llmprotocol.CacheDirective) error {
	if result == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_result", "tool result content is invalid", nil)
	}
	state.wire.ToolCallID = result.CallID
	firstPart := len(state.parts)
	images := len(state.toolImages)
	for _, resultContent := range result.Content {
		switch resultContent.Kind {
		case llmprotocol.ContentText:
			state.parts = append(state.parts, chatContentWire{
				Type: "text", Text: resultContent.Text,
				CacheControl: encodeAnthropicCacheControl(resultContent.Cache),
			})
		case llmprotocol.ContentImage:
			part, err := chatImagePart(resultContent)
			if err != nil {
				return err
			}
			state.toolImages = append(state.toolImages, part)
		default:
			return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "tool_result_media", "chat tool results support text and images only", nil)
		}
	}
	if len(state.parts) == firstPart && len(state.toolImages) > images {
		// The tool message names what follows, and holds the outer cache
		// boundary the result's images cannot.
		state.parts = append(state.parts, chatContentWire{Type: "text", Text: chatToolResultImagesFollow})
	}
	if outerCache != nil {
		if len(state.parts) == firstPart {
			return unsupportedChatCacheDirective(string(llmprotocol.ContentToolResult))
		}
		lastPart := &state.parts[len(state.parts)-1]
		if lastPart.CacheControl != nil && (lastPart.CacheControl.Type != outerCache.Type || lastPart.CacheControl.TTL != outerCache.TTL) {
			return unsupportedChatCacheDirective(string(llmprotocol.ContentToolResult))
		}
		// Anthropic's outer tool_result boundary is after the entire result.
		// Chat's last result text part marks the same prompt prefix boundary.
		lastPart.CacheControl = encodeAnthropicCacheControl(outerCache)
	}
	return nil
}

func encodeChatToolChoice(choice llmprotocol.ToolChoice) json.RawMessage {
	switch choice.Mode {
	case llmprotocol.ToolChoiceAuto, llmprotocol.ToolChoiceNone, llmprotocol.ToolChoiceRequired:
		body, _ := json.Marshal(choice.Mode)
		return body
	case llmprotocol.ToolChoiceNamed:
		kind, key := "function", "function"
		if choice.Kind == llmprotocol.ToolKindCustom {
			kind, key = "custom", "custom"
		}
		body, _ := json.Marshal(map[string]any{"type": kind, key: map[string]string{"name": choice.Name}})
		return body
	default:
		return nil
	}
}

func encodeChatOutputFormat(format llmprotocol.OutputFormat) (*chatOutputWire, error) {
	switch format.Kind {
	case "", llmprotocol.OutputText:
		return nil, nil
	case llmprotocol.OutputJSONObject:
		return &chatOutputWire{Type: "json_object"}, nil
	case llmprotocol.OutputJSONSchema:
		schema := map[string]any{"name": format.Name, "schema": format.Schema}
		if format.Description != "" {
			schema["description"] = format.Description
		}
		if format.Strict != nil {
			schema["strict"] = format.Strict
		}
		body, err := json.Marshal(schema)
		return &chatOutputWire{Type: "json_schema", JSONObject: body}, err
	default:
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_output_format", "output format cannot be encoded as chat", nil)
	}
}
