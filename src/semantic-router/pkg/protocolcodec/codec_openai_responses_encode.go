package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/wirejson"
)

func (OpenAIResponsesCodec) EncodeRequest(request llmprotocol.Request, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	hasEncryptedReasoning := false
	for _, message := range request.Messages {
		for _, content := range message.Content {
			hasEncryptedReasoning = hasEncryptedReasoning || llmprotocol.IsResponsesReasoning(content.ReasoningDetail)
		}
		if err := requireReasoningRepresentation(llmprotocol.OpenAIResponsesV1, message.Content); err != nil {
			return nil, nil, err
		}
	}
	// Re-encode encrypted history to materialize content: [] even when the
	// original client item omitted it.
	if !hasEncryptedReasoning && envelope.CanReplay(llmprotocol.OpenAIResponsesV1, request.Generation, policy, false) {
		return append([]byte(nil), envelope.Request...), nil, nil
	}
	if llmprotocol.RequiredCapabilities(request).Supports(llmprotocol.CapabilityCacheDirectives) {
		return nil, nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_cache_directive",
			"Responses cannot encode per-block cache directives without an explicit projection",
			nil,
		)
	}
	if err := validateResponsesEncodableRequest(request); err != nil {
		return nil, nil, err
	}
	var diagnostics llmprotocol.Diagnostics
	if err := appendToolResultErrorLoss(&diagnostics, request, policy, llmprotocol.OpenAIResponsesV1); err != nil {
		return nil, diagnostics, err
	}
	for _, message := range request.Messages {
		if message.ReasoningEffort != "" && !request.KeepMessageEfforts {
			appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat,
				"messages[].output_config.effort", "the backend is not known to take a change of the effort in the conversation")
		}
	}
	if llmprotocol.HasParticipantNames(request) {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "messages[].name", "Responses has no participant names")
	}
	if request.ReasoningPrefixMismatch != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "thinking.block_binding", "only Anthropic binds thinking to its conversation")
	}
	if len(request.Safeguards) > 0 {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "safeguards", "only Anthropic reviews auto mode's classifier context")
	}
	if len(request.ContextManagement) > 0 {
		if err := appendLossy(&diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.OpenAIResponsesV1,
			"context_management", "Responses cannot apply Anthropic context edits"); err != nil {
			return nil, diagnostics, err
		}
	}
	wire, err := encodeResponsesRequestWire(request)
	if err != nil {
		return nil, diagnostics, err
	}
	body, err := marshalWire(wire)
	return body, diagnostics, err
}

func validateResponsesEncodableRequest(request llmprotocol.Request) error {
	if err := rejectChatOnlyControls(request); err != nil {
		return err
	}
	if request.ReasoningDisplay != "" {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_reasoning_display",
			"Responses cannot represent reasoning display controls",
			nil,
		)
	}
	if request.Sampling.MaxOutputTokens != nil && *request.Sampling.MaxOutputTokens < 16 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_responses_max_output_tokens",
			"Responses requires an output token limit of at least 16",
			nil,
		)
	}
	for _, tool := range request.Tools {
		if tool.Kind == llmprotocol.ToolKindServer && tool.ServerToolFormat() != llmprotocol.OpenAIResponsesV1 {
			return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool",
				"a server tool written for another API cannot reach a Responses backend", nil)
		}
	}
	return nil
}

func encodeResponsesRequestWire(request llmprotocol.Request) (responsesRequestWire, error) {
	wire := responsesRequestWire{
		Model: request.Model, Stream: request.Stream, Metadata: request.Metadata,
		Store: request.Store, AutoStore: request.AutoStore, PreviousResponseID: request.PreviousResponseID,
		Truncation: request.Truncation, User: request.EndUserID, PromptCacheKey: request.PromptCacheKey,
		PromptCacheRetention: encodePromptCacheRetention(request.PromptCacheRetention),
		ParallelToolCalls:    request.ParallelToolCalls, Temperature: request.Sampling.Temperature,
		TopP: request.Sampling.TopP, MaxOutputTokens: request.Sampling.MaxOutputTokens,
		Watermarking: request.Watermarking,
	}
	var include []string
	if request.IncludeEncryptedReasoning {
		include = append(include, responsesIncludeEncryptedReasoning)
	}
	if request.IncludeWebSearchSources {
		include = append(include, responsesIncludeSearchSources)
	}
	if len(include) > 0 {
		wire.Include, _ = json.Marshal(include)
	}
	if request.Stream && request.StreamOptions.IncludeObfuscation != nil {
		wire.StreamOptions = &responsesStreamOptionsWire{IncludeObfuscation: request.StreamOptions.IncludeObfuscation}
	}
	if request.ConversationID != "" {
		wire.Conversation, _ = json.Marshal(request.ConversationID)
	}
	if request.ReasoningEffort != "" || request.ReasoningSummary != "" || request.ReasoningContext != "" {
		wire.Reasoning = &responsesReasoningWire{Effort: request.ReasoningEffort}
		if request.ReasoningSummary != "" {
			wire.Reasoning.Summary, _ = json.Marshal(request.ReasoningSummary)
		}
		if request.ReasoningContext != "" {
			wire.Reasoning.Context, _ = json.Marshal(request.ReasoningContext)
		}
	}
	items, err := encodeResponsesRequestItems(request)
	if err != nil {
		return responsesRequestWire{}, err
	}
	restoreResponsesHistoryNamespaces(request, items)
	wire.Input, _ = wirejson.Marshal(items)
	wire.Tools = encodeResponsesTools(request)
	wire.ToolChoice = encodeResponsesToolChoice(request.ToolChoice)
	wire.Text = encodeResponsesOutputFormat(request.OutputFormat, request.TextVerbosity)
	return wire, nil
}

func encodeResponsesRequestItems(request llmprotocol.Request) ([]responsesItemWire, error) {
	items := make([]responsesItemWire, 0, len(request.Messages))
	callKinds := make(map[string]llmprotocol.ToolKind)
	placer := newInputToolItemPlacer(request)
	items = placer.afterInstructions(items, 0)
	for index, instruction := range request.Instructions {
		encoded, err := encodeResponsesMessage(llmprotocol.Message{Role: instruction.Role, Content: instruction.Content}, "input")
		if err != nil {
			return nil, err
		}
		items = placer.afterInstructions(append(items, encoded...), index+1)
	}
	items = placer.afterMessages(items, 0)
	for index, message := range request.Messages {
		var err error
		if items, err = appendResponsesRequestMessage(items, request, message, callKinds); err != nil {
			return nil, err
		}
		items = placer.afterMessages(appendJoiningTools(items, request, message), index+1)
	}
	return placer.rest(items), nil
}

func appendResponsesRequestMessage(
	items []responsesItemWire,
	request llmprotocol.Request,
	message llmprotocol.Message,
	callKinds map[string]llmprotocol.ToolKind,
) ([]responsesItemWire, error) {
	for _, content := range message.Content {
		if content.Kind == llmprotocol.ContentToolCall && content.ToolCall != nil {
			callKinds[content.ToolCall.ID] = content.ToolCall.Kind
		}
	}
	if message.ReasoningEffort != "" && request.KeepMessageEfforts {
		items = append(items, encodeResponsesConfigurationUpdate(message))
	}
	if len(message.Content) == 0 && message.ReasoningEffort != "" {
		return items, nil
	}
	// Chat tool messages do not carry a result kind. A preceding custom
	// call identifies the correct Responses output variant.
	message.Content = append([]llmprotocol.Content(nil), message.Content...)
	for index := range message.Content {
		content := &message.Content[index]
		if content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil && content.ToolResult.Kind == "" {
			if kind := callKinds[content.ToolResult.CallID]; kind == llmprotocol.ToolKindCustom {
				copy := *content.ToolResult
				copy.Kind = kind
				content.ToolResult = &copy
			}
		}
	}
	encoded, err := encodeResponsesMessage(message, "input")
	if err != nil {
		return nil, err
	}
	return append(items, encoded...), nil
}

func encodeResponsesTools(request llmprotocol.Request) json.RawMessage {
	imageGeneration := request.ImageGeneration
	if len(request.Tools) == 0 && imageGeneration == nil {
		return nil
	}
	tools := encodeResponsesToolList(request)
	if len(tools) == 0 && imageGeneration == nil {
		return nil
	}
	if imageGeneration != nil {
		tool := responsesToolWire{
			Type: "image_generation", Model: imageGeneration.Model,
			Quality: imageGeneration.Quality, Size: imageGeneration.Size,
			OutputFormat:      imageGeneration.OutputFormat,
			OutputCompression: imageGeneration.OutputCompression,
			Moderation:        imageGeneration.Moderation, Background: imageGeneration.Background,
			InputFidelity: imageGeneration.InputFidelity, PartialImages: imageGeneration.PartialImages,
			Action: imageGeneration.Action,
		}
		if imageGeneration.InputImageMask != nil {
			tool.InputImageMask = &responsesImageGenMaskWire{
				ImageURL: imageGeneration.InputImageMask.EncodedImage,
				FileID:   imageGeneration.InputImageMask.FileID,
			}
		}
		tools = append(tools, tool)
	}
	encoded, _ := wirejson.Marshal(tools)
	return encoded
}

func encodeResponsesTool(tool llmprotocol.Tool) responsesToolWire {
	if tool.Kind == llmprotocol.ToolKindCustom {
		encoded := responsesToolWire{Type: "custom", Name: tool.Name, Description: tool.Description}
		if tool.CustomFormat != nil {
			encoded.Format = &responsesCustomToolFormat{Type: "grammar", Syntax: tool.CustomFormat.Syntax, Definition: tool.CustomFormat.Definition}
		}
		return encoded
	}
	return responsesToolWire{Type: "function", Name: tool.Name, Description: tool.Description, Parameters: tool.InputSchema, Strict: tool.Strict}
}

func encodeResponsesOutputFormat(output llmprotocol.OutputFormat, verbosity string) *responsesTextWire {
	if (output.Kind == "" || output.Kind == llmprotocol.OutputText) && verbosity == "" {
		return nil
	}
	wire := &responsesTextWire{}
	if verbosity != "" {
		wire.Verbosity, _ = json.Marshal(verbosity)
	}
	if output.Kind != "" && output.Kind != llmprotocol.OutputText {
		wire.Format = &responsesFormatWire{
			Type: string(output.Kind), Name: output.Name,
			Description: output.Description, Strict: output.Strict, Schema: output.Schema,
		}
	}
	return wire
}

func encodeResponsesMessage(message llmprotocol.Message, textDirection string) ([]responsesItemWire, error) {
	role, err := wireRole(message.Role)
	if err != nil {
		return nil, err
	}
	contentDirection := textDirection
	if message.Role == llmprotocol.RoleAssistant && !hasResponsesInputMedia(message.Content) {
		contentDirection = "output"
	}
	state := responsesMessageEncodingState{messageID: message.ID, role: role, phase: message.Phase, textDirection: textDirection, contentDirection: contentDirection}
	for _, content := range message.Content {
		if err := state.appendContent(content); err != nil {
			return nil, err
		}
	}
	if err := state.flushOrdinary(); err != nil {
		return nil, err
	}
	if err := state.flushReasoning(); err != nil {
		return nil, err
	}
	return state.items, nil
}

func hasResponsesInputMedia(contents []llmprotocol.Content) bool {
	for _, content := range contents {
		if content.Kind == llmprotocol.ContentImage || content.Kind == llmprotocol.ContentFile {
			return true
		}
	}
	return false
}

type responsesMessageEncodingState struct {
	messageID        string
	role             string
	phase            llmprotocol.MessagePhase
	textDirection    string
	contentDirection string
	ordinary         []llmprotocol.Content
	reasoning        []llmprotocol.Content
	items            []responsesItemWire
}

func (state *responsesMessageEncodingState) appendContent(content llmprotocol.Content) error {
	switch content.Kind {
	case llmprotocol.ContentToolCall:
		if err := state.flushPending(); err != nil {
			return err
		}
		return state.appendToolCall(content.ToolCall)
	case llmprotocol.ContentToolResult:
		if err := state.flushPending(); err != nil {
			return err
		}
		return state.appendToolResult(content.ToolResult)
	case llmprotocol.ContentReasoning:
		if err := state.flushOrdinary(); err != nil {
			return err
		}
		if content.ReasoningDetail != nil && slices.ContainsFunc(state.reasoning, hasReasoningDetail) {
			if err := state.flushReasoning(); err != nil { // Each state has an item of its own.
				return err
			}
		}
		state.reasoning = append(state.reasoning, content)
	case llmprotocol.ContentGeneratedImage:
		if err := state.flushPending(); err != nil {
			return err
		}
		return state.appendGeneratedImage(content.GeneratedImage)
	case llmprotocol.ContentServerTool:
		if err := state.flushPending(); err != nil {
			return err
		}
		if content.ServerToolFormat() != llmprotocol.OpenAIResponsesV1 {
			return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool_content",
				"a server tool block written for another API cannot be sent as a Responses item", nil)
		}
		state.items = append(state.items, responsesItemWire{raw: content.Raw})
		return nil
	default:
		if err := state.flushReasoning(); err != nil {
			return err
		}
		state.ordinary = append(state.ordinary, content)
	}
	return nil
}

func (state *responsesMessageEncodingState) flushPending() error {
	if err := state.flushOrdinary(); err != nil {
		return err
	}
	return state.flushReasoning()
}

func (state *responsesMessageEncodingState) appendGeneratedImage(image *llmprotocol.GeneratedImage) error {
	if image == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_generated_image", "generated image is invalid", nil)
	}
	item := responsesItemWire{
		Type:   "image_generation_call",
		ID:     state.itemID("image_generation_call"),
		Status: string(image.Status),
	}
	if image.Result != nil {
		result := *image.Result
		item.Result = &result
	}
	state.items = append(state.items, item)
	return nil
}

func (state *responsesMessageEncodingState) flushOrdinary() error {
	if len(state.ordinary) == 0 {
		return nil
	}
	content, err := encodeResponsesContent(state.ordinary, state.contentDirection)
	if err != nil {
		return err
	}
	item := responsesItemWire{
		Type: "message", ID: state.itemID("message"),
		Role: state.role, Content: content,
		Phase: encodeResponsesPhase(state.phase),
	}
	if state.textDirection == "output" {
		item.Status = "completed"
	}
	state.items = append(state.items, item)
	state.ordinary = nil
	return nil
}

func (state *responsesMessageEncodingState) appendToolCall(call *llmprotocol.ToolCall) error {
	if call == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_call", "tool call is invalid", nil)
	}
	item := responsesItemWire{
		Type:   "function_call",
		CallID: call.ID, Name: call.Name, Namespace: call.Namespace, Arguments: call.Arguments,
	}
	if call.Kind == llmprotocol.ToolKindCustom {
		item.Type, item.Input = "custom_tool_call", call.Arguments
		item.Arguments = ""
	}
	item.ID = state.itemID(item.Type)
	state.items = append(state.items, item)
	return nil
}

func (state *responsesMessageEncodingState) appendToolResult(result *llmprotocol.ToolResult) error {
	if result == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_result", "tool result is invalid", nil)
	}
	output, err := encodeResponsesContent(result.Content, "input")
	if err != nil {
		return err
	}
	item := responsesItemWire{
		Type: "function_call_output", ID: state.itemID("function_call_output"),
		CallID: result.CallID, Output: output,
	}
	if result.Kind == llmprotocol.ToolKindCustom {
		item.Type = "custom_tool_call_output"
	}
	state.items = append(state.items, item)
	return nil
}

func hasReasoningDetail(content llmprotocol.Content) bool { return content.ReasoningDetail != nil }

func (state *responsesMessageEncodingState) flushReasoning() error {
	if len(state.reasoning) == 0 {
		return nil
	}
	item := responsesItemWire{
		Type: "reasoning", ID: state.itemID("reasoning"),
	}
	summaries := make([]map[string]string, 0, len(state.reasoning))
	texts := make([]map[string]string, 0, len(state.reasoning))
	for _, content := range state.reasoning {
		if detail := content.ReasoningDetail; detail != nil {
			if err := requireReasoningRepresentation(llmprotocol.OpenAIResponsesV1, []llmprotocol.Content{content}); err != nil {
				return err
			}
			item.EncryptedContent, _ = wirejson.Marshal(detail.Data.Value)
			if detail.ID.Set() {
				item.ID = detail.ID.Value
			}
			continue
		}
		if content.Reasoning == llmprotocol.ReasoningScopeSummary {
			summaries = append(summaries, map[string]string{"type": "summary_text", "text": content.Text})
		} else {
			texts = append(texts, map[string]string{"type": "reasoning_text", "text": content.Text})
		}
	}
	var err error
	item.Summary, err = wirejson.Marshal(summaries)
	if err != nil {
		return err
	}
	if len(texts) > 0 || len(item.EncryptedContent) > 0 {
		item.Content, err = wirejson.Marshal(texts)
		if err != nil {
			return err
		}
	}
	state.items = append(state.items, item)
	state.reasoning = nil
	return nil
}

// responsesItemID is the id of the wire item at index among those one neutral
// output item becomes, with the prefix the Responses API gives an item of
// kind. A client sends the item back with its id, and an OpenAI backend
// refuses an id whose prefix is not its type's, as one from a Chat backend's
// answer would be. The neutral item's own id names its first wire item only
// when it has that prefix, as an OpenAI backend's ids do.
func responsesItemID(messageID string, index int, kind string) string {
	prefix := responseapi.OutputItemIDPrefix(kind)
	if index == 0 && strings.HasPrefix(messageID, prefix) {
		return messageID
	}
	derived := llmprotocol.StableID("responses-item", messageID, fmt.Sprint(index), kind)
	return prefix + strings.TrimPrefix(derived, responseapi.ItemIDPrefix)
}

func (state *responsesMessageEncodingState) itemID(kind string) string {
	if state.textDirection == "input" {
		if len(state.items) == 0 {
			return responsesInputItemID(state.messageID, kind)
		}
		return ""
	}
	return responsesItemID(state.messageID, len(state.items), kind)
}

// responsesInputItemID is the id an input item of kind goes out with: its own,
// as a client sent it or an OpenAI backend made it. An OpenAI backend refuses
// one that doesn't begin as ids of its type do, and needs none, so the id of
// a stored item that the Router named, or of another provider's answer, is
// left out.
func responsesInputItemID(id, kind string) string {
	prefix := responseapi.OutputItemIDPrefix(kind)
	if known := prefix != responseapi.ItemIDPrefix; known != strings.HasPrefix(id, prefix) {
		return ""
	}
	return id
}

func decodeResponsesReasoning(
	raw json.RawMessage,
	policy llmprotocol.Policy,
	providerOutput bool,
) ([]llmprotocol.Content, error) {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, nil
	}
	var summaries []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	var err error
	if providerOutput {
		err = decodeProviderValue(raw, &summaries, policy)
	} else {
		err = decodeWireValue(raw, &summaries, policy)
	}
	if err != nil {
		return nil, err
	}
	contents := make([]llmprotocol.Content, 0, len(summaries))
	for _, summary := range summaries {
		if summary.Type != "summary_text" {
			return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_reasoning_summary", "Responses reasoning summary is unsupported", nil)
		}
		contents = append(contents, llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Text: summary.Text, Reasoning: llmprotocol.ReasoningScopeSummary,
		})
	}
	return contents, nil
}

func encodeResponsesContent(contents []llmprotocol.Content, direction string) (json.RawMessage, error) {
	parts := make([]responsesContentWire, 0, len(contents))
	for _, content := range contents {
		switch content.Kind {
		case llmprotocol.ContentText:
			if len(content.Raw) > 0 {
				return nil, errForeignCitations
			}
			part := responsesContentWire{Type: direction + "_text", Text: content.Text}
			if direction == "output" {
				part.Annotations = responsesAnnotations(content.Citations)
			}
			parts = append(parts, part)
		case llmprotocol.ContentRefusal:
			parts = append(parts, responsesContentWire{Type: "refusal", Refusal: content.Text})
		case llmprotocol.ContentReasoning:
			return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "reasoning_content_position", "Responses reasoning must be encoded as an ordered reasoning item", nil)
		case llmprotocol.ContentImage:
			if direction != "input" {
				return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "image_content_position", "Responses output messages cannot contain input images", nil)
			}
			imageURL := content.URL
			if content.Data != "" {
				imageURL = "data:" + content.MediaType + ";base64," + content.Data
			}
			// detail is required on input_image, and auto is the documented default.
			detail := content.Detail
			if detail == "" {
				detail = "auto"
			}
			parts = append(parts, responsesContentWire{Type: "input_image", ImageURL: imageURL, FileID: content.FileID, Detail: detail})
		case llmprotocol.ContentFile:
			if direction != "input" {
				return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "file_content_position", "Responses output messages cannot contain input files", nil)
			}
			fileData := ""
			if content.Data != "" {
				// Neutral content stores the MIME type separately from Base64 bytes.
				fileData = "data:" + content.MediaType + ";base64," + content.Data
			}
			parts = append(parts, responsesContentWire{Type: "input_file", FileURL: content.URL, FileID: content.FileID, FileData: fileData, Filename: content.Filename, Detail: content.Detail})
		default:
			return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "content cannot be encoded as Responses", nil)
		}
	}
	return wirejson.Marshal(parts)
}

func encodeResponsesToolChoice(choice llmprotocol.ToolChoice) json.RawMessage {
	switch choice.Mode {
	case llmprotocol.ToolChoiceAuto, llmprotocol.ToolChoiceNone, llmprotocol.ToolChoiceRequired:
		body, _ := json.Marshal(choice.Mode)
		return body
	case llmprotocol.ToolChoiceNamed:
		kind := "function"
		if choice.Kind == llmprotocol.ToolKindCustom {
			kind = "custom"
		}
		body, _ := json.Marshal(map[string]string{"type": kind, "name": choice.Name})
		return body
	case llmprotocol.ToolChoiceImageGeneration:
		body, _ := json.Marshal(map[string]string{"type": "image_generation"})
		return body
	default:
		return nil
	}
}
