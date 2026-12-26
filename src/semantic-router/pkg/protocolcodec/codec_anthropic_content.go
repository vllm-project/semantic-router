package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type anthropicContentBlockDecoder func(json.RawMessage, llmprotocol.Policy) (llmprotocol.Content, error)

func decodeAnthropicContentArray(
	raw json.RawMessage,
	policy llmprotocol.Policy,
	providerOutput bool,
	decodeBlock anthropicContentBlockDecoder,
) ([]llmprotocol.Content, error) {
	var blockBodies []json.RawMessage
	var err error
	if providerOutput {
		err = decodeProviderValue(raw, &blockBodies, policy)
	} else {
		err = decodeWireValue(raw, &blockBodies, policy)
	}
	if err != nil {
		return nil, err
	}
	contents := make([]llmprotocol.Content, 0, len(blockBodies))
	for _, blockBody := range blockBodies {
		content, err := decodeBlock(blockBody, policy)
		if err != nil {
			return nil, err
		}
		contents = append(contents, content)
	}
	return contents, nil
}

func decodeAnthropicRequestContentBlock(body json.RawMessage, policy llmprotocol.Policy) (llmprotocol.Content, error) {
	if content, ok, err := decodeAnthropicToolReference(body, policy); ok {
		return content, err
	}
	if content, ok := decodeAnthropicServerToolBlock(body); ok {
		return content, nil
	}
	typeName, err := anthropicRequestContentType(body)
	if err != nil {
		return llmprotocol.Content{}, err
	}
	return decodeAnthropicContentBlock(body, typeName, policy, false)
}

// decodeAnthropicToolReference reads a tool search result that names a deferred
// tool. Once the operator accepts the tools.defer_loading loss every tool is
// already sent in full, so the reference reaches the backend as the tool's name.
// Without that opt-in the block stays unsupported.
func decodeAnthropicToolReference(body json.RawMessage, policy llmprotocol.Policy) (llmprotocol.Content, bool, error) {
	if !slices.Contains(policy.AllowedLossyFields, llmprotocol.LossyFieldToolDeferLoading) {
		return llmprotocol.Content{}, false, nil
	}
	var reference struct {
		Type     string `json:"type"`
		ToolName string `json:"tool_name"`
	}
	if err := json.Unmarshal(body, &reference); err != nil || reference.Type != "tool_reference" {
		return llmprotocol.Content{}, false, nil
	}
	if err := decodeWireValue(body, &reference, policy); err != nil {
		return llmprotocol.Content{}, true, err
	}
	if reference.ToolName == "" {
		return llmprotocol.Content{}, true, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_content_variant", "Anthropic tool_reference requires tool_name", nil)
	}
	return llmprotocol.Content{Kind: llmprotocol.ContentText, Text: reference.ToolName}, true, nil
}

func decodeAnthropicResponseContentBlock(body json.RawMessage, policy llmprotocol.Policy) (llmprotocol.Content, error) {
	if content, ok := decodeAnthropicServerToolBlock(body); ok {
		return content, nil
	}
	typeName, err := anthropicResponseContentType(body)
	if err != nil {
		return llmprotocol.Content{}, err
	}
	return decodeAnthropicContentBlock(body, typeName, policy, true)
}

func decodeAnthropicContentBlock(
	body json.RawMessage,
	typeName string,
	policy llmprotocol.Policy,
	providerOutput bool,
) (llmprotocol.Content, error) {
	var block anthropicContentWire
	var err error
	if providerOutput {
		err = decodeProviderValue(body, &block, policy)
	} else {
		err = decodeWireValue(body, &block, policy)
	}
	if err != nil {
		return llmprotocol.Content{}, err
	}
	rules := anthropicContentFieldRules(typeName, providerOutput)
	if err = validateAnthropicContentVariant(body, typeName, rules, providerOutput); err != nil {
		return llmprotocol.Content{}, err
	}
	citations, err := anthropicTextCitations(typeName, block.Citations)
	if err != nil {
		return llmprotocol.Content{}, err
	}
	if err = validateAnthropicContentExtensions(block, rules, providerOutput); err != nil {
		return llmprotocol.Content{}, err
	}
	content, err := decodeAnthropicTypedContent(typeName, block, policy)
	content.Raw = citations
	return content, err
}

// anthropicFieldRule classifies a known field for one (block type, direction) pair.
type anthropicFieldRule uint8

const (
	anthropicFieldAccepted anthropicFieldRule = iota + 1
	anthropicFieldUnsupported
)

// Single source of truth for the variant and extension checks; fields outside a row belong to another variant.
var (
	anthropicRequestContentFields = map[string]map[string]anthropicFieldRule{
		// anthropicTextCitations carries citations on text and refuses them on every other type.
		"text":              anthropicFieldRules([]string{"cache_control", "citations", "text", "type"}),
		"thinking":          anthropicFieldRules([]string{"signature", "thinking", "type"}),
		"redacted_thinking": anthropicFieldRules([]string{"data", "type"}),
		"image":             anthropicFieldRules([]string{"cache_control", "source", "type"}, "transformations"),
		"document":          anthropicFieldRules([]string{"cache_control", "source", "type"}, "citations", "context", "title"),
		"tool_use":          anthropicFieldRules([]string{"cache_control", "caller", "id", "input", "name", "type"}, "toolset_name"),
		"tool_result":       anthropicFieldRules([]string{"cache_control", "content", "is_error", "tool_use_id", "type"}, "toolset_name"),
	}
	anthropicResponseContentFields = map[string]map[string]anthropicFieldRule{
		"text":              anthropicFieldRules([]string{"citations", "text", "type"}),
		"thinking":          anthropicFieldRules([]string{"signature", "thinking", "type"}),
		"redacted_thinking": anthropicFieldRules([]string{"data", "type"}),
		// toolset_name stays unsupported until a native tool loop can replay it; see #4323.
		"tool_use": anthropicFieldRules([]string{"caller", "id", "input", "name", "type"}, "toolset_name"),
	}
	anthropicKnownContentFields = []string{
		"cache_control", "caller", "citations", "content", "context", "data", "file_id", "id", "input",
		"is_error", "name", "signature", "source", "text", "thinking", "title", "tool_use_id",
		"toolset_name", "transformations", "type",
	}
	anthropicRequiredContentFields = map[string][]string{
		"text":              {"text"},
		"thinking":          {"thinking"},
		"redacted_thinking": {"data"},
		"image":             {"source"},
		"document":          {"source"},
		"tool_use":          {"id", "input", "name"},
		// content is optional for tool_result (official SDK contract); omitted content decodes to an empty result.
		"tool_result": {"tool_use_id"},
	}
)

// anthropicExtensionFields lists every field a rule may mark unsupported, in error-precedence order.
var anthropicExtensionFields = []struct {
	name  string
	value func(*anthropicContentWire) json.RawMessage
}{
	{"citations", func(block *anthropicContentWire) json.RawMessage { return block.Citations }},
	{"context", func(block *anthropicContentWire) json.RawMessage { return block.Context }},
	{"title", func(block *anthropicContentWire) json.RawMessage { return block.Title }},
	{"toolset_name", func(block *anthropicContentWire) json.RawMessage { return block.ToolsetName }},
	{"transformations", func(block *anthropicContentWire) json.RawMessage { return block.Transformations }},
}

func anthropicFieldRules(acceptedFields []string, unsupportedFields ...string) map[string]anthropicFieldRule {
	rules := make(map[string]anthropicFieldRule, len(acceptedFields)+len(unsupportedFields))
	for _, name := range acceptedFields {
		rules[name] = anthropicFieldAccepted
	}
	for _, name := range unsupportedFields {
		rules[name] = anthropicFieldUnsupported
	}
	return rules
}

func anthropicContentFieldRules(typeName string, providerOutput bool) map[string]anthropicFieldRule {
	if providerOutput {
		return anthropicResponseContentFields[typeName]
	}
	return anthropicRequestContentFields[typeName]
}

func validateAnthropicContentVariant(
	body json.RawMessage,
	typeName string,
	rules map[string]anthropicFieldRule,
	providerOutput bool,
) error {
	if rules == nil {
		return nil
	}
	var object map[string]json.RawMessage
	if err := json.Unmarshal(body, &object); err != nil {
		return err
	}
	if err := requireAnthropicContentFields(object, typeName, providerOutput); err != nil {
		return err
	}
	return rejectAnthropicContentVariantFields(object, rules, providerOutput)
}

func requireAnthropicContentFields(object map[string]json.RawMessage, typeName string, providerOutput bool) error {
	for _, name := range anthropicRequiredContentFields[typeName] {
		if _, present := object[name]; present {
			continue
		}
		category := llmprotocol.ErrorInvalidRequest
		code := "invalid_content_variant"
		message := "Anthropic content is missing the required field: " + name
		if providerOutput {
			category = llmprotocol.ErrorUpstreamUnavailable
			code = "invalid_response_content"
			message = "Anthropic provider output is missing the required field: " + name
		}
		return llmprotocol.NewError(category, code, message, nil)
	}
	return nil
}

func rejectAnthropicContentVariantFields(
	object map[string]json.RawMessage,
	rules map[string]anthropicFieldRule,
	providerOutput bool,
) error {
	for _, name := range anthropicKnownContentFields {
		if _, present := object[name]; !present {
			continue
		}
		if _, valid := rules[name]; valid {
			continue
		}
		category := llmprotocol.ErrorInvalidRequest
		code := "invalid_content_variant"
		message := "Anthropic content includes a field from a different union variant"
		if providerOutput {
			category = llmprotocol.ErrorUpstreamUnavailable
			code = "invalid_response_content"
			message = "Anthropic provider output mixes content union variants"
		}
		return llmprotocol.NewError(category, code, message+": "+name, nil)
	}
	return nil
}

func anthropicContentDiscriminator(body json.RawMessage) (string, error) {
	var discriminator struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(body, &discriminator); err != nil || discriminator.Type == "" {
		return "", llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "content_type_required", "Anthropic content type is required", err)
	}
	return discriminator.Type, nil
}

func anthropicRequestContentType(body json.RawMessage) (string, error) {
	typeName, err := anthropicContentDiscriminator(body)
	if err != nil {
		return "", err
	}
	switch typeName {
	case "text", "thinking", "redacted_thinking", "image", "document", "tool_use", "tool_result":
		return typeName, nil
	default:
		return "", llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "Anthropic content type "+strconv.Quote(typeName)+" is unsupported", nil)
	}
}

func anthropicResponseContentType(body json.RawMessage) (string, error) {
	typeName, err := anthropicContentDiscriminator(body)
	if err != nil {
		return "", err
	}
	switch typeName {
	case "text", "thinking", "redacted_thinking", "tool_use":
		return typeName, nil
	default:
		return "", llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "Anthropic response content type "+strconv.Quote(typeName)+" is unsupported", nil)
	}
}

func validateAnthropicContentExtensions(
	block anthropicContentWire,
	rules map[string]anthropicFieldRule,
	providerOutput bool,
) error {
	if err := validateAnthropicToolCaller(block.Caller, providerOutput); err != nil {
		return err
	}
	for _, field := range anthropicExtensionFields {
		value := bytes.TrimSpace(field.value(&block))
		if rules[field.name] != anthropicFieldUnsupported || len(value) == 0 || bytes.Equal(value, []byte("null")) {
			continue
		}
		return unsupportedAnthropicContentField(field.name, providerOutput)
	}
	return nil
}

func unsupportedAnthropicContentField(name string, providerOutput bool) error {
	if name == "citations" {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_citations", "Anthropic citations are not supported by the neutral contract", nil)
	}
	contract := "request"
	if providerOutput {
		contract = "response"
	}
	return llmprotocol.NewError(
		llmprotocol.ErrorUnsupportedFeature,
		"unsupported_content_"+name,
		"content."+name+" is not supported by the protocol-neutral "+contract+" contract",
		nil,
	)
}

func validateAnthropicToolCaller(raw json.RawMessage, providerOutput bool) error {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}

	var caller map[string]json.RawMessage
	if err := json.Unmarshal(trimmed, &caller); err != nil || caller == nil {
		return invalidAnthropicToolCaller(providerOutput, err)
	}
	var callerType string
	if err := json.Unmarshal(caller["type"], &callerType); err != nil || callerType == "" {
		return invalidAnthropicToolCaller(providerOutput, err)
	}
	if callerType != "direct" {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_content_caller",
			"the Router does not support Anthropic programmatic tool callers",
			nil,
		)
	}
	if len(caller) != 1 {
		return invalidAnthropicToolCaller(providerOutput, nil)
	}
	return nil
}

func invalidAnthropicToolCaller(providerOutput bool, cause error) error {
	category := llmprotocol.ErrorInvalidRequest
	code := "invalid_content_variant"
	message := "Anthropic tool_use caller must be an object with type direct"
	if providerOutput {
		category = llmprotocol.ErrorUpstreamUnavailable
		code = "invalid_response_content"
		message = "Anthropic provider output has an invalid tool_use caller"
	}
	return llmprotocol.NewError(category, code, message, cause)
}

func decodeAnthropicTypedContent(
	typeName string,
	block anthropicContentWire,
	policy llmprotocol.Policy,
) (llmprotocol.Content, error) {
	switch typeName {
	case "text":
		return llmprotocol.Content{Kind: llmprotocol.ContentText, Text: block.Text, Cache: decodeAnthropicCacheControl(block.CacheControl)}, nil
	case "thinking":
		if block.CacheControl != nil {
			return llmprotocol.Content{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot attach cache_control to thinking content", nil)
		}
		return llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Text: block.Thinking, Signature: block.Signature,
			Reasoning: llmprotocol.ReasoningScopeText,
		}, nil
	case "redacted_thinking":
		// The data is opaque continuity state. Carry it verbatim in Signature
		// so the existing reasoning-signature capability gate refuses any
		// target that cannot render it unchanged.
		return llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Signature: block.Data,
			Reasoning: llmprotocol.ReasoningScopeRedacted,
		}, nil
	case "image", "document":
		content, err := decodeAnthropicMediaContent(typeName, block.Source)
		content.Cache = decodeAnthropicCacheControl(block.CacheControl)
		return content, err
	case "tool_use":
		arguments := string(block.Input)
		if len(block.Input) == 0 {
			arguments = `{}`
		}
		return llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: block.ID, Name: block.Name, Arguments: arguments}, Cache: decodeAnthropicCacheControl(block.CacheControl)}, nil
	case "tool_result":
		resultContent, err := decodeAnthropicRequestContent(block.Content, policy)
		if err != nil {
			return llmprotocol.Content{}, err
		}
		return llmprotocol.Content{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: block.ToolUseID, Content: resultContent, IsError: block.IsError}, Cache: decodeAnthropicCacheControl(block.CacheControl)}, nil
	default:
		return llmprotocol.Content{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "Anthropic content type "+strconv.Quote(typeName)+" is unsupported", nil)
	}
}

func decodeAnthropicCacheControl(cache *anthropicCacheControlWire) *llmprotocol.CacheDirective {
	if cache == nil {
		return nil
	}
	return &llmprotocol.CacheDirective{Type: cache.Type, TTL: cache.TTL}
}

func encodeAnthropicCacheControl(cache *llmprotocol.CacheDirective) *anthropicCacheControlWire {
	if cache == nil {
		return nil
	}
	return &anthropicCacheControlWire{Type: cache.Type, TTL: cache.TTL}
}

func decodeAnthropicMediaContent(typeName string, source *anthropicMediaSourceWire) (llmprotocol.Content, error) {
	if source == nil {
		return llmprotocol.Content{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "media_source_required", "Anthropic media source is required", nil)
	}
	if err := validateAnthropicMediaSource(typeName, source); err != nil {
		return llmprotocol.Content{}, err
	}
	kind := llmprotocol.ContentImage
	if typeName == "document" {
		kind = llmprotocol.ContentFile
	}
	return llmprotocol.Content{Kind: kind, MediaType: source.MediaType, Data: source.Data, URL: source.URL, FileID: source.FileID}, nil
}

func validateAnthropicMediaSource(typeName string, source *anthropicMediaSourceWire) error {
	switch source.Type {
	case "base64":
		return validateAnthropicBase64Source(source)
	case "url":
		return validateAnthropicURLSource(source)
	case "file":
		return validateAnthropicFileSource(source)
	case "text", "content":
		if typeName != "document" {
			return invalidAnthropicMediaSource("Anthropic image sources do not support this source type")
		}
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_document_source",
			"the Router does not support this Anthropic document source",
			nil,
		)
	case "":
		return invalidAnthropicMediaSource("Anthropic media source type is required")
	default:
		return invalidAnthropicMediaSource("Anthropic media source type is invalid")
	}
}

func validateAnthropicBase64Source(source *anthropicMediaSourceWire) error {
	if source.Data == "" || source.MediaType == "" {
		return invalidAnthropicMediaSource("Anthropic base64 media sources require data and media_type")
	}
	if source.URL != "" || source.FileID != "" || len(source.Content) > 0 {
		return invalidAnthropicMediaSource("Anthropic base64 media sources cannot contain another source variant")
	}
	return nil
}

func validateAnthropicURLSource(source *anthropicMediaSourceWire) error {
	if source.URL == "" {
		return invalidAnthropicMediaSource("Anthropic URL media sources require url")
	}
	if source.Data != "" || source.MediaType != "" || source.FileID != "" || len(source.Content) > 0 {
		return invalidAnthropicMediaSource("Anthropic URL media sources cannot contain another source variant")
	}
	return nil
}

func validateAnthropicFileSource(source *anthropicMediaSourceWire) error {
	if source.FileID == "" {
		return invalidAnthropicMediaSource("Anthropic file media sources require file_id")
	}
	if source.Data != "" || source.MediaType != "" || source.URL != "" || len(source.Content) > 0 {
		return invalidAnthropicMediaSource("Anthropic file media sources cannot contain another source variant")
	}
	return nil
}

func invalidAnthropicMediaSource(message string) error {
	return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_media_source", message, nil)
}

func (AnthropicMessagesCodec) EncodeRequest(request llmprotocol.Request, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	request, projectionDiagnostics := llmprotocol.ProjectResponsesReasoning(request, llmprotocol.AnthropicMessagesV1, false)
	request, placementDiagnostics := llmprotocol.ProjectInstructionsAfterToolResults(request, llmprotocol.AnthropicMessagesV1)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, placementDiagnostics, policy.Limits.Diagnostics)
	if err := rejectReasoningContinuity(llmprotocol.AnthropicMessagesV1, llmprotocol.RequiredCapabilities(request)); err != nil {
		return nil, projectionDiagnostics, err
	}
	if envelope.CanReplay(llmprotocol.AnthropicMessagesV1, request.Generation, policy, false) {
		return append([]byte(nil), envelope.Request...), projectionDiagnostics, nil
	}
	if err := validateAnthropicEncodableRequest(request); err != nil {
		return nil, projectionDiagnostics, err
	}
	diagnostics, validationErr := anthropicRequestDiagnostics(request, policy)
	diagnostics = appendDiagnostics(projectionDiagnostics, diagnostics, policy.Limits.Diagnostics)
	if validationErr != nil {
		return nil, diagnostics, validationErr
	}
	wire, diagnostics, err := buildAnthropicRequestWire(request, policy, diagnostics)
	if err != nil {
		return nil, diagnostics, err
	}
	body, encodeErr := marshalWire(wire)
	return body, diagnostics, encodeErr
}

func validateAnthropicEncodableRequest(request llmprotocol.Request) error {
	if err := rejectChatOnlyControls(request); err != nil {
		return err
	}
	if request.Sampling.TopK != nil && *request.Sampling.TopK < 0 {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_top_k", "Messages cannot represent top_k=-1", nil)
	}
	if request.Sampling.Temperature != nil && *request.Sampling.Temperature > 1 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_anthropic_temperature",
			"Anthropic Messages cannot represent a temperature above 1",
			nil,
		)
	}
	if len(request.Messages) == 0 {
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"anthropic_messages_required",
			"Anthropic Messages requires at least one conversation message",
			nil,
		)
	}
	maxTokens := int64(defaultAnthropicMaxOutputTokens)
	if request.Sampling.MaxOutputTokens != nil {
		maxTokens = *request.Sampling.MaxOutputTokens
	}
	return validateAnthropicReasoningBudget(request, maxTokens, llmprotocol.ErrorUnsupportedFeature)
}

func buildAnthropicRequestWire(
	request llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics llmprotocol.Diagnostics,
) (anthropicRequestWire, llmprotocol.Diagnostics, error) {
	wire, baseDiagnostics, baseErr := encodeAnthropicBaseRequest(request)
	diagnostics = appendDiagnostics(diagnostics, baseDiagnostics, policy.Limits.Diagnostics)
	if baseErr != nil {
		return anthropicRequestWire{}, diagnostics, baseErr
	}
	if instructionErr := encodeAnthropicInstructions(&wire, request); instructionErr != nil {
		return anthropicRequestWire{}, diagnostics, instructionErr
	}
	if messagesErr := appendAnthropicMessages(&wire, responsesAssistantTurns(request)); messagesErr != nil {
		return anthropicRequestWire{}, diagnostics, messagesErr
	}
	if len(wire.Messages) == 0 {
		return anthropicRequestWire{}, diagnostics, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature, "anthropic_messages_required",
			"Anthropic Messages requires at least one conversation message", nil,
		)
	}
	if toolsErr := appendAnthropicTools(&wire, request.Tools); toolsErr != nil {
		return anthropicRequestWire{}, diagnostics, toolsErr
	}
	if toolChoiceErr := encodeAnthropicToolChoice(&wire, request); toolChoiceErr != nil {
		return anthropicRequestWire{}, diagnostics, toolChoiceErr
	}
	return wire, diagnostics, nil
}

func anthropicRequestDiagnostics(request llmprotocol.Request, policy llmprotocol.Policy) (llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	if request.PromptCacheKey != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "prompt_cache_key", "Messages does not use client cache-affinity keys")
	}
	if request.PromptCacheRetention != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "prompt_cache_retention", "Messages has no prompt-cache retention setting")
	}
	if request.ReasoningSummary != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "reasoning.summary", "Messages cannot request a reasoning summary")
	}
	if request.ReasoningContext != "" {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "reasoning.context", "Messages cannot choose which turns' reasoning a model reads")
	}
	if hasParticipantNames(request) {
		appendProviderFieldOmission(&diagnostics, policy, request.Trusted.SourceFormat, "messages[].name", "Messages has no participant names")
	}
	if err := appendAnthropicContentDiagnostics(&diagnostics, request, policy); err != nil {
		return diagnostics, err
	}
	if err := appendAnthropicStateDiagnostics(&diagnostics, request, policy); err != nil {
		return diagnostics, err
	}
	return diagnostics, appendAnthropicOutputDiagnostics(&diagnostics, request, policy)
}

func appendAnthropicContentDiagnostics(
	diagnostics *llmprotocol.Diagnostics,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
) error {
	contentGroups := make([][]llmprotocol.Content, 0, len(request.Instructions)+len(request.Messages))
	for _, instruction := range request.Instructions {
		contentGroups = append(contentGroups, instruction.Content)
	}
	for _, message := range request.Messages {
		contentGroups = append(contentGroups, message.Content)
	}
	for _, contents := range contentGroups {
		contentDiagnostics, err := anthropicContentDiagnostics(contents, request.Trusted.SourceFormat, policy)
		*diagnostics = appendDiagnostics(*diagnostics, contentDiagnostics, policy.Limits.Diagnostics)
		if err != nil {
			return err
		}
	}
	return nil
}

func appendAnthropicStateDiagnostics(
	diagnostics *llmprotocol.Diagnostics,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
) error {
	storing := request.Store != nil && *request.Store
	if request.PreviousResponseID != "" || request.ConversationID != "" || storing || request.Truncation == llmprotocol.TruncationAuto {
		return appendLossy(diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "conversation_state", "Messages has no stateful response reference")
	}
	return nil
}

func appendAnthropicOutputDiagnostics(
	diagnostics *llmprotocol.Diagnostics,
	request llmprotocol.Request,
	policy llmprotocol.Policy,
) error {
	if request.ReasoningEffort == "none" || request.ReasoningEffort == "minimal" {
		return appendLossy(
			diagnostics,
			policy,
			request.Trusted.SourceFormat,
			llmprotocol.AnthropicMessagesV1,
			"reasoning_effort",
			"Messages does not define the requested reasoning effort",
		)
	}
	if request.OutputFormat.Kind == llmprotocol.OutputJSONObject {
		return appendLossy(diagnostics, policy, request.Trusted.SourceFormat, llmprotocol.AnthropicMessagesV1, "output_format", "Messages requires an explicit JSON Schema")
	}
	if request.OutputFormat.Kind != llmprotocol.OutputJSONSchema {
		return nil
	}
	if request.OutputFormat.Strict != nil && !*request.OutputFormat.Strict {
		// an answer held to the schema is one a best-effort request accepts too
		*diagnostics = appendDiagnostics(*diagnostics, llmprotocol.Diagnostics{{
			Source: request.Trusted.SourceFormat, Target: llmprotocol.AnthropicMessagesV1,
			Field: "output_format.strict", Action: llmprotocol.DiagnosticApproximated,
			Reason: "Messages always enforces its output schema",
		}}, policy.Limits.Diagnostics)
	}
	if request.OutputFormat.Name != "" && request.OutputFormat.Name != "structured_output" {
		appendProviderFieldOmission(diagnostics, policy, request.Trusted.SourceFormat, "output_format.name", "Messages output schemas are unnamed")
	}
	if request.OutputFormat.Description != "" {
		appendProviderFieldOmission(diagnostics, policy, request.Trusted.SourceFormat, "output_format.description", "Messages output schemas do not carry descriptions")
	}
	return nil
}

func encodeAnthropicBaseRequest(request llmprotocol.Request) (anthropicRequestWire, llmprotocol.Diagnostics, error) {
	wire := anthropicRequestWire{
		Model: request.Model, Stream: request.Stream, Temperature: request.Sampling.Temperature,
		TopP: request.Sampling.TopP, TopK: request.Sampling.TopK, StopSequences: append([]string(nil), request.Sampling.Stop...),
		ContextManagement: append(json.RawMessage(nil), request.ContextManagement...),
		Safeguards:        append(json.RawMessage(nil), request.Safeguards...),
	}
	var diagnostics llmprotocol.Diagnostics
	if request.Sampling.MaxOutputTokens == nil {
		wire.MaxTokens = llmprotocol.Int64(defaultAnthropicMaxOutputTokens)
		diagnostics = append(diagnostics, llmprotocol.Diagnostic{
			Source: request.Trusted.SourceFormat,
			Target: llmprotocol.AnthropicMessagesV1,
			Field:  "max_tokens",
			Action: llmprotocol.DiagnosticGenerated,
			Reason: fmt.Sprintf("Anthropic Messages requires an explicit output limit; the source request omitted one, so %d was sent; "+
				"request_params.default_max_tokens sets this value", defaultAnthropicMaxOutputTokens),
		})
	} else {
		wire.MaxTokens = llmprotocol.Int64(*request.Sampling.MaxOutputTokens)
	}
	switch request.ReasoningMode {
	case llmprotocol.ReasoningModeDisabled:
		wire.Thinking = &anthropicThinkingWire{Type: "disabled"}
	case llmprotocol.ReasoningModeAdaptive:
		wire.Thinking = &anthropicThinkingWire{Type: "adaptive", Display: request.ReasoningDisplay}
	case llmprotocol.ReasoningModeEnabled:
		if request.ReasoningBudgetTokens == nil {
			return wire, diagnostics, llmprotocol.NewError(
				llmprotocol.ErrorInvalidRequest,
				"reasoning_budget_required",
				"enabled reasoning requires a token budget",
				nil,
			)
		}
		wire.Thinking = &anthropicThinkingWire{Type: "enabled", BudgetTokens: llmprotocol.Int64(*request.ReasoningBudgetTokens), Display: request.ReasoningDisplay}
	default:
		switch {
		case request.ReasoningBudgetTokens != nil:
			wire.Thinking = &anthropicThinkingWire{Type: "enabled", BudgetTokens: llmprotocol.Int64(*request.ReasoningBudgetTokens), Display: request.ReasoningDisplay}
		case request.ReasoningDisplay != "":
			// A display from a protocol without a reasoning switch leaves how
			// much to think to the model.
			wire.Thinking = &anthropicThinkingWire{Type: "adaptive", Display: request.ReasoningDisplay}
		}
	}
	if userID := request.EndUserID; userID != "" {
		wire.Metadata = &anthropicMetadataWire{UserID: userID}
	}
	if request.ReasoningEffort != "" || request.OutputFormat.Kind == llmprotocol.OutputJSONSchema {
		wire.OutputConfig = &anthropicOutputConfigWire{Effort: request.ReasoningEffort}
		if request.OutputFormat.Kind == llmprotocol.OutputJSONSchema {
			wire.OutputConfig.Format = &anthropicJSONOutputFormatWire{
				Type:   "json_schema",
				Schema: append(json.RawMessage(nil), request.OutputFormat.Schema...),
			}
		}
	}
	return wire, diagnostics, nil
}

func validateAnthropicReasoningBudget(
	request llmprotocol.Request,
	maxTokens int64,
	category llmprotocol.ErrorCategory,
) error {
	if request.ReasoningBudgetTokens == nil ||
		request.ReasoningMode != "" && request.ReasoningMode != llmprotocol.ReasoningModeEnabled {
		return nil
	}
	budget := *request.ReasoningBudgetTokens
	if budget >= 1024 && budget < maxTokens {
		return nil
	}
	code := "invalid_anthropic_reasoning_budget"
	if category == llmprotocol.ErrorUnsupportedFeature {
		code = "unsupported_anthropic_reasoning_budget"
	}
	return llmprotocol.NewError(
		category,
		code,
		"Anthropic reasoning budget must be at least 1024 and less than max_tokens",
		nil,
	)
}

func encodeAnthropicInstructions(wire *anthropicRequestWire, request llmprotocol.Request) error {
	if len(request.Instructions) == 0 {
		return nil
	}
	// developer is OpenAI's successor to system and Anthropic's system field is
	// the same channel, so every instruction role maps onto it equivalently.
	contents := make([]llmprotocol.Content, 0)
	for _, instruction := range request.Instructions {
		contents = append(contents, instruction.Content...)
	}
	encoded, err := encodeAnthropicRequestContent(contents)
	if err == nil && !bytes.Equal(encoded, []byte("[]")) {
		wire.System = encoded
	}
	return err
}

func appendAnthropicMessages(wire *anthropicRequestWire, messages []llmprotocol.Message) error {
	for _, message := range messages {
		encoded, err := encodeAnthropicMessage(message)
		if err != nil {
			return err
		}
		wire.Messages = append(wire.Messages, encoded...)
	}
	return nil
}

func appendAnthropicTools(wire *anthropicRequestWire, tools []llmprotocol.Tool) error {
	encoded := make([]any, 0, len(tools))
	for _, tool := range tools {
		if tool.Kind == llmprotocol.ToolKindServer {
			raw, err := encodeAnthropicServerTool(tool)
			if err != nil {
				return err
			}
			encoded = append(encoded, raw)
			continue
		}
		encoded = append(encoded, anthropicToolWire{Name: tool.Name, Description: tool.Description, InputSchema: tool.InputSchema, Strict: tool.Strict, CacheControl: encodeAnthropicCacheControl(tool.Cache)})
	}
	if len(encoded) == 0 {
		return nil
	}
	var err error
	wire.Tools, err = json.Marshal(encoded)
	return err
}

func encodeAnthropicToolChoice(wire *anthropicRequestWire, request llmprotocol.Request) error {
	if request.ToolChoice.Mode != "" {
		wire.ToolChoice = &anthropicToolChoiceWire{}
		switch request.ToolChoice.Mode {
		case llmprotocol.ToolChoiceAuto:
			wire.ToolChoice.Type = "auto"
		case llmprotocol.ToolChoiceNone:
			wire.ToolChoice.Type = "none"
		case llmprotocol.ToolChoiceRequired:
			wire.ToolChoice.Type = "any"
		case llmprotocol.ToolChoiceNamed:
			wire.ToolChoice.Type, wire.ToolChoice.Name = "tool", request.ToolChoice.Name
		default:
			return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_choice", "tool choice is invalid", nil)
		}
		// Anthropic's none variant accepts only type. Parallel control has no
		// effect when tool use is forbidden, so omit it rather than emit invalid wire.
		if request.ParallelToolCalls != nil && request.ToolChoice.Mode != llmprotocol.ToolChoiceNone {
			disable := !*request.ParallelToolCalls
			wire.ToolChoice.DisableParallelToolUse = &disable
		}
	}
	return nil
}

func encodeAnthropicMessage(message llmprotocol.Message) ([]anthropicMessageWire, error) {
	role := message.Role
	// developer is OpenAI's successor to system, so a later developer message
	// takes the same channel as a Messages client's system message in place.
	if role == llmprotocol.RoleDeveloper {
		role = llmprotocol.RoleSystem
	}
	if role == llmprotocol.RoleTool {
		role = llmprotocol.RoleUser
	}
	if role != llmprotocol.RoleSystem && role != llmprotocol.RoleUser && role != llmprotocol.RoleAssistant {
		return nil, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_role", "message role cannot be encoded as Anthropic Messages", nil)
	}
	content, err := encodeAnthropicRequestContent(message.Content)
	if err != nil {
		return nil, err
	}
	if bytes.Equal(content, []byte("[]")) && message.ReasoningEffort == "" {
		// Empty instructions carry no text, just like an empty top-level system.
		if role == llmprotocol.RoleSystem {
			return nil, nil
		}
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "empty_anthropic_message", "Anthropic Messages cannot represent a message containing only empty text", nil)
	}
	wire := anthropicMessageWire{Role: string(role), Content: content}
	if message.ReasoningEffort != "" {
		wire.OutputConfig = &anthropicOutputConfigWire{Effort: message.ReasoningEffort}
	}
	return []anthropicMessageWire{wire}, nil
}

// Empty text is not a valid Anthropic request block. Keep the neutral request
// unchanged so other targets and response encoding retain their own semantics.
func encodeAnthropicRequestContent(contents []llmprotocol.Content) (json.RawMessage, error) {
	filtered := make([]llmprotocol.Content, 0, len(contents))
	for _, content := range contents {
		if content.Kind == llmprotocol.ContentText && content.Text == "" {
			if content.Cache != nil {
				return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot preserve cache_control on an empty text block", nil)
			}
			continue
		}
		filtered = append(filtered, content)
	}
	return encodeAnthropicContent(filtered)
}

func encodeAnthropicContent(contents []llmprotocol.Content) (json.RawMessage, error) {
	blocks := make([]anthropicContentWire, 0, len(contents))
	for _, content := range contents {
		block, err := encodeAnthropicContentBlock(content)
		if err != nil {
			return nil, err
		}
		blocks = append(blocks, block)
	}
	return json.Marshal(blocks)
}

func encodeAnthropicContentBlock(content llmprotocol.Content) (anthropicContentWire, error) {
	switch content.Kind {
	case llmprotocol.ContentText:
		return anthropicContentWire{Type: "text", Text: content.Text, Citations: content.Raw, CacheControl: encodeAnthropicCacheControl(content.Cache)}, nil
	case llmprotocol.ContentServerTool:
		if content.ServerToolFormat() != llmprotocol.AnthropicMessagesV1 {
			return anthropicContentWire{}, errForeignServerToolBlock
		}
		return anthropicContentWire{raw: content.Raw}, nil
	case llmprotocol.ContentReasoning:
		if err := requireReasoningRepresentation(llmprotocol.AnthropicMessagesV1, []llmprotocol.Content{content}); err != nil {
			return anthropicContentWire{}, err
		}
		if content.Reasoning == llmprotocol.ReasoningScopeRedacted {
			// Opaque redacted state has no text and no cache directive; emit
			// the data verbatim so Messages keeps the block byte-for-byte.
			return anthropicContentWire{Type: "redacted_thinking", Data: content.Signature}, nil
		}
		if content.Cache != nil {
			return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot attach cache_control to thinking content", nil)
		}
		return anthropicContentWire{Type: "thinking", Thinking: content.Text, Signature: content.Signature, CacheControl: encodeAnthropicCacheControl(content.Cache)}, nil
	case llmprotocol.ContentImage, llmprotocol.ContentFile:
		if content.Kind == llmprotocol.ContentFile && content.Detail != "" {
			return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "file_detail", "Anthropic Messages cannot encode file detail", nil)
		}
		block := encodeAnthropicMediaBlock(content)
		block.CacheControl = encodeAnthropicCacheControl(content.Cache)
		return block, nil
	case llmprotocol.ContentToolCall:
		block, err := encodeAnthropicToolCallBlock(content.ToolCall)
		block.CacheControl = encodeAnthropicCacheControl(content.Cache)
		return block, err
	case llmprotocol.ContentToolResult:
		block, err := encodeAnthropicToolResultBlock(content.ToolResult)
		block.CacheControl = encodeAnthropicCacheControl(content.Cache)
		return block, err
	case llmprotocol.ContentRefusal:
		if content.Cache != nil {
			return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_cache_directive", "Anthropic Messages cannot attach cache_control to refusal content", nil)
		}
		return anthropicContentWire{Type: "text", Text: content.Text}, nil
	default:
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "content cannot be encoded as Anthropic Messages", nil)
	}
}

func encodeAnthropicMediaBlock(content llmprotocol.Content) anthropicContentWire {
	typeName := "image"
	if content.Kind == llmprotocol.ContentFile {
		typeName = "document"
	}
	sourceType := "base64"
	if content.URL != "" {
		sourceType = "url"
	} else if content.FileID != "" {
		sourceType = "file"
	}
	return anthropicContentWire{Type: typeName, Source: &anthropicMediaSourceWire{
		Type: sourceType, MediaType: content.MediaType, Data: content.Data,
		URL: content.URL, FileID: content.FileID,
	}}
}

func encodeAnthropicToolCallBlock(call *llmprotocol.ToolCall) (anthropicContentWire, error) {
	if call == nil {
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_call", "tool call is invalid", nil)
	}
	arguments := json.RawMessage(call.Arguments)
	if !json.Valid(arguments) {
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_arguments", "tool arguments must be JSON", nil)
	}
	return anthropicContentWire{Type: "tool_use", ID: call.ID, Name: call.Name, Input: arguments}, nil
}

func encodeAnthropicToolResultBlock(result *llmprotocol.ToolResult) (anthropicContentWire, error) {
	if result == nil {
		return anthropicContentWire{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_result", "tool result is invalid", nil)
	}
	content, err := encodeAnthropicRequestContent(result.Content)
	if err != nil {
		return anthropicContentWire{}, err
	}
	return anthropicContentWire{Type: "tool_result", ToolUseID: result.CallID, Content: content, IsError: result.IsError}, nil
}

func anthropicContentDiagnostics(contents []llmprotocol.Content, source llmprotocol.WireFormat, policy llmprotocol.Policy) (llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	for _, content := range contents {
		if len(content.Citations) > 0 {
			if err := appendLossy(&diagnostics, policy, source, llmprotocol.AnthropicMessagesV1, "content.citations", "Messages cannot represent URL citations"); err != nil {
				return diagnostics, err
			}
		}
		if content.Kind == llmprotocol.ContentRefusal {
			if err := appendLossy(&diagnostics, policy, source, llmprotocol.AnthropicMessagesV1, "content.refusal", "Messages represents refusal as ordinary text"); err != nil {
				return diagnostics, err
			}
		}
		appendAnthropicMediaOmissions(&diagnostics, content, source, policy)
		if content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil {
			nested, err := anthropicContentDiagnostics(content.ToolResult.Content, source, policy)
			diagnostics = appendDiagnostics(diagnostics, nested, policy.Limits.Diagnostics)
			if err != nil {
				return diagnostics, err
			}
		}
	}
	return diagnostics, nil
}

// Messages images have no detail level and documents no file name. The
// default detail, auto, loses nothing.
func appendAnthropicMediaOmissions(diagnostics *llmprotocol.Diagnostics, content llmprotocol.Content, source llmprotocol.WireFormat, policy llmprotocol.Policy) {
	if content.Kind == llmprotocol.ContentImage && content.Detail != "" && content.Detail != "auto" {
		appendProviderFieldOmission(diagnostics, policy, source, "content.image.detail", "Messages images have no detail level")
	}
	if content.Kind == llmprotocol.ContentFile && content.Filename != "" {
		appendProviderFieldOmission(diagnostics, policy, source, "content.file.filename", "Messages documents have no file name")
	}
}
