package protocolcodec

import (
	"bytes"
	"encoding/json"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/wirejson"
)

const defaultAnthropicMaxOutputTokens int64 = 4096

type AnthropicMessagesCodec struct{}

func (AnthropicMessagesCodec) Format() llmprotocol.WireFormat { return llmprotocol.AnthropicMessagesV1 }
func (AnthropicMessagesCodec) Stateless() bool                { return true }
func (AnthropicMessagesCodec) Capabilities() llmprotocol.CapabilitySet {
	return llmprotocol.Capabilities(
		llmprotocol.CapabilityText, llmprotocol.CapabilityImageInput, llmprotocol.CapabilityFileInput,
		llmprotocol.CapabilityTools, llmprotocol.CapabilityParallelTools, llmprotocol.CapabilityReasoning,
		llmprotocol.CapabilityStrictToolSchema,
		llmprotocol.CapabilityStreaming, llmprotocol.CapabilityCacheAccounting,
		llmprotocol.CapabilityReasoningAccounting, llmprotocol.CapabilityAuthoritativeUsage,
		llmprotocol.CapabilityCacheDirectives, llmprotocol.CapabilityReasoningDisable,
		llmprotocol.CapabilityReasoningBudget, llmprotocol.CapabilityReasoningEffort,
		llmprotocol.CapabilityStrictJSONSchema, llmprotocol.CapabilitySamplingTopK,
		llmprotocol.CapabilityStopSequences, llmprotocol.CapabilityReasoningAdaptive,
		llmprotocol.CapabilityReasoningSignature, llmprotocol.CapabilityReasoningDisplay,
		llmprotocol.CapabilityMatchedStopSequence, llmprotocol.CapabilityServerTools,
	)
}

type anthropicRequestWire struct {
	Model             string                     `json:"model"`
	System            json.RawMessage            `json:"system,omitempty"`
	Messages          []anthropicMessageWire     `json:"messages"`
	MaxTokens         *int64                     `json:"max_tokens"`
	Temperature       *float64                   `json:"temperature,omitempty"`
	TopP              *float64                   `json:"top_p,omitempty"`
	TopK              *int64                     `json:"top_k,omitempty"`
	StopSequences     []string                   `json:"stop_sequences,omitempty"`
	Tools             json.RawMessage            `json:"tools,omitempty"`
	ToolChoice        *anthropicToolChoiceWire   `json:"tool_choice,omitempty"`
	Metadata          *anthropicMetadataWire     `json:"metadata,omitempty"`
	Thinking          *anthropicThinkingWire     `json:"thinking,omitempty"`
	Stream            bool                       `json:"stream,omitempty"`
	InferenceGeo      json.RawMessage            `json:"inference_geo,omitempty"`
	Container         json.RawMessage            `json:"container,omitempty"`
	CacheControl      json.RawMessage            `json:"cache_control,omitempty"`
	OutputConfig      *anthropicOutputConfigWire `json:"output_config,omitempty"`
	ServiceTier       json.RawMessage            `json:"service_tier,omitempty"`
	ContextManagement json.RawMessage            `json:"context_management,omitempty"`
	Safeguards        json.RawMessage            `json:"safeguards,omitempty"`
	// Thread is the Anthropic SDKs' server-held conversation state. Routing a
	// turn reads the whole conversation, so the Router refuses it with the
	// error code their SDKs retry without.
	Thread json.RawMessage `json:"thread,omitempty"`
}

type anthropicMessageWire struct {
	Role         string                     `json:"role"`
	Content      json.RawMessage            `json:"content"`
	OutputConfig *anthropicOutputConfigWire `json:"output_config,omitempty"`
	ClearAt      string                     `json:"clear_at,omitempty"`
}

type anthropicContentWire struct {
	Type            string                     `json:"type"`
	Text            string                     `json:"text,omitempty"`
	Thinking        string                     `json:"thinking,omitempty"`
	Signature       string                     `json:"signature,omitempty"`
	Data            string                     `json:"data,omitempty"`
	ID              string                     `json:"id,omitempty"`
	Name            string                     `json:"name,omitempty"`
	Input           json.RawMessage            `json:"input,omitempty"`
	ToolUseID       string                     `json:"tool_use_id,omitempty"`
	Content         json.RawMessage            `json:"content,omitempty"`
	IsError         *bool                      `json:"is_error,omitempty"`
	Source          *anthropicMediaSourceWire  `json:"source,omitempty"`
	Citations       json.RawMessage            `json:"citations,omitempty"`
	CacheControl    *anthropicCacheControlWire `json:"cache_control,omitempty"`
	Caller          json.RawMessage            `json:"caller,omitempty"`
	Context         json.RawMessage            `json:"context,omitempty"`
	Title           json.RawMessage            `json:"title,omitempty"`
	ToolsetName     json.RawMessage            `json:"toolset_name,omitempty"`
	Transformations json.RawMessage            `json:"transformations,omitempty"`
	FileID          string                     `json:"file_id,omitempty"`
	// raw is a server tool block, sent as it was written.
	raw json.RawMessage
	// signed renders a thinking block's signature even when it is empty, as
	// Messages replies carry it. It is not a wire field.
	signed bool
}

func (wire anthropicContentWire) MarshalJSON() ([]byte, error) { return wire.AppendJSON(nil) }

func (wire anthropicContentWire) AppendJSON(out []byte) ([]byte, error) {
	if wire.raw != nil {
		return appendRawJSON(out, wire.raw)
	}
	var always []string
	switch wire.Type {
	case "text":
		always = []string{"text"}
	case "thinking":
		always = []string{"thinking"}
		if wire.signed {
			always = append(always, "signature")
		}
	case "redacted_thinking":
		// data is required by Messages; omitempty alone would drop an empty
		// payload and emit a block the API would reject.
		always = []string{"data"}
	}
	type wireAlias anthropicContentWire
	return wirejson.AppendSorted(out, wireAlias(wire), always...)
}

type anthropicMediaSourceWire struct {
	Type      string          `json:"type"`
	MediaType string          `json:"media_type,omitempty"`
	Data      string          `json:"data,omitempty"`
	URL       string          `json:"url,omitempty"`
	FileID    string          `json:"file_id,omitempty"`
	Content   json.RawMessage `json:"content,omitempty"`
}

type anthropicToolWire struct {
	Name                string                     `json:"name"`
	Description         string                     `json:"description,omitempty"`
	InputSchema         json.RawMessage            `json:"input_schema"`
	Strict              *bool                      `json:"strict,omitempty"`
	Type                string                     `json:"type,omitempty"`
	AllowedCallers      json.RawMessage            `json:"allowed_callers,omitempty"`
	CacheControl        *anthropicCacheControlWire `json:"cache_control,omitempty"`
	DeferLoading        json.RawMessage            `json:"defer_loading,omitempty"`
	EagerInputStreaming json.RawMessage            `json:"eager_input_streaming,omitempty"`
	InputExamples       json.RawMessage            `json:"input_examples,omitempty"`
}

type anthropicCacheControlWire struct {
	Type string `json:"type"`
	TTL  string `json:"ttl,omitempty"`
}

type anthropicMetadataWire struct {
	UserID string `json:"user_id,omitempty"`
}

type anthropicToolChoiceWire struct {
	Type                   string `json:"type"`
	Name                   string `json:"name,omitempty"`
	DisableParallelToolUse *bool  `json:"disable_parallel_tool_use,omitempty"`
}

type anthropicThinkingWire struct {
	Type         string                     `json:"type"`
	BudgetTokens *int64                     `json:"budget_tokens,omitempty"`
	Display      string                     `json:"display,omitempty"`
	BlockBinding *anthropicBlockBindingWire `json:"block_binding,omitempty"`
}

// anthropicBlockBindingWire says what Anthropic does with a thinking block
// whose system prompt, tools or earlier messages are not what they were when
// the block was written. The client's anthropic-beta header turns it on.
// https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
type anthropicBlockBindingWire struct {
	PrefixMismatchBehavior string `json:"prefix_mismatch_behavior,omitempty"`
}

type anthropicOutputConfigWire struct {
	Effort string                         `json:"effort,omitempty"`
	Format *anthropicJSONOutputFormatWire `json:"format,omitempty"`
}

type anthropicJSONOutputFormatWire struct {
	Type   string          `json:"type"`
	Schema json.RawMessage `json:"schema"`
}

func (AnthropicMessagesCodec) DecodeRequest(body []byte, policy llmprotocol.Policy) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	var wire anthropicRequestWire
	if err := decodeWire(body, &wire, policy); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
	}
	if err := validateAnthropicRequestWire(wire); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
	}
	request := decodeAnthropicBaseRequest(wire)
	var diagnostics llmprotocol.Diagnostics
	if err := decodeAnthropicRequestFields(wire, &request, policy, &diagnostics); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
	}
	return request, requestEnvelope(llmprotocol.AnthropicMessagesV1, body, request.Generation, policy), diagnostics, nil
}

func validateAnthropicRequestWire(wire anthropicRequestWire) error {
	if err := rejectAnthropicThread(wire.Thread); err != nil {
		return err
	}
	if wire.TopK != nil && *wire.TopK < 0 {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_top_k", "Messages top_k cannot be negative", nil)
	}
	if err := rejectUnsupportedRequestFields(map[string]json.RawMessage{
		"inference_geo": wire.InferenceGeo, "container": wire.Container,
		"cache_control": wire.CacheControl,
		"service_tier":  wire.ServiceTier,
	}); err != nil {
		return err
	}
	if wire.MaxTokens == nil {
		return llmprotocol.NewError(
			llmprotocol.ErrorInvalidRequest,
			"max_tokens_required",
			"Anthropic max_tokens is required",
			nil,
		)
	}
	if wire.Temperature != nil && *wire.Temperature > 1 {
		return llmprotocol.NewError(
			llmprotocol.ErrorInvalidRequest,
			"invalid_anthropic_temperature",
			"Anthropic temperature must be between 0 and 1",
			nil,
		)
	}
	if len(wire.Messages) == 0 {
		return llmprotocol.NewError(
			llmprotocol.ErrorInvalidRequest,
			"messages_required",
			"Anthropic messages must contain at least one item",
			nil,
		)
	}
	return nil
}

const anthropicThreadUnsupportedCode = "thread_unsupported_request"

// rejectAnthropicThread refuses server-held message threads. Anthropic's SDKs
// act on error.details.error_code = thread_unsupported_request by retrying
// without thread and sending the full conversation.
func rejectAnthropicThread(thread json.RawMessage) error {
	trimmed := bytes.TrimSpace(thread)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return nil
	}
	protocolError := llmprotocol.NewError(
		llmprotocol.ErrorInvalidRequest,
		anthropicThreadUnsupportedCode,
		"Anthropic message threads are not supported; send the full conversation without thread",
		nil,
	)
	protocolError.DetailsErrorCode = anthropicThreadUnsupportedCode
	return protocolError
}

func decodeAnthropicRequestFields(
	wire anthropicRequestWire,
	request *llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) error {
	if err := decodeAnthropicOutputConfig(wire.OutputConfig, request); err != nil {
		return err
	}
	if err := decodeAnthropicThinking(wire.Thinking, request); err != nil {
		return err
	}
	if err := validateAnthropicReasoningBudget(*request, *wire.MaxTokens, llmprotocol.ErrorInvalidRequest); err != nil {
		return err
	}
	if err := decodeAnthropicSystem(wire.System, request, policy); err != nil {
		return err
	}
	changes, inPlace, err := decodeAnthropicMessages(wire.Messages, request, policy, diagnostics)
	if err != nil {
		return err
	}
	if err := decodeAnthropicTools(wire.Tools, request, policy, diagnostics); err != nil {
		return err
	}
	if err := applyAnthropicToolChanges(request, changes, inPlace); err != nil {
		return err
	}
	return decodeAnthropicToolChoice(wire.ToolChoice, request)
}

func decodeAnthropicOutputConfig(output *anthropicOutputConfigWire, request *llmprotocol.Request) error {
	if output == nil {
		return nil
	}
	if output.Effort != "" {
		switch output.Effort {
		case "low", "medium", "high", "xhigh", "max":
			request.ReasoningEffort = output.Effort
		default:
			return llmprotocol.NewError(
				llmprotocol.ErrorInvalidRequest,
				"invalid_reasoning_effort",
				"Anthropic output effort is invalid",
				nil,
			)
		}
	}
	if output.Format == nil {
		return nil
	}
	if output.Format.Type != "json_schema" || len(output.Format.Schema) == 0 {
		return llmprotocol.NewError(
			llmprotocol.ErrorInvalidRequest,
			"invalid_output_format",
			"Anthropic output format must contain a JSON Schema",
			nil,
		)
	}
	request.OutputFormat = llmprotocol.OutputFormat{
		Kind: llmprotocol.OutputJSONSchema,
		// Anthropic does not name output schemas. The stable neutral name is used
		// only when translating to an OpenAI wire contract that requires one.
		Name:   "structured_output",
		Strict: llmprotocol.Bool(true),
		Schema: append(json.RawMessage(nil), output.Format.Schema...),
	}
	return nil
}

func decodeAnthropicBaseRequest(wire anthropicRequestWire) llmprotocol.Request {
	request := llmprotocol.Request{
		Generation: 1, Model: wire.Model, Stream: wire.Stream,
		Sampling: llmprotocol.Sampling{
			Temperature: wire.Temperature, TopP: wire.TopP, TopK: wire.TopK,
			MaxOutputTokens: llmprotocol.Int64(*wire.MaxTokens), Stop: append([]string(nil), wire.StopSequences...),
		},
		Trusted:           llmprotocol.TrustedMetadata{SourceFormat: llmprotocol.AnthropicMessagesV1},
		ContextManagement: append(json.RawMessage(nil), wire.ContextManagement...),
		Safeguards:        append(json.RawMessage(nil), wire.Safeguards...),
	}
	if wire.Metadata != nil && wire.Metadata.UserID != "" {
		request.EndUserID = wire.Metadata.UserID
	}
	return request
}

func decodeAnthropicThinking(thinking *anthropicThinkingWire, request *llmprotocol.Request) error {
	if thinking == nil {
		return nil
	}
	switch thinking.Type {
	case "enabled":
		if thinking.BudgetTokens == nil {
			return llmprotocol.NewError(
				llmprotocol.ErrorInvalidRequest,
				"reasoning_budget_required",
				"enabled Anthropic thinking requires budget_tokens",
				nil,
			)
		}
		request.ReasoningMode = llmprotocol.ReasoningModeEnabled
		request.ReasoningBudgetTokens = llmprotocol.Int64(*thinking.BudgetTokens)
		request.ReasoningDisplay = thinking.Display
	case "disabled", "between_tools":
		if thinking.BudgetTokens != nil || thinking.Display != "" || thinking.BlockBinding != nil {
			return llmprotocol.NewError(
				llmprotocol.ErrorInvalidRequest,
				"invalid_"+thinking.Type+"_thinking",
				thinking.Type+" Anthropic thinking cannot include budget_tokens, display or block_binding",
				nil,
			)
		}
		request.ReasoningMode = llmprotocol.ReasoningMode(thinking.Type)
	case "adaptive":
		if thinking.BudgetTokens != nil {
			return llmprotocol.NewError(
				llmprotocol.ErrorInvalidRequest,
				"invalid_adaptive_thinking",
				"adaptive Anthropic thinking cannot include budget_tokens",
				nil,
			)
		}
		request.ReasoningMode = llmprotocol.ReasoningModeAdaptive
		request.ReasoningDisplay = thinking.Display
	case "":
		return llmprotocol.NewError(
			llmprotocol.ErrorInvalidRequest,
			"thinking_type_required",
			"Anthropic thinking type is required",
			nil,
		)
	default:
		return llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature, "unsupported_thinking_mode",
			"Anthropic thinking mode is unsupported", nil,
		)
	}
	if thinking.BlockBinding != nil {
		request.ReasoningPrefixMismatch = thinking.BlockBinding.PrefixMismatchBehavior
	}
	return nil
}

func decodeAnthropicSystem(raw json.RawMessage, request *llmprotocol.Request, policy llmprotocol.Policy) error {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil
	}
	contents, err := decodeAnthropicRequestContent(raw, policy)
	if err != nil {
		return err
	}
	request.Instructions = []llmprotocol.InstructionBlock{{Role: llmprotocol.RoleSystem, Content: contents}}
	return nil
}

// decodeAnthropicMessages decodes messages and returns what the system messages
// among them change about the tools, and whether each of those blocks is kept
// where it stood.
func decodeAnthropicMessages(
	messages []anthropicMessageWire,
	request *llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) ([]anthropicToolChange, bool, error) {
	var changes []anthropicToolChange
	inPlace := true
	for position, messageWire := range messages {
		if err := decodeAnthropicClearAt(messageWire); err != nil {
			return nil, false, err
		}
		rest, taken, err := takeAnthropicToolChanges(messageWire, policy, diagnostics)
		if err != nil {
			return nil, false, err
		}
		changes = append(changes, taken...)
		var message []llmprotocol.Message
		if rest != nil {
			if message, err = decodeAnthropicMessage(*rest, policy); err != nil {
				return nil, false, err
			}
		}
		for part := range message {
			message[part].SourcePosition, message[part].ClearAt = position+1, messageWire.ClearAt
		}
		inPlace = keepAnthropicToolChanges(request.Messages, message, taken) && inPlace
		request.Messages = append(request.Messages, message...)
	}
	return changes, inPlace, nil
}

func decodeAnthropicTools(
	raw json.RawMessage,
	request *llmprotocol.Request,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) error {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil
	}
	var toolBodies []json.RawMessage
	if err := decodeWireValue(raw, &toolBodies, policy); err != nil {
		return err
	}
	for _, toolBody := range toolBodies {
		tool, err := decodeAnthropicTool(toolBody, policy, diagnostics)
		if err != nil {
			return err
		}
		request.Tools = append(request.Tools, tool)
	}
	return nil
}

func decodeAnthropicTool(toolBody json.RawMessage, policy llmprotocol.Policy, diagnostics *llmprotocol.Diagnostics) (llmprotocol.Tool, error) {
	var discriminator struct {
		Type string `json:"type"`
	}
	if err := wirejson.Unmarshal(toolBody, &discriminator); err != nil {
		return llmprotocol.Tool{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool", "Anthropic tool is invalid", err)
	}
	if discriminator.Type != "" && discriminator.Type != "custom" {
		return decodeAnthropicServerTool(toolBody, discriminator.Type)
	}
	var toolWire anthropicToolWire
	if err := decodeWireValue(toolBody, &toolWire, policy); err != nil {
		return llmprotocol.Tool{}, err
	}
	deferred, err := decodeAnthropicDeferLoading(toolWire.DeferLoading)
	if err != nil {
		return llmprotocol.Tool{}, err
	}
	if err := rejectUnsupportedRequestFields(map[string]json.RawMessage{
		"tools.allowed_callers":       toolWire.AllowedCallers,
		"tools.eager_input_streaming": toolWire.EagerInputStreaming,
		"tools.input_examples":        toolWire.InputExamples,
	}); err != nil {
		return llmprotocol.Tool{}, err
	}
	schema := toolWire.InputSchema
	if len(schema) == 0 {
		schema = json.RawMessage(`{"type":"object"}`)
	}
	return llmprotocol.Tool{
		Name: toolWire.Name, Description: toolWire.Description, InputSchema: schema, Strict: toolWire.Strict,
		Cache: decodeAnthropicCacheControl(toolWire.CacheControl), DeferLoading: deferred,
	}, nil
}

func decodeAnthropicToolChoice(choice *anthropicToolChoiceWire, request *llmprotocol.Request) error {
	if choice == nil {
		return nil
	}
	toolChoice, err := decodeAnthropicToolChoiceVariant(*choice)
	if err != nil {
		return err
	}
	request.ToolChoice = toolChoice
	if choice.DisableParallelToolUse != nil {
		parallel := !*choice.DisableParallelToolUse
		request.ParallelToolCalls = &parallel
	}
	return nil
}

func decodeAnthropicToolChoiceVariant(choice anthropicToolChoiceWire) (llmprotocol.ToolChoice, error) {
	switch choice.Type {
	case "auto":
		if choice.Name != "" {
			return llmprotocol.ToolChoice{}, invalidAnthropicToolChoiceVariant("name")
		}
		return llmprotocol.ToolChoice{Mode: llmprotocol.ToolChoiceAuto}, nil
	case "none":
		if choice.Name != "" {
			return llmprotocol.ToolChoice{}, invalidAnthropicToolChoiceVariant("name")
		}
		if choice.DisableParallelToolUse != nil {
			return llmprotocol.ToolChoice{}, invalidAnthropicToolChoiceVariant("disable_parallel_tool_use")
		}
		return llmprotocol.ToolChoice{Mode: llmprotocol.ToolChoiceNone}, nil
	case "any":
		if choice.Name != "" {
			return llmprotocol.ToolChoice{}, invalidAnthropicToolChoiceVariant("name")
		}
		return llmprotocol.ToolChoice{Mode: llmprotocol.ToolChoiceRequired}, nil
	case "tool":
		if choice.Name == "" {
			return llmprotocol.ToolChoice{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_choice", "Anthropic named tool choice requires a name", nil)
		}
		return llmprotocol.ToolChoice{Mode: llmprotocol.ToolChoiceNamed, Name: choice.Name}, nil
	default:
		return llmprotocol.ToolChoice{}, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_tool_choice", "Anthropic tool choice is invalid", nil)
	}
}

func invalidAnthropicToolChoiceVariant(field string) error {
	return llmprotocol.NewError(
		llmprotocol.ErrorInvalidRequest,
		"invalid_tool_choice_variant",
		"Anthropic tool choice includes a field from a different union variant: "+field,
		nil,
	)
}

func decodeAnthropicMessage(wire anthropicMessageWire, policy llmprotocol.Policy) ([]llmprotocol.Message, error) {
	role, err := canonicalRole(wire.Role)
	if err != nil || role != llmprotocol.RoleSystem && role != llmprotocol.RoleUser && role != llmprotocol.RoleAssistant {
		return nil, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_anthropic_role", "Anthropic message role must be system, user, or assistant", err)
	}
	effort := ""
	if wire.OutputConfig != nil {
		if role != llmprotocol.RoleSystem || wire.OutputConfig.Effort == "" || wire.OutputConfig.Format != nil {
			return nil, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_message_output_config", "per-message output_config requires system role and effort only", nil)
		}
		effort = wire.OutputConfig.Effort
	}
	contents, err := decodeAnthropicRequestContent(wire.Content, policy)
	if err != nil {
		return nil, err
	}
	result := make([]llmprotocol.Message, 0, 3)
	ordinary := make([]llmprotocol.Content, 0, len(contents))
	withToolResults := role == llmprotocol.RoleUser && slices.ContainsFunc(contents, func(content llmprotocol.Content) bool {
		return content.Kind == llmprotocol.ContentToolResult
	})
	flush := func() {
		if len(ordinary) == 0 {
			return
		}
		result = append(result, llmprotocol.Message{Role: role, Content: ordinary, WithToolResults: withToolResults})
		ordinary = nil
	}
	for _, content := range contents {
		if content.Kind == llmprotocol.ContentToolResult {
			flush()
			result = append(result, llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{content}})
			continue
		}
		ordinary = append(ordinary, content)
	}
	flush()
	if effort != "" {
		if len(result) == 0 {
			result = append(result, llmprotocol.Message{Role: role})
		}
		result[0].ReasoningEffort = effort
	}
	if len(result) == 0 {
		return nil, llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "empty_message", "messages must contain at least one content block", nil)
	}
	return result, nil
}

func decodeAnthropicRequestContent(raw json.RawMessage, policy llmprotocol.Policy) ([]llmprotocol.Content, error) {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, nil
	}
	if text, ok := jsonString(raw); ok {
		return []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}, nil
	}
	return decodeAnthropicContentArray(raw, policy, false, decodeAnthropicRequestContentBlock)
}

func decodeAnthropicResponseContent(raw json.RawMessage, policy llmprotocol.Policy) ([]llmprotocol.Content, error) {
	if len(raw) == 0 || bytes.Equal(bytes.TrimSpace(raw), []byte("null")) {
		return nil, nil
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"invalid_response_content",
			"Anthropic response content must be an array",
			nil,
		)
	}
	return decodeAnthropicContentArray(raw, policy, true, decodeAnthropicResponseContentBlock)
}
