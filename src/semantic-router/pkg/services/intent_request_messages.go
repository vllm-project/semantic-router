package services

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/imageurl"
)

const (
	maxIntentMetadataEntries    = 32
	maxIntentMetadataKeyBytes   = 128
	maxIntentMetadataValueBytes = 1024
)

type IntentMessage struct {
	Role             string            `json:"role"`
	Name             string            `json:"name,omitempty"`
	Content          json.RawMessage   `json:"content"`
	ToolCalls        []json.RawMessage `json:"tool_calls,omitempty"`
	ToolCallID       string            `json:"tool_call_id,omitempty"`
	FunctionCall     json.RawMessage   `json:"function_call,omitempty"`
	Refusal          json.RawMessage   `json:"refusal,omitempty"`
	ReasoningContent json.RawMessage   `json:"reasoning_content,omitempty"`
}

type intentSignalInput struct {
	semanticRequest   *llmprotocol.Request
	evaluationText    string
	contextText       string
	currentUserText   string
	priorUserMessages []string
	nonUserMessages   []string
	hasAssistantReply bool
	imageURL          string
	conversationFacts classification.ConversationFacts
	requestFacts      classification.RequestFacts
}

type intentConversationHistory struct {
	currentUserMessage  string
	currentUserRawText  string
	currentUserImageURL string
	priorUserMessages   []string
	nonUserMessages     []string
	hasAssistantReply   bool
	conversationFacts   classification.ConversationFacts
	inputModality       classification.InputModalityFacts
	routingInput        routinginput.Outcome
	// turns are the user and assistant messages with text, in order.
	turns []classification.ConversationTurn

	// images are every image the request carries, as intentMessageImages.
	images []string
}

// priorTurns are the turns before the current (last) user turn.
func (h intentConversationHistory) priorTurns() []classification.ConversationTurn {
	for index := len(h.turns) - 1; index >= 0; index-- {
		if h.turns[index].Role == "user" {
			return append([]classification.ConversationTurn(nil), h.turns[:index]...)
		}
	}
	return append([]classification.ConversationTurn(nil), h.turns...)
}

type intentMessageImageURL struct {
	URL string `json:"url"`
}

// UnmarshalJSON accepts both the Chat Completions object form {"url": "..."} and
// the Responses API bare-string form, so a string-valued image_url part cannot
// fail the whole content-parts unmarshal (which would drop text extraction).
func (u *intentMessageImageURL) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		u.URL = s
		return nil
	}
	// Best-effort: an unknown shape (number/array/bool) yields no image rather
	// than failing the whole content-parts unmarshal and dropping sibling text.
	type plain intentMessageImageURL
	var p plain
	if err := json.Unmarshal(data, &p); err == nil {
		*u = intentMessageImageURL(p)
	}
	return nil
}

type intentMessageContentPart struct {
	Type     string                 `json:"type"`
	Text     string                 `json:"text"`
	ImageURL *intentMessageImageURL `json:"image_url,omitempty"`
}

// resolveSignalInput resolves the request as sent, ignoring routing_input and
// who wrote its user messages.
func (req IntentRequest) resolveSignalInput() (intentSignalInput, error) {
	return req.resolveSignalInputWith(nil, nil)
}

// resolveSignalInputWith applies routing_input through selector, and reads
// past what the harness of the preview's agent wrote, exactly as the data
// plane does, so a preview scores the same text as live routing. It gives the
// agent signal the preview's agent.
func (req IntentRequest) resolveSignalInputWith(selector *routinginput.Selector, writerOf MessageWriter) (intentSignalInput, error) {
	agent, err := req.previewAgentFacts()
	if err != nil {
		return intentSignalInput{}, err
	}
	input, err := req.resolveRequestSignalInput(selector.Walk(intentUserTexts(req.Messages, agent, writerOf)...))
	if err != nil {
		return input, err
	}
	input.requestFacts.Agent = agent
	return input, nil
}

// maxPreviewAgentBytes bounds a preview agent's type and request class, as
// the data plane bounds the headers that carry them.
const maxPreviewAgentBytes = 128

// previewAgentFacts are the preview's agent facts, checked against what the
// agent signal can name.
func (req IntentRequest) previewAgentFacts() (classification.AgentFacts, error) {
	if req.PreviewContext == nil || req.PreviewContext.Agent == nil {
		return classification.AgentFacts{}, nil
	}
	agent := *req.PreviewContext.Agent
	invalid := func(field string, allowed []string) error {
		return fmt.Errorf("%w: preview_context.agent.%s must be one of %s", ErrInvalidRequestFacts, field, strings.Join(allowed, ", "))
	}
	if agent.Harness != "" && !slices.Contains(config.SupportedAgentHarnesses(), agent.Harness) {
		return classification.AgentFacts{}, invalid("harness", config.SupportedAgentHarnesses())
	}
	if agent.Role != "" && !slices.Contains(config.SupportedAgentRoles(), agent.Role) {
		return classification.AgentFacts{}, invalid("role", config.SupportedAgentRoles())
	}
	if agent.RequestClass != "" && !slices.Contains(config.SupportedAgentRequestClasses(), agent.RequestClass) {
		return classification.AgentFacts{}, invalid("request_class", config.SupportedAgentRequestClasses())
	}
	if len(agent.Type) > maxPreviewAgentBytes || strings.TrimSpace(agent.Type) != agent.Type || strings.ContainsAny(agent.Type, "\r\n\x00") {
		return classification.AgentFacts{}, fmt.Errorf("%w: preview_context.agent.type must be trimmed, at most %d bytes, without control separators",
			ErrInvalidRequestFacts, maxPreviewAgentBytes)
	}
	return classification.AgentFacts{Harness: agent.Harness, Role: agent.Role, Type: agent.Type, RequestClass: agent.RequestClass}, nil
}

func (req IntentRequest) resolveRequestSignalInput(routing *routinginput.Walk) (intentSignalInput, error) {
	if req.PreviewContext != nil {
		for _, identity := range []string{req.PreviewContext.SessionID, req.PreviewContext.ConversationID} {
			if len(identity) > 1024 || strings.ContainsAny(identity, "\r\n\x00") {
				return intentSignalInput{}, fmt.Errorf("%w: preview identity must be at most 1024 bytes without control separators", ErrInvalidRequestFacts)
			}
		}
	}
	if err := validateIntentMetadata(req.Metadata); err != nil {
		return intentSignalInput{}, err
	}
	rawText := req.Text
	text := strings.TrimSpace(rawText)

	toolDefinitionCount := len(req.Tools) + len(req.Functions)
	toolChoiceFacts := classification.ResolveOpenAIToolChoiceFacts(req.ToolChoice, req.FunctionCall)
	if input, ok := resolveIntentSignalInputFromMessages(req.Messages, toolDefinitionCount, routing); ok {
		input.conversationFacts.ToolChoiceRequired = toolChoiceFacts.Required
		input.conversationFacts.ToolChoiceNone = toolChoiceFacts.None
		useTopLevelTextFallback := rawText != "" && strings.TrimSpace(input.evaluationText) == ""
		input = applyTopLevelTextFallback(input, rawText)
		contextEstimate, err := estimateIntentRequestContext(
			req,
			fallbackText(rawText, useTopLevelTextFallback),
		)
		if err != nil {
			return intentSignalInput{}, err
		}
		messageFacts := input.requestFacts
		input.requestFacts = requestFactsForIntent(
			req.Metadata,
			contextEstimate,
		)
		input.requestFacts.InputModality = messageFacts.InputModality
		input.requestFacts.RoutingInput = messageFacts.RoutingInput
		input.requestFacts.Turns, input.requestFacts.Images = messageFacts.Turns, messageFacts.Images
		if useTopLevelTextFallback && text != "" && input.requestFacts.InputModality.TextContentCount == 0 {
			// req.Text supplied user text the message walk could not see.
			// Promoted system/assistant text must not count: it is not user
			// input, and counting it would diverge from the data-plane path.
			input.requestFacts.InputModality.TextContentCount = 1
		}
		input.semanticRequest = req.neutralSelectionRequest(fallbackText(rawText, useTopLevelTextFallback))
		// invalid_tool_call is computed from the same neutral request the
		// data plane reads, so a preview matches live routing.
		input.conversationFacts.InvalidToolCalls = classification.InvalidRecentToolCalls(input.semanticRequest)
		return input, nil
	}

	if rawText == "" && len(req.Metadata) == 0 {
		return intentSignalInput{}, ErrEmptyText
	}

	contextEstimate, err := estimateIntentRequestContext(
		req,
		rawText,
	)
	if err != nil {
		return intentSignalInput{}, err
	}

	fallbackInput := intentSignalInput{
		evaluationText:  text,
		contextText:     text,
		currentUserText: rawText,
		conversationFacts: classification.ConversationFacts{
			UserMessageCount:    1,
			ToolDefinitionCount: toolDefinitionCount,
			ToolChoiceRequired:  toolChoiceFacts.Required,
			ToolChoiceNone:      toolChoiceFacts.None,
			LastMessageRole:     "user",
		},
		requestFacts: requestFactsForIntent(req.Metadata, contextEstimate),
	}
	if text != "" {
		fallbackInput.requestFacts.InputModality.TextContentCount = 1
	}
	fallbackInput.semanticRequest = req.neutralSelectionRequest(rawText)
	return fallbackInput, nil
}

func fallbackText(text string, enabled bool) string {
	if !enabled {
		return ""
	}
	return text
}

func requestFactsForIntent(
	metadata map[string]string,
	estimate classification.RequestContextEstimate,
) classification.RequestFacts {
	return classification.RequestFacts{
		Metadata:               cloneIntentMetadata(metadata),
		ContextTokenFloor:      estimate.TokenFloor,
		ContextEquivalentBytes: estimate.EquivalentBytes,
		ContextReserveTokens:   estimate.ReserveTokens,
	}
}

// estimateIntentRequestContext serializes only the prompt-bearing subset of
// the eval/classify request and delegates to the exact same OpenAI envelope
// estimator used by ExtProc. json.RawMessage preserves structured numbers
// lexically; no request content is logged or retained after this call.
func estimateIntentRequestContext(
	req IntentRequest,
	additionalUserText string,
) (classification.RequestContextEstimate, error) {
	envelope, err := intentRequestEnvelope(req, additionalUserText)
	if err != nil {
		return classification.RequestContextEstimate{}, err
	}

	return classification.EstimateOpenAIRequestContext(envelope), nil
}

// neutralSelectionRequest uses the production wire decoder for strict Preview
// facts. Legacy signal extraction remains tolerant; an unsupported envelope
// yields unknown selection facts and therefore fails only opt-in strict selection.
func (req IntentRequest) neutralSelectionRequest(additionalUserText string) *llmprotocol.Request {
	envelope, err := intentRequestEnvelope(req, additionalUserText)
	if err != nil {
		return nil
	}
	policy := llmprotocol.DefaultPolicy()
	policy.SourcePreservation = llmprotocol.SourceDisabled
	request, _, _, err := (protocolcodec.OpenAIChatCodec{}).DecodeRequest(envelope, policy)
	if err != nil {
		return nil
	}
	return &request
}

func intentRequestEnvelope(req IntentRequest, additionalUserText string) ([]byte, error) {
	estimateMessages := append([]IntentMessage(nil), req.Messages...)
	if additionalUserText != "" {
		content, err := json.Marshal(additionalUserText)
		if err != nil {
			return nil, err
		}
		estimateMessages = append(estimateMessages, IntentMessage{
			Role:    "user",
			Content: content,
		})
	}

	envelope, err := json.Marshal(struct {
		Messages            []IntentMessage   `json:"messages"`
		Tools               []json.RawMessage `json:"tools,omitempty"`
		Functions           []json.RawMessage `json:"functions,omitempty"`
		ToolChoice          json.RawMessage   `json:"tool_choice,omitempty"`
		FunctionCall        json.RawMessage   `json:"function_call,omitempty"`
		ResponseFormat      json.RawMessage   `json:"response_format,omitempty"`
		MaxTokens           json.RawMessage   `json:"max_tokens,omitempty"`
		MaxCompletionTokens json.RawMessage   `json:"max_completion_tokens,omitempty"`
	}{
		Messages:            estimateMessages,
		Tools:               req.Tools,
		Functions:           req.Functions,
		ToolChoice:          req.ToolChoice,
		FunctionCall:        req.FunctionCall,
		ResponseFormat:      req.ResponseFormat,
		MaxTokens:           req.MaxTokens,
		MaxCompletionTokens: req.MaxCompletionTokens,
	})
	if err != nil {
		return nil, fmt.Errorf(
			"estimate intent request context: %w",
			err,
		)
	}
	return envelope, nil
}

// applyTopLevelTextFallback fills empty text slots from req.Text when the
// messages path was accepted solely because it carries an image, so image safety
// cannot toggle whether the caller-supplied text is scored.
func applyTopLevelTextFallback(input intentSignalInput, rawText string) intentSignalInput {
	text := strings.TrimSpace(rawText)
	if rawText == "" || strings.TrimSpace(input.evaluationText) != "" {
		return input
	}
	input.evaluationText = text
	if strings.TrimSpace(input.contextText) == "" {
		input.contextText = text
	}
	if input.currentUserText == "" {
		input.currentUserText = rawText
	}
	return input
}

func resolveIntentSignalInputFromMessages(messages []IntentMessage, toolDefinitionCount int, routing *routinginput.Walk) (intentSignalInput, bool) {
	if len(messages) == 0 {
		return intentSignalInput{}, false
	}

	history := extractIntentConversationHistory(messages, toolDefinitionCount, routing)
	input := intentSignalInput{
		evaluationText:    history.currentUserMessage,
		contextText:       strings.Join(history.nonUserMessages, " "),
		currentUserText:   history.currentUserRawText,
		priorUserMessages: append([]string(nil), history.priorUserMessages...),
		nonUserMessages:   append([]string(nil), history.nonUserMessages...),
		hasAssistantReply: history.hasAssistantReply,
		imageURL:          history.currentUserImageURL,
		conversationFacts: history.conversationFacts,
		requestFacts:      classification.RequestFacts{InputModality: history.inputModality, RoutingInput: history.routingInput, Turns: history.priorTurns()},
	}
	input.requestFacts.Images = history.images

	// Promote system/assistant text only with no user text AND no image; the
	// image guard stops an image-only turn from promoting assistant text, leaving
	// the slot empty for the caller's req.Text fallback.
	if input.evaluationText == "" && input.imageURL == "" && len(history.nonUserMessages) > 0 {
		input.evaluationText = strings.Join(history.nonUserMessages, " ")
		input.contextText = input.evaluationText
	}

	if history.currentUserMessage != "" && len(history.nonUserMessages) > 0 {
		allMessages := make([]string, 0, len(history.nonUserMessages)+1)
		allMessages = append(allMessages, history.nonUserMessages...)
		allMessages = append(allMessages, history.currentUserMessage)
		input.contextText = strings.Join(allMessages, " ")
	} else if history.currentUserMessage != "" {
		input.contextText = history.currentUserMessage
	}

	// An image-only user turn (no accompanying text) is still a valid input for
	// image-modality signals, so accept the message path when an image is present
	// even if there is no evaluation text to score.
	return input,
		strings.TrimSpace(input.evaluationText) != "" ||
			input.currentUserText != "" ||
			input.imageURL != "" ||
			hasIntentConversationFacts(input.conversationFacts)
}

func hasIntentConversationFacts(facts classification.ConversationFacts) bool {
	return facts.UserMessageCount > 0 ||
		facts.AssistantMessageCount > 0 ||
		facts.SystemMessageCount > 0 ||
		facts.ToolMessageCount > 0 ||
		facts.ToolDefinitionCount > 0 ||
		facts.ToolChoiceRequired ||
		facts.ToolChoiceNone ||
		facts.AssistantToolCallCount > 0 ||
		facts.ToolResultCount > 0 ||
		facts.HasDeveloperMessage
}

func extractIntentConversationHistory(messages []IntentMessage, toolDefinitionCount int, routing *routinginput.Walk) intentConversationHistory {
	history := intentConversationHistory{
		conversationFacts: classification.ConversationFacts{
			ToolDefinitionCount: toolDefinitionCount,
		},
	}
	previousWasToolResult := false
	previousTurnRole := ""
	toolFailures := intentToolFailures{calls: map[string]*llmprotocol.ToolCall{}}

	for index, msg := range messages {
		images := intentMessageImages(msg.Content)
		history.images = append(history.images, images...)
		role := strings.ToLower(strings.TrimSpace(msg.Role))
		history.conversationFacts.TurnImages += len(images)
		if role == "assistant" {
			history.conversationFacts.TurnImages = 0
		}
		rawText := extractIntentMessageRawText(msg.Content)
		if role == "user" {
			routed, skipped := routing.UserMessage(index, rawText, intentMessageTextOnly(msg.Content))
			if skipped {
				toolFailures.outcomes.User(rawText, true)
				continue
			}
			rawText = routed
		}
		text := strings.TrimSpace(rawText)
		if role == "user" {
			if rawText != "" {
				history.currentUserRawText = rawText
			}
			counts := countIntentMessageModalities(msg.Content)
			history.inputModality.ImageContentCount += counts.ImageContentCount
			history.inputModality.AudioContentCount += counts.AudioContentCount
			history.inputModality.VideoContentCount += counts.VideoContentCount
			history.inputModality.FileContentCount += counts.FileContentCount
			if text != "" {
				history.inputModality.TextContentCount++
			}
		}
		if role == "assistant" {
			observeIntentLastToolCalls(&history.conversationFacts, previousTurnRole != "assistant" || previousWasToolResult, msg.ToolCalls)
		}
		if role != "system" && role != "developer" {
			previousTurnRole = role
		}
		previousWasToolResult = observeIntentConversationMessage(
			&history.conversationFacts,
			role,
			len(msg.ToolCalls),
			msg.ToolCallID,
			previousWasToolResult,
		)
		toolFailures.observe(role, msg, rawText)
		if text != "" && (role == "user" || role == "assistant") {
			history.turns = append(history.turns, classification.ConversationTurn{Role: role, Text: text})
		}
		if recordIntentUserMessage(&history, role, text, msg.Content) {
			continue
		}
		recordIntentNonUserMessage(&history, role, text)
	}
	history.routingInput = routing.Outcome()
	history.conversationFacts.FailedToolResults = toolFailures.count.Failed
	history.conversationFacts.TurnOutcome = toolFailures.outcomes.Outcome()

	return history
}

// observeIntentLastToolCalls keeps the calls of the latest assistant turn, as
// live routing does: consecutive assistant messages are one turn, and a turn
// keeps each call's name and raw arguments.
func observeIntentLastToolCalls(facts *classification.ConversationFacts, newTurn bool, toolCalls []json.RawMessage) {
	if newTurn {
		facts.LastAssistantToolNames, facts.LastAssistantToolArgs = nil, nil
	}
	for _, raw := range toolCalls {
		if call := intentToolCall(raw); call != nil && call.Name != "" {
			facts.LastAssistantToolNames = append(facts.LastAssistantToolNames, call.Name)
			facts.LastAssistantToolArgs = append(facts.LastAssistantToolArgs, call.Arguments)
		}
	}
}

// intentToolCall reads a Chat Completions tool call, or nil when it is
// malformed. A custom call, such as Codex's apply_patch, nests its name and
// free-form input under "custom".
func intentToolCall(raw json.RawMessage) *llmprotocol.ToolCall {
	var wire struct {
		ID       string `json:"id"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
		Custom *struct {
			Name  string `json:"name"`
			Input string `json:"input"`
		} `json:"custom"`
	}
	if json.Unmarshal(raw, &wire) != nil {
		return nil
	}
	if wire.Custom != nil {
		return &llmprotocol.ToolCall{
			Kind: llmprotocol.ToolKindCustom, ID: wire.ID, Name: wire.Custom.Name, Arguments: wire.Custom.Input,
		}
	}
	return &llmprotocol.ToolCall{ID: wire.ID, Name: wire.Function.Name, Arguments: wire.Function.Arguments}
}

// intentToolFailures counts failed tool results, and reads the turn's
// outcome, as live routing does in a Chat Completions request: a user message
// starts a new turn, and a tool message is read with the call it answers.
type intentToolFailures struct {
	count    classification.ToolFailureCount
	outcomes classification.TurnOutcomeScan
	calls    map[string]*llmprotocol.ToolCall
}

func (f *intentToolFailures) observe(role string, msg IntentMessage, text string) {
	switch role {
	case "user":
		f.count = classification.ToolFailureCount{}
		f.outcomes.User(text, false)
	case "assistant":
		f.outcomes.Assistant()
		for _, raw := range msg.ToolCalls {
			if call := intentToolCall(raw); call != nil {
				f.calls[call.ID] = call
			}
		}
	case "tool":
		f.count.Observe(classification.ToolResultStatusOf(llmprotocol.OpenAIChatV1, f.calls[msg.ToolCallID], nil, text))
		f.outcomes.ToolResult(text)
	}
}

// intentUserTexts lists the user messages of agent's conversation as
// routing_input reads them; without writerOf the user wrote them all.
func intentUserTexts(messages []IntentMessage, agent classification.AgentFacts, writerOf MessageWriter) []routinginput.UserText {
	var texts []routinginput.UserText
	for index, msg := range messages {
		if strings.ToLower(strings.TrimSpace(msg.Role)) != "user" {
			continue
		}
		text := routinginput.UserText{Index: index, Text: extractIntentMessageRawText(msg.Content), TextOnly: intentMessageTextOnly(msg.Content)}
		if writerOf != nil {
			message := llmprotocol.Message{Role: llmprotocol.RoleUser}
			for _, part := range intentMessageRawTexts(msg.Content) {
				message.Content = append(message.Content, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: part})
			}
			text.Writer = writerOf(message, agent)
		}
		texts = append(texts, text)
	}
	return texts
}

// intentMessageTextOnly reports whether message content is nothing but text,
// the only kind of message routing_input may skip.
func intentMessageTextOnly(raw json.RawMessage) bool {
	raw = bytesTrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return true
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return true
	}
	var parts []intentMessageContentPart
	if json.Unmarshal(raw, &parts) != nil {
		var part intentMessageContentPart
		if json.Unmarshal(raw, &part) != nil {
			return false
		}
		parts = []intentMessageContentPart{part}
	}
	for _, part := range parts {
		switch strings.ToLower(strings.TrimSpace(part.Type)) {
		case "", "text", "input_text":
		default:
			return false
		}
	}
	return true
}

func observeIntentConversationMessage(
	facts *classification.ConversationFacts,
	role string,
	toolCallCount int,
	toolCallID string,
	previousWasToolResult bool,
) bool {
	facts.LastMessageRole = role
	facts.LastMessageToolResult = false
	facts.LastMessageFlowToolResult = false
	facts.LastAssistantToolCall = false
	facts.LastUserAfterToolResult = false
	switch role {
	case "user":
		facts.UserMessageCount++
		facts.LastUserAfterToolResult = previousWasToolResult
	case "assistant":
		facts.AssistantMessageCount++
		facts.AssistantToolCallCount += toolCallCount
		facts.LastAssistantToolCall = toolCallCount > 0
	case "system":
		facts.SystemMessageCount++
	case "developer":
		facts.HasDeveloperMessage = true
	case "tool":
		facts.ToolMessageCount++
		facts.ToolResultCount++
		facts.LastMessageToolResult = true
		facts.LastMessageFlowToolResult = looper.IsWorkflowToolCallID(toolCallID)
	}
	return facts.LastMessageToolResult
}

func recordIntentUserMessage(
	history *intentConversationHistory,
	role string,
	text string,
	content json.RawMessage,
) bool {
	if role != "user" {
		return false
	}
	imageURL := extractIntentMessageImageURL(content)
	if text == "" && imageURL == "" {
		return true
	}
	// An image-only turn attaches its image without clobbering the most recent
	// user text, which stays the best text to score.
	if text == "" {
		history.currentUserImageURL = imageURL
		return true
	}
	if history.currentUserMessage != "" {
		history.priorUserMessages = append(history.priorUserMessages, history.currentUserMessage)
	}
	history.currentUserMessage = text
	history.currentUserImageURL = imageURL
	return true
}

func recordIntentNonUserMessage(history *intentConversationHistory, role, text string) {
	if text == "" || (role != "system" && role != "developer" && role != "assistant") {
		return
	}
	history.nonUserMessages = append(history.nonUserMessages, text)
	history.hasAssistantReply = history.hasAssistantReply || role == "assistant"
}

// extractIntentMessageImageURL returns the first safe inline base64 image data
// URI (canonicalized) from a message's content parts. Only data URIs are
// accepted; HTTP(S) URLs are rejected to prevent SSRF. This shares the same
// imageurl gate as the ExtProc request path but is not a full behavioral mirror
// of it (e.g. the ExtProc path fills the first safe image once across all user
// turns, whereas this HTTP path resolves per turn).
func extractIntentMessageImageURL(raw json.RawMessage) string {
	raw = bytesTrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return ""
	}

	var parts []intentMessageContentPart
	if err := json.Unmarshal(raw, &parts); err == nil {
		return firstSafeImageURL(parts)
	}

	var part intentMessageContentPart
	if err := json.Unmarshal(raw, &part); err == nil {
		return firstSafeImageURL([]intentMessageContentPart{part})
	}

	return ""
}

func firstSafeImageURL(parts []intentMessageContentPart) string {
	for _, part := range parts {
		if part.ImageURL == nil {
			continue
		}
		// Return the canonical form (lowercased scheme/MIME/";base64," marker,
		// payload preserved) rather than the raw URI. The classifier backend that
		// ultimately consumes this scans for ";base64," case-sensitively, so an
		// accepted uppercase-scheme data URI would otherwise yield no image signal
		// on the classify/eval path even though the gate admitted it.
		if canonical, ok := imageurl.CanonicalDataURL(strings.TrimSpace(part.ImageURL.URL)); ok {
			return canonical
		}
	}
	return ""
}

// intentMessageImages are a message's image parts as canonical base64 data
// URLs, an empty entry for one that is not inline, which is never fetched,
// so a rule that reads images is unknown rather than asked about the rest.
func intentMessageImages(raw json.RawMessage) []string {
	var parts []intentMessageContentPart
	if json.Unmarshal(bytesTrimSpace(raw), &parts) != nil {
		var part intentMessageContentPart
		if json.Unmarshal(bytesTrimSpace(raw), &part) != nil {
			return nil
		}
		parts = []intentMessageContentPart{part}
	}
	var images []string
	for _, part := range parts {
		if modality, _ := config.InputModalityForContentPartType(part.Type); modality != config.InputModalityImage {
			continue
		}
		image := ""
		if part.ImageURL != nil {
			image, _ = imageurl.CanonicalDataURL(strings.TrimSpace(part.ImageURL.URL))
		}
		images = append(images, image)
	}
	return images
}

// countIntentMessageModalities counts image, audio, video, and file content
// parts in a message using the shared part-type table in
// config.InputModalityForContentPartType. Text presence is tracked by the
// caller from extracted text so plain string content counts too;
// TextContentCount is never set here.
func countIntentMessageModalities(raw json.RawMessage) classification.InputModalityFacts {
	var counts classification.InputModalityFacts
	raw = bytesTrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return counts
	}
	var parts []intentMessageContentPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		var part intentMessageContentPart
		if err := json.Unmarshal(raw, &part); err != nil {
			return counts
		}
		parts = []intentMessageContentPart{part}
	}
	for _, part := range parts {
		modality, _ := config.InputModalityForContentPartType(part.Type)
		switch modality {
		case config.InputModalityImage:
			counts.ImageContentCount++
		case config.InputModalityAudio:
			counts.AudioContentCount++
		case config.InputModalityVideo:
			counts.VideoContentCount++
		case config.InputModalityFile:
			counts.FileContentCount++
		}
	}
	return counts
}

func extractIntentMessageRawText(raw json.RawMessage) string {
	return strings.Join(intentMessageRawTexts(raw), " ")
}

// intentMessageRawTexts are the texts of a message's content, part by part.
func intentMessageRawTexts(raw json.RawMessage) []string {
	raw = bytesTrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return nil
	}

	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		return []string{text}
	}

	var parts []intentMessageContentPart
	if err := json.Unmarshal(raw, &parts); err == nil {
		return intentMessageTextParts(parts)
	}

	var part intentMessageContentPart
	if err := json.Unmarshal(raw, &part); err == nil {
		return intentMessageTextParts([]intentMessageContentPart{part})
	}

	return nil
}

func intentMessageTextParts(parts []intentMessageContentPart) []string {
	textParts := make([]string, 0, len(parts))
	for _, part := range parts {
		partType := strings.ToLower(strings.TrimSpace(part.Type))
		if partType != "" && partType != "text" && partType != "input_text" {
			continue
		}
		if part.Text != "" {
			textParts = append(textParts, part.Text)
		}
	}
	return textParts
}

func validateIntentMetadata(metadata map[string]string) error {
	if len(metadata) > maxIntentMetadataEntries {
		return fmt.Errorf(
			"%w: metadata cannot contain more than %d entries",
			ErrInvalidRequestFacts,
			maxIntentMetadataEntries,
		)
	}
	for key, value := range metadata {
		if len(key) == 0 || len(key) > maxIntentMetadataKeyBytes {
			return fmt.Errorf(
				"%w: metadata key length must be between 1 and %d bytes",
				ErrInvalidRequestFacts,
				maxIntentMetadataKeyBytes,
			)
		}
		if len(value) > maxIntentMetadataValueBytes {
			return fmt.Errorf(
				"%w: metadata value for key %q exceeds %d bytes",
				ErrInvalidRequestFacts,
				key,
				maxIntentMetadataValueBytes,
			)
		}
	}
	return nil
}

func cloneIntentMetadata(metadata map[string]string) map[string]string {
	if len(metadata) == 0 {
		return nil
	}
	cloned := make(map[string]string, len(metadata))
	for key, value := range metadata {
		cloned[key] = value
	}
	return cloned
}

func bytesTrimSpace(raw []byte) []byte {
	start := 0
	for start < len(raw) && (raw[start] == ' ' || raw[start] == '\n' || raw[start] == '\t' || raw[start] == '\r') {
		start++
	}
	end := len(raw)
	for end > start && (raw[end-1] == ' ' || raw[end-1] == '\n' || raw[end-1] == '\t' || raw[end-1] == '\r') {
		end--
	}
	return raw[start:end]
}
