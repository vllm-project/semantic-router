package llmprotocol

import (
	"fmt"
	"strings"
)

type Capability uint64

const (
	CapabilityText Capability = 1 << iota
	CapabilityImageInput
	CapabilityImageOutput
	CapabilityAudioInput
	CapabilityAudioOutput
	CapabilityVideoInput
	CapabilityVideoOutput
	CapabilityFileInput
	CapabilityFileOutput
	CapabilityTools
	CapabilityParallelTools
	CapabilityReasoning
	CapabilityStructuredJSON
	CapabilityStrictJSONSchema
	CapabilityStrictToolSchema
	CapabilityStreaming
	CapabilityCacheAccounting
	CapabilityReasoningAccounting
	CapabilityAuthoritativeUsage
	CapabilityMultipleCandidates
	CapabilityCacheDirectives
	CapabilityReasoningDisable
	CapabilityReasoningEffort
	CapabilityReasoningBudget
	CapabilitySamplingTopK
	CapabilitySamplingSeed
	CapabilitySamplingPenalties
	CapabilityStopSequences
	CapabilityRequestMetadata
	CapabilityRequestStorage
	CapabilityAutomaticStorage
	CapabilityConversationState
	CapabilityReasoningAdaptive
	CapabilityReasoningSignature
	CapabilityReasoningDisplay
	// CapabilityMatchedStopSequence is response fidelity, distinct from the
	// request-side ability to send stop sequences. Only a wire contract that
	// exposes the exact sequence which ended generation can preserve it.
	CapabilityMatchedStopSequence
	// CapabilityImageGeneration covers the hosted image-generation operation,
	// including its request options, output item, and progress events. It is not
	// interchangeable with generic image input or output support.
	CapabilityImageGeneration
	CapabilitySamplingMinP
	CapabilityRepetitionPenalty
	CapabilityCacheIsolation
	// CapabilityCustomTools covers free-form custom tools and their calls, which
	// a JSON Schema function tool cannot represent.
	CapabilityCustomTools
	CapabilityTextVerbosity
	CapabilityReasoningContinuity
	CapabilitySamplingLogitBias
	// CapabilityDeveloperRole is a backend reading a developer message as an
	// instruction, the way OpenAI reads it. Models only declare it
	// unsupported; no request requires it.
	CapabilityDeveloperRole
	// CapabilityServerTools covers tools the provider runs or defines itself
	// and the blocks they leave in a reply, such as Anthropic's web search.
	CapabilityServerTools
	// CapabilitySpeechGeneration covers the Speech API text-to-speech
	// operation (POST /v1/audio/speech). It is not interchangeable with
	// audio input or audio output.
	CapabilitySpeechGeneration
	// CapabilityEmbeddings covers the Embeddings API operation
	// (POST /v1/embeddings). A model that has it returns vectors, not text.
	// It is a wire capability only: a model serves embeddings by its
	// api_format, so it is not a task capability models declare.
	CapabilityEmbeddings
	// The rest are optional fields of a Chat request, which backends only
	// declare unsupported. No request requires them.
	CapabilityEndUserID
	CapabilityParticipantNames
	CapabilityPromptCacheKey
	CapabilityPromptCacheRetention
	CapabilityChatTemplateKwargs
)

// CapabilitySet is an immutable value bitset.
type CapabilitySet struct{ bits Capability }

func Capabilities(values ...Capability) CapabilitySet {
	var bits Capability
	for _, value := range values {
		bits |= value
	}
	return CapabilitySet{bits: bits}
}

func (set CapabilitySet) Supports(value Capability) bool { return set.bits&value == value }
func (set CapabilitySet) Contains(required CapabilitySet) bool {
	return set.bits&required.bits == required.bits
}

func (set CapabilitySet) Intersect(other CapabilitySet) CapabilitySet {
	return CapabilitySet{bits: set.bits & other.bits}
}
func (set CapabilitySet) Empty() bool { return set.bits == 0 }

// taskCapabilityMask is the subset of capabilities that describe model
// task/modality behavior (content in/out and hosted generation). Text is
// assumed for every model and transport/accounting fidelity
// (tools/streaming/reasoning/caching) is protocol concern rather than a task
// modality, so model capability declarations are compared against this mask.
var taskCapabilityMask = CapabilityImageInput | CapabilityImageOutput | CapabilityImageGeneration |
	CapabilityAudioInput | CapabilityAudioOutput | CapabilitySpeechGeneration |
	CapabilityVideoInput | CapabilityVideoOutput |
	CapabilityFileInput | CapabilityFileOutput

// TaskCapabilities returns the task/modality subset of a capability set,
// dropping transport and accounting fidelity. Used to compare model capability
// declarations against request requirements.
func (set CapabilitySet) TaskCapabilities() CapabilitySet {
	return CapabilitySet{bits: set.bits & taskCapabilityMask}
}

func (set CapabilitySet) Names() []string {
	known := []struct {
		capability Capability
		name       string
	}{
		{CapabilityText, "text"},
		{CapabilityImageInput, "image_input"},
		{CapabilityImageOutput, "image_output"},
		{CapabilityAudioInput, "audio_input"},
		{CapabilityAudioOutput, "audio_output"},
		{CapabilityVideoInput, "video_input"},
		{CapabilityVideoOutput, "video_output"},
		{CapabilityFileInput, "file_input"},
		{CapabilityFileOutput, "file_output"},
		{CapabilityTools, "tools"},
		{CapabilityParallelTools, "parallel_tools"},
		{CapabilityReasoning, "reasoning"},
		{CapabilityStructuredJSON, "structured_json"},
		{CapabilityStrictJSONSchema, "strict_json_schema"},
		{CapabilityStrictToolSchema, "strict_tool_schema"},
		{CapabilityStreaming, "streaming"},
		{CapabilityCacheAccounting, "cache_accounting"},
		{CapabilityReasoningAccounting, "reasoning_accounting"},
		{CapabilityAuthoritativeUsage, "authoritative_usage"},
		{CapabilityMultipleCandidates, "multiple_candidates"},
		{CapabilityCacheDirectives, "cache_directives"},
		{CapabilityReasoningDisable, "reasoning_disable"},
		{CapabilityReasoningEffort, "reasoning_effort"},
		{CapabilityReasoningBudget, "reasoning_budget"},
		{CapabilitySamplingTopK, "sampling_top_k"},
		{CapabilitySamplingMinP, "sampling_min_p"},
		{CapabilitySamplingLogitBias, "sampling_logit_bias"},
		{CapabilityRepetitionPenalty, "repetition_penalty"},
		{CapabilityCacheIsolation, "cache_isolation"},
		{CapabilitySamplingSeed, "sampling_seed"},
		{CapabilitySamplingPenalties, "sampling_penalties"},
		{CapabilityStopSequences, "stop_sequences"},
		{CapabilityRequestMetadata, "request_metadata"},
		{CapabilityRequestStorage, "request_storage"},
		{CapabilityAutomaticStorage, "automatic_storage"},
		{CapabilityConversationState, "conversation_state"},
		{CapabilityReasoningAdaptive, "reasoning_adaptive"},
		{CapabilityReasoningSignature, "reasoning_signature"},
		{CapabilityReasoningDisplay, "reasoning_display"},
		{CapabilityMatchedStopSequence, "matched_stop_sequence"},
		{CapabilityImageGeneration, "image_generation"},
		{CapabilityCustomTools, "custom_tools"},
		{CapabilityTextVerbosity, "text_verbosity"},
		{CapabilityReasoningContinuity, "reasoning_continuity"},
		{CapabilityDeveloperRole, "developer_role"},
		{CapabilityServerTools, "server_tools"},
		{CapabilitySpeechGeneration, "speech_generation"},
		{CapabilityEmbeddings, "embeddings"},
		{CapabilityEndUserID, "end_user_id"},
		{CapabilityParticipantNames, "participant_names"},
		{CapabilityPromptCacheKey, "prompt_cache_key"},
		{CapabilityPromptCacheRetention, "prompt_cache_retention"},
		{CapabilityChatTemplateKwargs, "chat_template_kwargs"},
	}
	names := make([]string, 0, len(known))
	for _, item := range known {
		if set.Supports(item.capability) {
			names = append(names, item.name)
		}
	}
	return names
}

func RequiredCapabilities(request Request) CapabilitySet {
	required := requestOptionCapabilities(request)
	// An explicit tool_choice: none forbids all tools, including the hosted
	// image_generation operation, so a declared ImageGeneration must not
	// require the images capability (Xun: preserve the no-tool choice).
	if request.ImageGeneration != nil && request.ToolChoice.Mode != ToolChoiceNone ||
		request.ToolChoice.Mode == ToolChoiceImageGeneration {
		required.bits |= CapabilityImageGeneration
	}
	if request.SpeechGeneration != nil {
		required.bits |= CapabilitySpeechGeneration
	}
	if request.Embeddings != nil {
		required.bits |= CapabilityEmbeddings
	}
	required.bits |= toolCapabilities(request.Tools)
	required.bits |= instructionCapabilities(request.Instructions)
	required.bits |= messageCapabilities(request.Messages)
	return required
}

func requestOptionCapabilities(request Request) CapabilitySet {
	return CapabilitySet{bits: requestTransportCapabilities(request) |
		requestSamplingCapabilities(request) |
		requestStateCapabilities(request) |
		outputOptionCapabilities(request)}
}

func requestTransportCapabilities(request Request) Capability {
	var required Capability
	if request.Stream {
		required |= CapabilityStreaming
	}
	if len(request.Tools) > 0 || request.ToolChoice.Mode != "" && request.ToolChoice.Mode != ToolChoiceNone {
		required |= CapabilityTools
	}
	if request.ParallelToolCalls != nil && *request.ParallelToolCalls {
		required |= CapabilityParallelTools
	}
	if request.CandidateCount != nil && *request.CandidateCount > 1 {
		required |= CapabilityMultipleCandidates
	}
	return required
}

func requestSamplingCapabilities(request Request) Capability {
	var required Capability
	if request.Sampling.MinP != nil {
		required |= CapabilitySamplingMinP
	}
	if len(request.Sampling.LogitBias) > 0 {
		required |= CapabilitySamplingLogitBias
	}
	if request.Sampling.RepetitionPenalty != nil {
		required |= CapabilityRepetitionPenalty
	}
	if request.Sampling.TopK != nil {
		required |= CapabilitySamplingTopK
	}
	if request.Sampling.Seed != nil {
		required |= CapabilitySamplingSeed
	}
	if (request.Sampling.FrequencyPenalty != nil && *request.Sampling.FrequencyPenalty != 0) ||
		(request.Sampling.PresencePenalty != nil && *request.Sampling.PresencePenalty != 0) {
		required |= CapabilitySamplingPenalties
	}
	if len(request.Sampling.Stop) > 0 {
		required |= CapabilityStopSequences
	}
	return required
}

func requestStateCapabilities(request Request) Capability {
	var required Capability
	if request.CacheSalt != nil {
		required |= CapabilityCacheIsolation
	}
	if len(request.Metadata) > 0 {
		required |= CapabilityRequestMetadata
	}
	// store: false asks for nothing a backend that keeps no completions does
	// not already do.
	if request.Store != nil && *request.Store {
		required |= CapabilityRequestStorage
	}
	if request.AutoStore != nil {
		required |= CapabilityAutomaticStorage
	}
	if request.PreviousResponseID != "" || request.ConversationID != "" || request.Truncation == TruncationAuto {
		required |= CapabilityConversationState
	}
	return required
}

func outputOptionCapabilities(request Request) Capability {
	var required Capability
	if request.TextVerbosity != "" {
		required |= CapabilityTextVerbosity
	}
	if request.OutputFormat.Kind == OutputJSONObject {
		required |= CapabilityStructuredJSON
	}
	if request.OutputFormat.Kind == OutputJSONSchema {
		required |= CapabilityStrictJSONSchema
	}
	if request.ReasoningEffort != "" {
		required |= CapabilityReasoning | CapabilityReasoningEffort
	}
	if request.ReasoningBudgetTokens != nil {
		required |= CapabilityReasoning | CapabilityReasoningBudget
	}
	if request.ReasoningDisplay != "" {
		required |= CapabilityReasoning | CapabilityReasoningDisplay
	}
	if request.ReasoningMode == ReasoningModeDisabled {
		required |= CapabilityReasoningDisable
	}
	if request.ReasoningMode == ReasoningModeAdaptive || request.ReasoningMode == ReasoningModeBetweenTools {
		required |= CapabilityReasoning | CapabilityReasoningAdaptive
	}
	return required
}

func toolCapabilities(tools []Tool) Capability {
	var required Capability
	for _, tool := range tools {
		if tool.Strict != nil && *tool.Strict {
			required |= CapabilityStrictToolSchema
		}
		if tool.Cache != nil {
			required |= CapabilityCacheDirectives
		}
		if tool.Kind == ToolKindCustom {
			required |= CapabilityCustomTools
		}
		if tool.Kind == ToolKindServer {
			required |= CapabilityServerTools
		}
	}
	return required
}

func instructionCapabilities(instructions []InstructionBlock) Capability {
	var required Capability
	for _, instruction := range instructions {
		for _, block := range instruction.Content {
			required |= capabilityForRequestContent(block)
		}
	}
	return required
}

func messageCapabilities(messages []Message) Capability {
	var required Capability
	for _, message := range messages {
		for _, block := range message.Content {
			required |= capabilityForRequestContent(block)
		}
	}
	return required
}

func RequiredResponseCapabilities(response Response) CapabilitySet {
	var required CapabilitySet
	if len(response.Alternatives) > 0 {
		required.bits |= CapabilityMultipleCandidates
	}
	if response.MatchedStopSequence != "" {
		required.bits |= CapabilityMatchedStopSequence
	}
	sequences := append([][]OutputItem{response.Output}, response.Alternatives...)
	for _, sequence := range sequences {
		for _, item := range sequence {
			for _, block := range item.Content {
				required.bits |= capabilityForResponseContent(block)
			}
		}
	}
	return required
}

// RequiredEventCapabilities describes fidelity that must survive at the
// streaming boundary. Most event semantics are already closed by the stream
// encoder contract. This method records response-only fields whose presence
// has no approximation in another public wire format.
func RequiredEventCapabilities(event Event) CapabilitySet {
	var required CapabilitySet
	if event.Content != nil && event.Content.ReasoningDetail != nil {
		required.bits |= CapabilityReasoning
		if needsContinuity(event.Content.ReasoningDetail) {
			required.bits |= CapabilityReasoningContinuity
		}
	}
	// Redacted reasoning is opaque continuity state. Only a target that can
	// carry it verbatim (the reasoning-signature capability) may accept it.
	if event.Content != nil && event.Content.Kind == ContentReasoning &&
		event.Content.Reasoning == ReasoningScopeRedacted {
		required.bits |= CapabilityReasoningSignature
	}
	if event.MatchedStopSequence != "" {
		required.bits |= CapabilityMatchedStopSequence
	}
	if event.GeneratedImage != nil || event.Type == EventImageGenerationProgress ||
		event.Content != nil && event.Content.Kind == ContentGeneratedImage {
		required.bits |= CapabilityImageGeneration
	}
	if event.ToolCall != nil && event.ToolCall.Kind == ToolKindCustom {
		required.bits |= CapabilityCustomTools
	}
	if event.Content != nil {
		required.bits |= serverToolContentCapability(*event.Content)
	}
	return required
}

// serverToolContentCapability is what a server tool's block, or the
// citations it attached to text, asks of a wire format.
func serverToolContentCapability(content Content) Capability {
	if content.Kind == ContentServerTool || len(content.Raw) > 0 {
		return CapabilityServerTools
	}
	return 0
}

func capabilityForRequestContent(content Content) Capability {
	return requestContentCapabilities(content) | serverToolContentCapability(content)
}

func requestContentCapabilities(content Content) Capability {
	var cache Capability
	if content.Cache != nil {
		cache = CapabilityCacheDirectives
	}
	if isCustomToolCall(content) {
		return CapabilityTools | CapabilityCustomTools | cache
	}
	if capability, found := requestContentCapability[content.Kind]; found {
		return capability | cache
	}
	switch content.Kind {
	case ContentToolResult:
		return requestToolResultCapabilities(content.ToolResult) | cache
	case ContentReasoning:
		if needsContinuity(content.ReasoningDetail) {
			return CapabilityReasoning | CapabilityReasoningContinuity | cache
		}
		if content.ReasoningDetail != nil {
			return CapabilityReasoning | cache
		}
		return reasoningContentCapabilities(content.Signature) | cache
	case ContentGeneratedImage:
		return CapabilityImageGeneration | cache
	default:
		return 0
	}
}

func capabilityForResponseContent(content Content) Capability {
	return responseContentCapabilities(content) | serverToolContentCapability(content)
}

func responseContentCapabilities(content Content) Capability {
	if isCustomToolCall(content) {
		return CapabilityTools | CapabilityCustomTools
	}
	if capability, found := responseContentCapability[content.Kind]; found {
		return capability
	}
	switch content.Kind {
	case ContentToolResult:
		return responseToolResultCapabilities(content.ToolResult)
	case ContentReasoning:
		if needsContinuity(content.ReasoningDetail) {
			return CapabilityReasoning | CapabilityReasoningContinuity
		}
		if content.ReasoningDetail != nil {
			return CapabilityReasoning
		}
		return reasoningContentCapabilities(content.Signature)
	case ContentGeneratedImage:
		return CapabilityImageGeneration
	default:
		return 0
	}
}

var requestContentCapability = map[ContentKind]Capability{
	ContentText:     CapabilityText,
	ContentRefusal:  CapabilityText,
	ContentImage:    CapabilityImageInput,
	ContentAudio:    CapabilityAudioInput,
	ContentVideo:    CapabilityVideoInput,
	ContentFile:     CapabilityFileInput,
	ContentToolCall: CapabilityTools,
}

var responseContentCapability = map[ContentKind]Capability{
	ContentText:     CapabilityText,
	ContentRefusal:  CapabilityText,
	ContentImage:    CapabilityImageOutput,
	ContentAudio:    CapabilityAudioOutput,
	ContentVideo:    CapabilityVideoOutput,
	ContentFile:     CapabilityFileOutput,
	ContentToolCall: CapabilityTools,
}

func requestToolResultCapabilities(result *ToolResult) Capability {
	capabilities := CapabilityTools
	if result == nil {
		return capabilities
	}
	if result.Kind == ToolKindCustom {
		capabilities |= CapabilityCustomTools
	}
	for _, nested := range result.Content {
		capabilities |= capabilityForRequestContent(nested)
	}
	return capabilities
}

func responseToolResultCapabilities(result *ToolResult) Capability {
	capabilities := CapabilityTools
	if result == nil {
		return capabilities
	}
	if result.Kind == ToolKindCustom {
		capabilities |= CapabilityCustomTools
	}
	for _, nested := range result.Content {
		capabilities |= capabilityForResponseContent(nested)
	}
	return capabilities
}

func reasoningContentCapabilities(signature string) Capability {
	capabilities := CapabilityText | CapabilityReasoning
	if signature != "" {
		capabilities |= CapabilityReasoningSignature
	}
	return capabilities
}

func isCustomToolCall(content Content) bool {
	return content.Kind == ContentToolCall && content.ToolCall != nil && content.ToolCall.Kind == ToolKindCustom
}

func ParseCapabilities(names []string) (CapabilitySet, error) {
	lookup := map[string]Capability{
		"text": CapabilityText, "chat": CapabilityText, "image_input": CapabilityImageInput,
		"image_output": CapabilityImageOutput, "audio_input": CapabilityAudioInput,
		"audio_output": CapabilityAudioOutput, "video_input": CapabilityVideoInput,
		"video_output": CapabilityVideoOutput, "file_input": CapabilityFileInput,
		"file_output": CapabilityFileOutput, "tools": CapabilityTools,
		"parallel_tools": CapabilityParallelTools, "reasoning": CapabilityReasoning,
		"structured_json": CapabilityStructuredJSON, "strict_json_schema": CapabilityStrictJSONSchema,
		"strict_tool_schema": CapabilityStrictToolSchema,
		"streaming":          CapabilityStreaming, "cache_accounting": CapabilityCacheAccounting,
		"reasoning_accounting":  CapabilityReasoningAccounting,
		"authoritative_usage":   CapabilityAuthoritativeUsage,
		"multiple_candidates":   CapabilityMultipleCandidates,
		"cache_directives":      CapabilityCacheDirectives,
		"reasoning_disable":     CapabilityReasoningDisable,
		"reasoning_effort":      CapabilityReasoningEffort,
		"reasoning_budget":      CapabilityReasoningBudget,
		"sampling_top_k":        CapabilitySamplingTopK,
		"sampling_min_p":        CapabilitySamplingMinP,
		"sampling_logit_bias":   CapabilitySamplingLogitBias,
		"repetition_penalty":    CapabilityRepetitionPenalty,
		"cache_isolation":       CapabilityCacheIsolation,
		"sampling_seed":         CapabilitySamplingSeed,
		"sampling_penalties":    CapabilitySamplingPenalties,
		"stop_sequences":        CapabilityStopSequences,
		"request_metadata":      CapabilityRequestMetadata,
		"request_storage":       CapabilityRequestStorage,
		"automatic_storage":     CapabilityAutomaticStorage,
		"conversation_state":    CapabilityConversationState,
		"reasoning_adaptive":    CapabilityReasoningAdaptive,
		"reasoning_signature":   CapabilityReasoningSignature,
		"reasoning_display":     CapabilityReasoningDisplay,
		"matched_stop_sequence": CapabilityMatchedStopSequence,
		"image_generation":      CapabilityImageGeneration,
		"speech_generation":     CapabilitySpeechGeneration,
		"embeddings":            CapabilityEmbeddings,
		"custom_tools":          CapabilityCustomTools,
		"text_verbosity":        CapabilityTextVerbosity,
		"reasoning_continuity":  CapabilityReasoningContinuity,
		"developer_role":        CapabilityDeveloperRole,
		"server_tools":          CapabilityServerTools,

		"end_user_id":            CapabilityEndUserID,
		"participant_names":      CapabilityParticipantNames,
		"prompt_cache_key":       CapabilityPromptCacheKey,
		"prompt_cache_retention": CapabilityPromptCacheRetention,
		"chat_template_kwargs":   CapabilityChatTemplateKwargs,
	}
	var set CapabilitySet
	for _, name := range names {
		canonical := strings.ToLower(strings.TrimSpace(name))
		capability, found := lookup[canonical]
		if !found {
			return CapabilitySet{}, fmt.Errorf("unknown protocol capability %q", name)
		}
		set.bits |= capability
	}
	return set, nil
}
