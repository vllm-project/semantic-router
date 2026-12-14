package extproc

import (
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
)

// projectRequestForBackend applies portable request projections before model
// qualification and again before encoding. Only the encoding pass publishes
// diagnostics, so failed candidate probes cannot leak warnings to the client.
func (r *OpenAIRouter) projectRequestForBackend(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
	shadows ...*shadowTarget,
) (llmprotocol.Request, error) {
	projected, _, err := r.projectRequestForBackendWithDiagnostics(ctx, request, model, target, shadows...)
	return projected, err
}

// projectionGuard gets each request before its projections, and what it returns is
// called after them: once for those here, and once for those that the encoder runs
// itself. What a projection leaves as it is, it shares with everybody who reads the
// request, so none may write into what it was given. The tests hold every
// projection to that.
var projectionGuard = func(llmprotocol.Request) (after func()) { return func() {} }

func (r *OpenAIRouter) projectRequestForBackendWithDiagnostics(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
	shadows ...*shadowTarget,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	defer projectionGuard(request)()
	request = r.projectItemIDs(ctx, request, model, target)
	request, budgetDiagnostics, err := r.projectReasoningBudget(ctx, request, model, target)
	if err != nil {
		return request, nil, err
	}
	asked := request
	request = r.fitReasoningEffort(r.projectMessageEfforts(ctx, request, model, target), model, target)
	thinkingDiagnostics := thinksAnyway(asked, request, target)
	// First of the messages, since it decides which system messages there are.
	projected, changeDiagnostics, err := r.projectConversationChanges(ctx, request, model, target)
	if err != nil {
		return request, nil, err
	}
	projected, systemDiagnostics := r.projectSystemMessages(ctx, projected, model, target)
	projected = openSealedReasoning(projected, model, target)
	// An OpenAI-hosted Responses target leaves out unsigned thinking, so the
	// signatures go before that projection runs.
	projected, signatureDiagnostics, err := r.projectReasoningSignatures(ctx, projected, target)
	if err != nil {
		return request, nil, err
	}
	projected, reasoningDiagnostics := r.projectResponsesReasoningForBackend(ctx, projected, model, target, shadows...)
	projected = r.projectRefusedReasoning(ctx, projected, model, target)
	projected, historyDiagnostics := r.projectReasoningHistory(projected, model, target)
	if len(historyDiagnostics) > 0 {
		signatureDiagnostics = nil // The signatures went with the reasoning they signed.
	}
	projected, verbosityDiagnostics := llmprotocol.ProjectTextVerbosity(projected, target)
	projected, metadataDiagnostics := llmprotocol.ProjectResponsesMetadataForMessages(projected, target)
	projected, samplingDiagnostics := r.projectSamplingForFormat(projected, target)
	projected, toolChoiceDiagnostics := llmprotocol.ProjectToolChoiceNone(projected, target)
	projected, fileDiagnostics := r.projectUnreadableFiles(ctx, projected, model, target)
	projected, imageDiagnostics := r.projectUnreadableImages(ctx, projected, model, target)
	projected, storeDiagnostics := r.projectUnstoredRequest(ctx, projected, target)
	projected, capabilityDiagnostics := r.projectUnsupportedCapabilities(projected, model, target)
	projected, watermarkingDiagnostics := r.projectWatermarking(ctx, projected, model, target)
	projected, serverToolDiagnostics, err := r.projectServerToolsForBackend(ctx, projected, model, target)
	if err != nil {
		return projected, nil, err
	}
	projected, customToolDiagnostics, err := r.projectCustomToolsForBackend(ctx, projected, target)
	if err != nil {
		return projected, nil, err
	}
	projected, cacheDiagnostics := r.projectCacheDirectives(projected, model, target)
	projected, otherDiagnostics, err := r.projectAnthropicRequestForBackendWithDiagnostics(projected, model, target)
	projected, displayDiagnostics := r.projectReasoningDisplay(projected, model, target, len(shadows) > 0)
	projected, bindingDiagnostics := r.projectBlockBinding(projected, model, target)
	projected = r.projectControlTokens(projected, model)
	projected, extraContentDiagnostics := r.projectToolCallExtraContent(ctx, projected, model, target)
	projected = r.projectToolCallIDs(ctx, projected, model)
	projected = r.projectReasoningSigners(ctx, projected, model, target)
	return projected, slices.Concat(budgetDiagnostics, thinkingDiagnostics, changeDiagnostics, systemDiagnostics, signatureDiagnostics, reasoningDiagnostics, historyDiagnostics, verbosityDiagnostics,
		metadataDiagnostics, samplingDiagnostics, toolChoiceDiagnostics, fileDiagnostics, imageDiagnostics, storeDiagnostics, capabilityDiagnostics, watermarkingDiagnostics, serverToolDiagnostics,
		customToolDiagnostics, cacheDiagnostics, displayDiagnostics, bindingDiagnostics, otherDiagnostics, extraContentDiagnostics), err
}

// projectConversationChanges sends the changes a Messages client made in the
// middle of its conversation as it made them, as far as the backend is said to
// take them so (config.ModelParams.DeferredTools and MidConversationChanges), and
// translated otherwise: for a GPT into OpenAI's own form (AdditionalTools).
func (r *OpenAIRouter) projectConversationChanges(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	var takes llmprotocol.ConversationForms
	if r != nil && r.Config != nil {
		params := r.Config.ModelConfig[model]
		takes = llmprotocol.ConversationForms{
			DeferredTools: params.DeferredTools, Changes: params.MidConversationChanges, AdditionalTools: params.AdditionalTools,
		}
	}
	return llmprotocol.ProjectConversationChanges(request, target, takes, r.acceptedLosses(ctx))
}

// projectMessageEfforts leaves the efforts a client sets in its conversation in
// their places for a backend that takes them there, and makes the last one the
// request's own for any other. Each becomes a level of model's reasoning family
// first, as the effort of the client's request does (keepClientEffort).
func (r *OpenAIRouter) projectMessageEfforts(ctx *RequestContext, request llmprotocol.Request, model string, target llmprotocol.WireFormat) llmprotocol.Request {
	if r != nil && !r.passesReasoningThrough(ctx) {
		request = llmprotocol.WithMessageEfforts(request, func(effort string) string {
			return effortTheModelAccepts(r.acceptedEfforts(model), effort)
		})
	}
	return llmprotocol.ProjectMessageEfforts(request, target, r.takesMessageEfforts(request, model, target))
}

// takesMessageEfforts reports whether model's backend takes the efforts a client
// sets in its conversation: one that is said to
// (config.ModelParams.MidConversationEffort), and a Messages backend of a
// Messages client, which asks for the feature itself, until it has refused one.
func (r *OpenAIRouter) takesMessageEfforts(request llmprotocol.Request, model string, target llmprotocol.WireFormat) bool {
	asked := target == llmprotocol.AnthropicMessagesV1 && request.Trusted.SourceFormat == target
	if r == nil || r.Config == nil {
		return asked
	}
	return (asked || r.Config.ModelConfig[model].MidConversationEffort) && !r.refusesMessageEfforts(model)
}

// refuseConversationChanges refuses deferred tools before anything is routed,
// where the operator doesn't accept to lose them and no model could take them.
// With a model that does, the choice of the model says how it goes on.
func (r *OpenAIRouter) refuseConversationChanges(ctx *RequestContext, request llmprotocol.Request) error {
	if r.Config != nil {
		for _, params := range r.Config.ModelConfig {
			if params.DeferredTools || params.AdditionalTools {
				return nil
			}
		}
	}
	_, _, err := llmprotocol.ProjectConversationChanges(request, llmprotocol.AnthropicMessagesV1, llmprotocol.ConversationForms{}, r.acceptedLosses(ctx))
	return err
}

// projectBlockBinding keeps what the client asks for thinking whose prefix
// changed for a Messages backend that is said to take it
// (config.ModelParams.ThinkingBlockBinding), and leaves it out for any other. The
// codecs of the other APIs leave it out themselves.
func (r *OpenAIRouter) projectBlockBinding(request llmprotocol.Request, model string, target llmprotocol.WireFormat) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if request.ReasoningPrefixMismatch == "" || target != llmprotocol.AnthropicMessagesV1 || r == nil || r.Config == nil ||
		r.Config.ModelConfig[model].ThinkingBlockBinding {
		return request, nil
	}
	request.ReasoningPrefixMismatch = ""
	request.Generation++
	return request, llmprotocol.Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: "thinking.block_binding", Action: llmprotocol.DiagnosticDropped,
		Reason: "the backend is not said to take it",
	}}
}

// projectReasoningHistory fits the reasoning of earlier replies to what the
// model's Chat backend takes (config.ModelParams.ReasoningHistory).
func (r *OpenAIRouter) projectReasoningHistory(request llmprotocol.Request, model string, target llmprotocol.WireFormat) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if r == nil || r.Config == nil {
		return request, nil
	}
	return llmprotocol.ProjectReasoningHistory(request, target, llmprotocol.ReasoningHistory(r.Config.ModelConfig[model].ReasoningHistory))
}

// projectCacheDirectives keeps the client's cache_control markers, such as
// Claude Code's, for a Chat backend that is known to read them
// (config.ModelParams.CacheDirectives) and leaves them out for any other.
func (r *OpenAIRouter) projectCacheDirectives(request llmprotocol.Request, model string, target llmprotocol.WireFormat) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if target != llmprotocol.OpenAIChatV1 || r == nil || r.Config == nil || r.Config.ModelConfig[model].CacheDirectives {
		return request, nil
	}
	return llmprotocol.OmitCacheDirectives(request, target)
}

// projectCustomToolsForBackend sends a Messages backend each custom tool as a
// function with one string input (llmprotocol.ProjectCustomToolsAsFunctions),
// and the calls it makes back to the client as custom calls
// (requestCustomTools). A grammar, which Messages cannot enforce, goes only
// where the operator accepts tools.custom.format; elsewhere the request is
// refused, naming that setting.
func (r *OpenAIRouter) projectCustomToolsForBackend(
	ctx *RequestContext,
	request llmprotocol.Request,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	if target != llmprotocol.AnthropicMessagesV1 {
		return request, nil, nil
	}
	field := llmprotocol.LossyFieldCustomToolFormat
	if llmprotocol.CustomToolGrammars(request.Tools) > 0 && !slices.Contains(r.acceptedLosses(ctx), field) {
		return request, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "lossy_translation",
			"translation would lose "+field+llmprotocol.OptInHint(field), nil)
	}
	projected, diagnostics := llmprotocol.ProjectCustomToolsAsFunctions(request, target)
	return projected, diagnostics, nil
}

// projectSamplingForFormat sends a backend the request without the optional
// sampling controls its API cannot carry, such as seed toward Messages, so
// that candidate qualification never passes a model over for one; dispatch
// reports each in x-vsr-warnings. Controls the API carries still reach it.
func (r *OpenAIRouter) projectSamplingForFormat(
	request llmprotocol.Request,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	available, ok := r.codecCapabilitiesForFormat(target)
	if !ok {
		return request, nil
	}
	return llmprotocol.ProjectSamplingForFormat(request, available, target)
}

// projectReasoningBudget gives model a client's thinking budget in the way that it has,
// the same during candidate qualification and at dispatch: as it is where the model takes
// a budget, as the effort nearest to it where the model is known to take efforts, and
// otherwise not at all, which fails closed unless the operator accepts it. Where the
// decision has the say, the budget counts as little as a client's effort.
func (r *OpenAIRouter) projectReasoningBudget(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	if request.ReasoningBudgetTokens == nil || r == nil || r.Config == nil {
		return request, nil, nil
	}
	if taken, err := r.takesReasoningBudget(model, target); taken || err != nil {
		return request, nil, err
	}
	if r.decisionSetsReasoning(ctx, model) {
		projected, _ := llmprotocol.ProjectUnsupportedReasoningBudget(request, target)
		return projected, nil, nil
	}
	if takes := r.knownEfforts(model, target); len(takes) > 0 {
		effort := nearestEffort(takes, llmprotocol.EffortOfBudget(*request.ReasoningBudgetTokens))
		projected, diagnostics := llmprotocol.ProjectReasoningBudgetToEffort(request, target, effort)
		return projected, diagnostics, nil
	}
	field := llmprotocol.LossyFieldReasoningBudget
	if !slices.Contains(r.acceptedLosses(ctx), field) {
		return request, nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"lossy_translation",
			"translation would lose "+field+llmprotocol.OptInHint(field),
			nil,
		)
	}
	projected, diagnostics := llmprotocol.ProjectUnsupportedReasoningBudget(request, target)
	return projected, diagnostics, nil
}

// takesReasoningBudget reports whether model takes a thinking budget as far as is known:
// a vLLM server does, and a Claude unless its family has other ways to think and not
// this one. Claude 4.7 and later answer it with a 400:
// https://platform.claude.com/docs/en/build-with-claude/extended-thinking
func (r *OpenAIRouter) takesReasoningBudget(model string, target llmprotocol.WireFormat) (bool, error) {
	switch target {
	case llmprotocol.OpenAIChatV1:
		providerType, err := r.providerTypeForModel(model)
		return providerType == vllmProviderType, err
	case llmprotocol.OpenAIResponsesV1:
		return false, nil
	case llmprotocol.AnthropicMessagesV1:
		family := r.getModelReasoningFamily(model)
		return !reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeAdaptive)) ||
			reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeEnabled)), nil
	}
	return true, nil
}

// providerTypeForModel resolves the provider selected by the same primary
// backend lookup used for dispatch. Legacy endpoints can still identify their
// provider through VLLMEndpoint.Type.
func (r *OpenAIRouter) providerTypeForModel(model string) (string, error) {
	if r == nil || r.Config == nil {
		return "", nil
	}
	_, endpointName, found, err := r.Config.ResolvePrimaryBackendForModel(model)
	if err != nil {
		return "", fmt.Errorf("resolve primary backend for model %q: %w", model, err)
	}
	if !found {
		return "", fmt.Errorf("model %q has no configured backend", model)
	}
	profile, profileErr := r.Config.GetProviderProfileForEndpoint(endpointName)
	if profileErr != nil {
		return "", fmt.Errorf("resolve provider profile for model %q: %w", model, profileErr)
	}
	if profile != nil {
		if providerType, typeErr := profile.ProviderType(); typeErr == nil {
			return strings.ToLower(strings.TrimSpace(providerType)), nil
		}
		return strings.ToLower(strings.TrimSpace(profile.Type)), nil
	}
	if endpoint, exists := r.Config.GetEndpointByName(endpointName); exists {
		return strings.ToLower(strings.TrimSpace(endpoint.Type)), nil
	}
	return "", fmt.Errorf("provider endpoint %q for model %q was not found", endpointName, model)
}

// appendRequestProjectionDiagnostics keeps a projection warning to one entry
// when the same request is encoded again during a retry or fallback.
func appendRequestProjectionDiagnostics(ctx *RequestContext, diagnostics llmprotocol.Diagnostics) {
	if ctx == nil {
		return
	}
	for _, diagnostic := range diagnostics {
		if !slices.Contains(ctx.ProtocolDiagnostics, diagnostic) {
			ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostic)
		}
	}
}

// projectControlTokens escapes the model's control tokens in the request's
// user and tool text (llmprotocol.ProjectControlTokens), so that its model
// server reads them as text. Only the model's own Hugging Face tokenizer
// lists the added tokens that server matches: a model counted with the proxy
// tokenizer gets the request as it is.
func (r *OpenAIRouter) projectControlTokens(request llmprotocol.Request, model string) llmprotocol.Request {
	if r == nil || r.Config == nil {
		return request
	}
	tokenizer := r.promptTokenizer(model)
	if tokenizer.kind != contextCountExact || !tokenizer.encoding.AddedTokens() {
		return request
	}
	projected, _ := llmprotocol.ProjectControlTokens(request, tokenizer.encoding, tokencount.WordJoiner)
	return projected
}

// projectReasoningSignatures sends signed thinking in the history to a backend
// whose wire format cannot carry the signature: without the signature once the
// operator accepts that loss, and otherwise not at all, with a refusal that
// names the client's own field. An Anthropic backend keeps every signature.
func (r *OpenAIRouter) projectReasoningSignatures(
	ctx *RequestContext,
	request llmprotocol.Request,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	if available, ok := r.codecCapabilitiesForFormat(target); !ok || available.Supports(llmprotocol.CapabilityReasoningSignature) {
		return request, nil, nil
	}
	if !slices.Contains(r.acceptedLosses(ctx), llmprotocol.LossyFieldReasoningSignature) {
		return request, nil, llmprotocol.RefuseReasoningSignatures(request)
	}
	projected, diagnostics := llmprotocol.ProjectReasoningSignatures(request, target)
	return projected, diagnostics, nil
}

// projectSystemMessages leaves the system and developer messages of a request
// where they stand for a backend that is known to follow them there
// (config.ModelParams.SystemMessages). One that is known to read a single system
// message gets one, first, and the later ones as user text. For any other the
// operator says whether that may happen (LossyFieldSystemMessageRole). It runs
// first, while the instructions' positions still describe the conversation, and
// before the developer-role projection, which then finds no developer message to
// report.
func (r *OpenAIRouter) projectSystemMessages(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	accepted := slices.Contains(r.acceptedLosses(ctx), llmprotocol.LossyFieldSystemMessageRole)
	if target != llmprotocol.AnthropicMessagesV1 && r != nil && r.Config != nil {
		switch llmprotocol.SystemMessages(r.Config.ModelConfig[model].SystemMessages) {
		case llmprotocol.SystemMessagesAnywhere:
			accepted = false
		case llmprotocol.SystemMessagesFirst:
			accepted = true
		}
	}
	if !accepted {
		return request, nil
	}
	return llmprotocol.ProjectSystemMessages(request, target)
}

// projectUnsupportedCapabilities sends a model the request its
// unsupported_capabilities allow: without the fields it rejects, such as min_p
// for a vLLM backend that runs speculative decoding or user for Mistral, and with
// developer messages as system messages when it lacks the developer role, as
// DeepSeek V4 does. Selection, dispatch and every fallback candidate project
// through here, so another model still receives them.
func (r *OpenAIRouter) projectUnsupportedCapabilities(
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if r == nil || r.Config == nil {
		return request, nil
	}
	params, ok := r.Config.ModelConfig[model]
	if !ok || len(params.UnsupportedCapabilities) == 0 {
		return request, nil
	}
	unsupported, err := llmprotocol.ParseUnsupportedCapabilities(params.UnsupportedCapabilities)
	if err != nil {
		return request, nil
	}
	projected, fieldDiagnostics := llmprotocol.ProjectUnsupportedFields(request, unsupported, target)
	projected, developerDiagnostics := llmprotocol.ProjectUnsupportedDeveloperRole(projected, unsupported, target)
	return projected, slices.Concat(fieldDiagnostics, developerDiagnostics)
}

// projectWatermarking sends watermarking only to a model that can receive it:
// one that declares watermarking, whose backends are vLLM servers that accept
// the field. Another model gets the request without it, reported in
// x-vsr-warnings. Selection, dispatch and every fallback candidate project
// through here.
func (r *OpenAIRouter) projectWatermarking(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if request.Watermarking == nil || r == nil || r.Config == nil || r.modelReceivesWatermarking(ctx, model, target) {
		return request, nil
	}
	return llmprotocol.ProjectUndeliverableWatermarking(request, target)
}

// modelReceivesWatermarking reports whether model may receive watermarking.
// Before the Router modelled the field, allow_request_extension_fields:
// [watermarking] forwarded the client's value to any model on same-format
// dispatch and dropped it across formats; a config that lists it keeps that.
func (r *OpenAIRouter) modelReceivesWatermarking(ctx *RequestContext, model string, target llmprotocol.WireFormat) bool {
	if params, ok := r.Config.ModelConfig[model]; ok && params.Watermarking {
		return true
	}
	return ctx != nil && target == ctx.SourceFormat &&
		slices.Contains(r.Config.AllowRequestExtensionFields, llmprotocol.WatermarkingField)
}

// projectUnstoredRequest sends store: true without it to a backend whose wire
// format keeps no completions, once the operator accepts that loss.
func (r *OpenAIRouter) projectUnstoredRequest(
	ctx *RequestContext,
	request llmprotocol.Request,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if !slices.Contains(r.acceptedLosses(ctx), llmprotocol.LossyFieldStore) {
		return request, nil
	}
	if available, ok := r.codecCapabilitiesForFormat(target); ok && available.Supports(llmprotocol.CapabilityRequestStorage) {
		return request, nil
	}
	return llmprotocol.ProjectUnstoredRequest(request, target)
}

// projectUnreadableFiles sends files as notes to a model that cannot read them
// (sendsFilesAsNotes). Both candidate qualification and dispatch project
// through here, so a model that can read the file is never told it was left
// out.
func (r *OpenAIRouter) projectUnreadableFiles(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	if !r.sendsFilesAsNotes(ctx, model) {
		return request, nil
	}
	return llmprotocol.ProjectUnreadableFiles(request, target)
}

// sendsFilesAsNotes reports a model that declares its capabilities without
// file input, once the operator accepts that loss.
func (r *OpenAIRouter) sendsFilesAsNotes(ctx *RequestContext, model string) bool {
	if !slices.Contains(r.acceptedLosses(ctx), llmprotocol.LossyFieldUnreadableFile) {
		return false
	}
	declared, annotated := r.declaredModelCapabilities(model)
	return annotated && !declared.Supports(llmprotocol.CapabilityFileInput)
}
