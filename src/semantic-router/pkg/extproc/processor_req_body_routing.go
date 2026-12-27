package extproc

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

type routeHeaderState struct {
	setHeaders    []*core.HeaderValueOption
	removeHeaders []string
	profile       *config.ProviderProfile
}

type providerDispatch struct {
	preparationBudgetError      error
	compressionPending          bool
	callerMode                  llmprotocol.ReasoningMode
	callerEffort, callerDisplay string
	callerPrefixMismatch        string
	callerBudget                *int64
	callerOutputLimit           *int64
	callerDiagnostics           llmprotocol.Diagnostics
	entrypoint                  string
	logicalModel                string
	backendModel                string
	upstreamModel               string
	backendAddress              string
	backendName                 string
	profile                     *config.ProviderProfile
	targetFormat                llmprotocol.WireFormat
	decisionName                string
	useReasoning                bool
	// reasoningMode and reasoningEffort are the reasoning the adapted provider
	// request carries; the mode is empty where the Router wrote none.
	reasoningMode   string
	reasoningEffort string
	// placedEffort is where the request sets its effort, nil for a backend that
	// takes one effort for the whole request.
	placedEffort *placedEffort
	// backendPooled marks a model with several backends, among which Envoy
	// picks the one that answers; backendName is only the one that shapes
	// the request.
	backendPooled bool
}

// prepareProviderDispatch is the only point where a neutral request becomes a
// provider-bound request. Routing and plugins mutate semantic state first;
// the selected backend codec owns the final wire representation.
func (r *OpenAIRouter) prepareProviderDispatch(
	request *llmprotocol.Request,
	logicalModel string,
	decisionName string,
	useReasoning bool,
	ctx *RequestContext,
) (*providerDispatch, error) {
	return r.prepareModelDispatch(request, logicalModel, decisionName, useReasoning, "", ctx)
}

func (r *OpenAIRouter) prepareModelDispatch(
	request *llmprotocol.Request,
	logicalModel string,
	decisionName string,
	useReasoning bool,
	entrypoint string,
	ctx *RequestContext,
) (*providerDispatch, error) {
	if request == nil || ctx == nil || r == nil || r.Config == nil {
		return nil, status.Error(codes.Internal, "neutral inference request is unavailable")
	}
	dispatch, err := r.resolveProviderDispatchForCandidate(logicalModel, decisionName, useReasoning, ctx)
	if err != nil {
		return nil, err
	}
	dispatch.entrypoint = entrypoint
	dispatch.callerMode, dispatch.callerEffort = request.ReasoningMode, request.ReasoningEffort
	dispatch.callerDisplay, dispatch.callerBudget = request.ReasoningDisplay, request.ReasoningBudgetTokens
	dispatch.callerPrefixMismatch = request.ReasoningPrefixMismatch
	dispatch.callerOutputLimit = request.Sampling.MaxOutputTokens
	ctx.routeOutputLimit = ctx.routeOutputLimit || dispatch.callerOutputLimit == nil
	changed, err := r.prepareProviderRequest(request, dispatch, ctx)
	if err != nil {
		return nil, err
	}
	if changed {
		request.Generation++
	}
	dispatch.compressionPending = entrypoint != "" && !request.Sampling.AutomaticOutput && contextOverflowConfig(r.Config, ctx) != nil
	var preparationErr error
	if !dispatch.compressionPending {
		preparationErr = r.prepareDispatchContextOverflow(ctx, request, dispatch.effectiveBackendModel())
	}
	if preparationErr == nil && !request.Sampling.AutomaticOutput && !dispatch.compressionPending {
		preparationErr = r.rejectDispatchCapabilityMismatch(request, dispatch, ctx)
	}
	if preparationErr != nil {
		// Only a movable entrypoint can try another candidate.
		if !isDispatchBudgetError(preparationErr) || entrypoint == "" || ctx.VSRSelectedDecision == nil || finalModelLocked(ctx) {
			return nil, preparationErr
		}
		dispatch.preparationBudgetError = preparationErr
	}
	bindProviderRequest(ctx, dispatch, request)
	logging.ComponentDebugEvent("extproc", "provider_dispatch_prepared", map[string]interface{}{
		"request_id":  ctx.RequestID,
		"model":       dispatch.logicalModel,
		"backend":     dispatch.backendName,
		"wire_format": dispatch.targetFormat,
	})
	return dispatch, nil
}

func bindProviderRequest(ctx *RequestContext, dispatch *providerDispatch, request *llmprotocol.Request) {
	ctx.TargetFormat = dispatch.targetFormat
	if !ctx.LooperRequest {
		ctx.primaryBackendName = dispatch.backendName
	}
	ctx.replayUpstream = dispatchUpstream(dispatch)
	ctx.ResponseVendor = resolveResponseVendor(dispatch.profile)
	attachSemanticRequest(ctx, request)
	ctx.RequestModel, ctx.VSRSelectedModel = dispatch.logicalModel, dispatch.logicalModel
}

func (r *OpenAIRouter) codecCapabilitiesForFormat(format llmprotocol.WireFormat) (llmprotocol.CapabilitySet, bool) {
	if r == nil || r.ProtocolCodecs == nil {
		return protocolcodec.NewBuiltinRegistry().CapabilitiesFor(format)
	}
	return r.ProtocolCodecs.CapabilitiesFor(format)
}

// rejectDispatchCapabilityMismatch applies both wire fidelity and declared
// model task constraints to the primary dispatch, using the same qualification
// as fallback candidates. A wire's ability to encode a task does not establish
// that the selected model can execute it.
func (r *OpenAIRouter) rejectDispatchCapabilityMismatch(
	request *llmprotocol.Request,
	dispatch *providerDispatch,
	ctx *RequestContext,
) error {
	backendModel := dispatch.effectiveBackendModel()
	projected, err := r.projectRequestForBackend(ctx, *request, backendModel, dispatch.targetFormat)
	if err != nil {
		var protocolError *llmprotocol.ProtocolError
		if errors.As(err, &protocolError) && ctx != nil {
			ctx.ImmediateProtocolError = protocolError
		}
		return err
	}
	if err = r.validateDispatchRequirements(&projected, dispatch, ctx); err != nil {
		return err
	}
	err = r.providerCapabilityMismatch(backendModel, dispatch.targetFormat, llmprotocol.RequiredCapabilities(projected))
	if err == nil {
		err = r.modelToolLimitMismatch(backendModel, len(projected.Tools))
	}
	if err == nil {
		// Runs after request plugins, so a request_params cap on n still applies.
		err = protocolcodec.RequireStreamableCandidates(dispatch.targetFormat, projected)
		// A Looper run whose every hop this refuses answers the client with it.
		noteLooperHopRefusal(ctx, err)
	}
	if err != nil {
		var protocolError *llmprotocol.ProtocolError
		if errors.As(err, &protocolError) && ctx != nil {
			ctx.ImmediateProtocolError = protocolError
		}
		return err
	}
	return nil
}

// declaredModelCapabilities projects recognized model facts without allowing
// descriptive catalog labels to erase their constraints. A model with no
// recognized declaration retains the unannotated compatibility behavior.
func (r *OpenAIRouter) declaredModelCapabilities(model string) (llmprotocol.CapabilitySet, bool) {
	if r == nil || r.Config == nil {
		return llmprotocol.CapabilitySet{}, false
	}
	params, ok := r.Config.ModelConfig[model]
	if !ok || len(params.Capabilities) == 0 {
		return llmprotocol.CapabilitySet{}, false
	}
	return llmprotocol.ModelCapabilities(params.Capabilities)
}

func (r *OpenAIRouter) providerCapabilityMismatch(model string, format llmprotocol.WireFormat, required llmprotocol.CapabilitySet) error {
	available, ok := r.codecCapabilitiesForFormat(format)
	if !ok {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_capability", fmt.Sprintf("the Router cannot reach model %q over the %s API", model, format.APIName()), nil)
	}
	if err := llmprotocol.RequireCapabilities(format, available, required); err != nil {
		return err
	}
	if declared, annotated := r.declaredModelCapabilities(model); annotated && !declared.Contains(required.TaskCapabilities()) {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_capability",
			fmt.Sprintf("model %q does not declare the required tasks: %s", model, strings.Join(required.TaskCapabilities().Names(), ", ")), nil)
	}
	return nil
}

func (r *OpenAIRouter) resolveProviderDispatch(
	logicalModel string,
	decisionName string,
	useReasoning bool,
) (*providerDispatch, error) {
	return r.resolveProviderDispatchForBackendModel(logicalModel, logicalModel, decisionName, useReasoning)
}

func (r *OpenAIRouter) resolveProviderDispatchForCandidate(
	logicalModel string,
	decisionName string,
	useReasoning bool,
	ctx *RequestContext,
) (*providerDispatch, error) {
	return r.resolveProviderDispatchForBackendModel(
		logicalModel,
		ctx.backendModelForCandidate(logicalModel),
		decisionName,
		useReasoning,
	)
}

func (r *OpenAIRouter) resolveProviderDispatchForBackendModel(
	logicalModel string,
	backendModel string,
	decisionName string,
	useReasoning bool,
) (*providerDispatch, error) {
	backendAddress, backendName, found, err := r.Config.ResolvePrimaryBackendForModel(backendModel)
	if err != nil {
		return nil, fmt.Errorf("resolve backend for model %q: %w", backendModel, err)
	}
	if !found {
		return nil, &modelNotReadyError{model: backendModel}
	}
	profile, err := r.Config.GetProviderProfileForEndpoint(backendName)
	if err != nil {
		return nil, fmt.Errorf("resolve provider profile for model %q: %w", backendModel, err)
	}
	targetFormat, err := wireFormatForModel(r.Config.GetModelAPIFormat(backendModel))
	if err != nil {
		return nil, fmt.Errorf("model %q: %w", backendModel, err)
	}
	return &providerDispatch{
		logicalModel: logicalModel, backendModel: backendModel,
		upstreamModel:  r.Config.ResolveExternalModelID(logicalModel, backendName),
		backendAddress: backendAddress, backendName: backendName,
		profile: profile, targetFormat: targetFormat,
		decisionName: decisionName, useReasoning: useReasoning,
		backendPooled: len(r.Config.GetEndpointsForModel(backendModel)) > 1,
	}, nil
}

func (dispatch *providerDispatch) effectiveBackendModel() string {
	if dispatch == nil || dispatch.backendModel == "" {
		if dispatch == nil {
			return ""
		}
		return dispatch.logicalModel
	}
	return dispatch.backendModel
}

func (r *OpenAIRouter) prepareProviderRequest(
	request *llmprotocol.Request,
	dispatch *providerDispatch,
	ctx *RequestContext,
) (bool, error) {
	changed, err := r.prepareModelInput(request, ctx)
	if err != nil {
		return false, err
	}
	changed = request.Model != dispatch.upstreamModel || request.Stream != ctx.ExpectStreamingResponse || changed
	request.Model = dispatch.upstreamModel
	request.Stream = ctx.ExpectStreamingResponse
	decisionChanged, err := r.applyDispatchDecision(request, dispatch, ctx)
	if err != nil {
		return false, err
	}
	changed = decisionChanged || changed
	paramsChanged, err := r.applyDispatchRequestParamsForModel(request, dispatch.logicalModel, ctx)
	return paramsChanged || changed, err
}

func (r *OpenAIRouter) applyDispatchDecision(
	request *llmprotocol.Request,
	dispatch *providerDispatch,
	ctx *RequestContext,
) (bool, error) {
	changed := r.applyDispatchReasoning(request, dispatch, ctx)
	if dispatch.decisionName == "" && (ctx.VSRSelectedDecision != nil || ctx.LooperRequest) {
		// A Looper hop already carries its decision's prompt; a request that
		// matched no decision, or names a concrete model, runs its defaults'.
		return false, nil
	}
	injected, err := r.addSemanticSystemPromptIfConfigured(
		request, dispatch.decisionName, dispatch.logicalModel, ctx,
	)
	return changed || injected, err
}

// applyDispatchReasoning asks a model for the reasoning that its decision or the client
// wants of it, and notes that for the trace. The first model gets its reasoning here,
// and so does every other that takes the request over.
func (r *OpenAIRouter) applyDispatchReasoning(request *llmprotocol.Request, dispatch *providerDispatch, ctx *RequestContext) bool {
	if dispatch.decisionName == "" || r.passesReasoningThrough(ctx) {
		ctx.keptClientEffort = ctx.clientReasoningEffort != "" // Nobody else sets one here.
	}
	changed := dispatch.decisionName != "" && r.writeDispatchReasoning(request, dispatch, ctx)
	// A client's own off counts, whatever a decision chose.
	ctx.VSRReasoningMode = cmp.Or(r.offOrOn(ctx, request, dispatch), ctx.VSRReasoningMode)
	return changed
}

func (r *OpenAIRouter) writeDispatchReasoning(request *llmprotocol.Request, dispatch *providerDispatch, ctx *RequestContext) bool {
	if r.passesReasoningThrough(ctx) {
		return false
	}
	if r.keepsClientEffort(ctx) {
		keepClientReasoning(ctx)
		if r.keepsClientThinkingOff(ctx) && dispatch.targetFormat == llmprotocol.AnthropicMessagesV1 {
			return keepThinkingOff(request)
		}
		return r.keepClientEffort(request, dispatch.effectiveBackendModel())
	}
	return dispatch.targetFormat != llmprotocol.OpenAIChatV1 && r.applySemanticReasoningMode(
		request, dispatch.effectiveBackendModel(), dispatch.targetFormat, dispatch.useReasoning,
		ctx.decisionForBackend(dispatch.logicalModel),
	)
}

func (r *OpenAIRouter) applyDispatchRequestParams(
	request *llmprotocol.Request,
	ctx *RequestContext,
) (bool, error) {
	policy := config.RequestParamsPluginOf(requestPlugins(r.Config, ctx))
	if policy == nil {
		return false, nil
	}
	basePolicy := policy.Clone()
	// Shared Looper request construction strips decision-blocked parameters and
	// applies output-token bounds, while deferring sampling defaults to each
	// candidate hop so per-ModelRef overrides can supply their own defaults.
	basePolicy.Temperature = nil
	basePolicy.TopP = nil
	basePolicy.TopK = nil
	basePolicy.MinP = nil
	basePolicy.RepetitionPenalty = nil
	basePolicy.FrequencyPenalty = nil
	basePolicy.PresencePenalty = nil
	var decisionName string
	if ctx != nil && ctx.VSRSelectedDecision != nil {
		decisionName = ctx.VSRSelectedDecision.Name
	}
	var recipeName config.RecipeName
	if ctx != nil {
		recipeName = ctx.Routing.RecipeName()
	}
	return r.applySemanticRequestParams(
		basePolicy, request,
		config.RoutingDecisionKey(recipeName, decisionName),
	)
}

func (r *OpenAIRouter) applyDispatchRequestParamsForModel(
	request *llmprotocol.Request,
	model string,
	ctx *RequestContext,
) (bool, error) {
	var ref *config.ModelRef
	if ctx != nil {
		ref = ctx.candidateModelRef(model)
	}
	return r.applyDispatchRequestParamsForRef(request, ref, model, ctx)
}

func (r *OpenAIRouter) applyDispatchRequestParamsForRef(
	request *llmprotocol.Request,
	ref *config.ModelRef,
	model string,
	ctx *RequestContext,
) (bool, error) {
	decisionName := ""
	if ctx != nil && ctx.VSRSelectedDecision != nil {
		decisionName = ctx.VSRSelectedDecision.Name
	}
	if ref == nil && ctx != nil {
		ref = ctx.candidateModelRef(model)
	}
	policy := r.dispatchRequestParamsForRef(ctx, ref)
	if ctx != nil && !ctx.LooperRequest && ctx.callerRequestParams == nil {
		ctx.callerRequestParams = captureCallerRequestParamsState(request, policy)
	}
	if ctx != nil && !ctx.LooperRequest && !ctx.contextPreview {
		ctx.appliedRequestParams = policy
	}
	var recipeName config.RecipeName
	if ctx != nil {
		recipeName = ctx.Routing.RecipeName()
	}
	return r.applySemanticRequestParams(
		policy, request,
		config.RoutingDecisionKey(recipeName, decisionName),
	)
}

func (r *OpenAIRouter) dispatchRequestParamsForRef(
	ctx *RequestContext,
	ref *config.ModelRef,
) *config.RequestParamsPluginConfig {
	base := config.RequestParamsPluginOf(requestPlugins(r.Config, ctx))
	var over *config.RequestParamsPluginConfig
	if ref != nil {
		over = ref.RequestParams
	}
	return config.MergeRequestParamsConfig(base, over)
}

func wireFormatForModel(apiFormat string) (llmprotocol.WireFormat, error) {
	switch strings.ToLower(strings.TrimSpace(apiFormat)) {
	case "", config.APIFormatChatCompletions, config.APIFormatOpenAI, "openai.chat", string(llmprotocol.OpenAIChatV1):
		return llmprotocol.OpenAIChatV1, nil
	case config.APIFormatMessages, config.APIFormatAnthropic, "anthropic.messages", string(llmprotocol.AnthropicMessagesV1):
		return llmprotocol.AnthropicMessagesV1, nil
	case config.APIFormatResponses, "openai.responses", string(llmprotocol.OpenAIResponsesV1):
		return llmprotocol.OpenAIResponsesV1, nil
	case config.APIFormatImages, "openai.images", string(llmprotocol.OpenAIImagesV1):
		return llmprotocol.OpenAIImagesV1, nil
	case config.APIFormatImageEdits, "openai.image_edits", string(llmprotocol.OpenAIImageEditsV1):
		return llmprotocol.OpenAIImageEditsV1, nil
	case config.APIFormatSpeech, "openai.speech", string(llmprotocol.OpenAISpeechV1):
		return llmprotocol.OpenAISpeechV1, nil
	default:
		return "", fmt.Errorf("unsupported API format %q", apiFormat)
	}
}

func (r *OpenAIRouter) buildProviderDispatchResponse(
	dispatch *providerDispatch,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if dispatch == nil {
		return r.createErrorResponse(500, "Internal routing error. Contact your administrator.")
	}
	state := &routeHeaderState{
		setHeaders:    r.startUpstreamSpanAndInjectHeaders(dispatch, ctx),
		removeHeaders: []string{"content-length"},
		profile:       dispatch.profile,
	}
	// The negotiated reply encoding comes before provider metadata and decision
	// mutations, so an operator-supplied Accept-Encoding still takes precedence.
	negotiated := appendUpstreamEncodingHeader(&state.setHeaders, ctx)
	// Provider metadata is applied before credentials so an operator-supplied
	// extra header can never replace the credential selected for this request.
	appendProfileHeaders(&state.setHeaders, dispatch.profile)
	if errorResponse := r.appendProviderCredential(
		state, dispatch.effectiveBackendModel(), dispatch.backendName, ctx,
	); errorResponse != nil {
		return errorResponse
	}
	appendRoutingHeaders(&state.setHeaders, dispatch.effectiveBackendModel())
	setProviderRequestPath(&state.setHeaders, dispatch.profile, dispatch.targetFormat)
	if dispatch.targetFormat == llmprotocol.OpenAIImageEditsV1 {
		state.setHeaders = append(state.setHeaders, overwriteRequestHeader(
			"content-type", "multipart/form-data; boundary="+protocolcodec.ImageEditsMultipartBoundary,
		))
	}
	r.applyDecisionHeaderMutations(state, ctx)
	// Removals apply before every set, so an operator deletion wins only once
	// the negotiated value yields to it.
	yieldNegotiatedEncoding(state, negotiated)
	// Body-stage model and path mutations can change the Envoy route selected
	// during headers. Apply the same cache policy to every provider dispatch,
	// including internal multi-model calls and unchanged logical model names.
	return buildRequestBodyContinueResponse(state, nil, r.shouldClearRouteCache())
}

// finalizeProviderDispatchResponse serializes the request only after every
// semantic plugin has run. This prevents late tool-selection mutations from
// being lost and keeps provider wire concerns at one boundary.
func (r *OpenAIRouter) finalizeProviderDispatchResponse(
	dispatch *providerDispatch,
	response *ext_proc.ProcessingResponse,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	if ctx == nil || dispatch == nil || response == nil {
		return nil, status.Error(codes.Internal, "provider dispatch is unavailable")
	}
	if err := selectionRequestContext(ctx).Err(); err != nil {
		return nil, err
	}
	if ctx != nil {
		ctx.preparedDispatchReceipt = nil
		ctx.finalAdmission = nil
		ctx.admissionProposalModel = ""
	}
	if response.GetImmediateResponse() != nil {
		return response, nil
	}
	if !dispatch.compressionPending {
		if err := r.maskProviderRequest(ctx, dispatch.logicalModel); err != nil {
			return nil, err
		}
	}
	primary, proposed := dispatch.logicalModel, *dispatch
	proposed.callerDiagnostics = slices.Clip(ctx.ProtocolDiagnostics)
	ctx.firstDispatch = &proposed
	candidate, admission, err := r.prepareAdmittedDispatch(dispatch, ctx)
	if candidate.alternate != nil {
		commitDispatchCandidate(ctx, dispatch, candidate)
	}
	prepared := candidate.request
	if admission.Source != "" {
		ctx.finalAdmission = &admission
		ctx.admissionProposalModel = primary
	}
	observations := ctx.projectionObservations
	ctx.projectionObservations = nil
	if err == nil || isDispatchBudgetError(err) || prepared != nil {
		r.captureRequestDemand(ctx, requestDemandStageProviderBound, ctx.SemanticRequest, dispatch.logicalModel)
	}
	if err != nil {
		if isDispatchBudgetError(err) || errors.Is(err, selection.ErrNoEligibleCandidates) && admission.ExcludedCandidates > 0 {
			if isFinalContextOverflow(err) {
				ctx.releaseModelQuota()
			}
			return r.respondSelectionRejected(ctx, firstNonEmpty(dispatch.entrypoint, primary), err), nil
		}
		return nil, err
	}
	if cached, hit := r.lookupFinalModelCache(ctx, dispatch); hit {
		return cached, nil
	}
	if limited := r.checkFinalModelRateLimit(ctx, dispatch.logicalModel); limited != nil {
		return limited, nil
	}
	if dispatch.entrypoint != "" {
		response = r.buildProviderDispatchResponse(dispatch, ctx)
		if response.GetImmediateResponse() != nil {
			return response, nil
		}
	}
	if r.shouldAttemptFallback(ctx) {
		fallbackInput := candidate.fallbackInput
		if fallbackInput == nil {
			fallbackInput = ctx.SemanticRequest
		}
		snapshot, err := cloneSemanticRequestForReplay(fallbackInput)
		if err != nil {
			return nil, status.Errorf(codes.Internal, "capture fallback request: %v", err)
		}
		ctx.FallbackRequest = snapshot
		ctx.fallbackNeedsCompression = dispatch.compressionPending
	} else {
		ctx.maskingScans = nil
	}
	// Every dispatch, a Looper hop's included, reserves its estimated cost
	// last, on the request the provider receives.
	if refusal := r.reserveDispatchSpend(ctx, dispatch.logicalModel, ctx.SemanticRequest); refusal != nil {
		return r.respondBudgetRefused(ctx, dispatch.logicalModel, refusal), nil
	}
	if r.KVHandoff != nil {
		body, encodeErr := r.encodeKVHandoff(prepared.body, dispatch.targetFormat, ctx)
		if encodeErr != nil {
			return nil, encodeErr
		}
		prepared = newPreparedProviderRequest(body, prepared.metadata)
	}
	common := response.GetRequestBody().GetResponse()
	if common == nil {
		return nil, status.Error(codes.Internal, "provider dispatch response is unavailable")
	}
	if common.HeaderMutation == nil {
		common.HeaderMutation = &ext_proc.HeaderMutation{}
	}
	appendContentLengthHeader(&common.HeaderMutation.SetHeaders, prepared.byteLength())
	appendMessageEffortBeta(&common.HeaderMutation.SetHeaders, ctx, dispatch)
	ctx.dispatchReasoningMode, ctx.dispatchReasoningEffort = dispatch.reasoningMode, dispatch.reasoningEffort
	if err := commitAgenticSessionDecision(ctx); err != nil {
		return nil, err
	}
	r.commitHandoff(ctx)
	if thread := ctx.responseThread; thread != nil && ctx.hostedToolExecution == nil {
		// A hosted tool executor serves one call, not the thread. Default routes can dispatch a model without a selector decision.
		thread.dispatch(ctx.ResponseObjectState.GeneratedResponseID, dispatch.effectiveBackendModel(), time.Now())
	}
	if ctx.FallbackRequest != nil {
		if orch := r.fallbackOrchestratorForContext(ctx); orch != nil {
			ensureFallbackRecord(orch, ctx, dispatch.logicalModel)
		}
	}
	if observations != nil {
		for _, record := range *observations {
			record()
		}
	}
	bindPreparedDispatchArtifact(common, ctx, prepared)
	r.noteSentPrompt(ctx, dispatch, prepared.body)
	notePlacedEffort(dispatch)
	logging.ComponentDebugEvent("extproc", "provider_dispatch_encoded", map[string]interface{}{
		"request_id":  ctx.RequestID,
		"model":       dispatch.logicalModel,
		"wire_format": dispatch.targetFormat,
		"body_bytes":  prepared.byteLength(),
	})
	return response, nil
}

func (r *OpenAIRouter) maskProviderRequest(ctx *RequestContext, model string) error {
	err := r.applyMaskingBeforeDispatch(ctx)
	if err != nil {
		metrics.RecordRequestError(model, "masking_error")
		logging.ComponentErrorEvent("extproc", "masking_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      model,
			"error":      err.Error(),
		})
	}
	return err
}

// bindPreparedDispatchArtifact couples the payload-free primary-dispatch
// receipt to the exact final byte slice returned to Envoy. The caller has
// already completed codec encoding and provider adaptation; this helper
// performs no transformation. Existing Replay records, including Looper's
// per-attempt records, are intentionally outside this no-updater contract.
func bindPreparedDispatchArtifact(
	common *ext_proc.CommonResponse,
	ctx *RequestContext,
	prepared *preparedProviderRequest,
) {
	common.BodyMutation = &ext_proc.BodyMutation{
		Mutation: &ext_proc.BodyMutation_Body{Body: prepared.body},
	}
	if !shouldStartRouterReplay(ctx) {
		return
	}
	ctx.preparedDispatchReceipt = &routerreplay.PreparedDispatchReceipt{
		Version: preparedDispatchReceiptVersion, WireFormat: string(prepared.metadata.wireFormat),
		SHA256: prepared.payloadSHA256(), ByteLength: prepared.byteLength(),
	}
}

// processBodyRoutingError answers every ProtocolError it recognizes with HTTP
// 400, so only client-owned categories may reach it unwrapped. status.Errorf
// formats with Sprintf, which flattens the error and hides it from errors.As,
// keeping server-owned categories on the internal path where they belong.
func dispatchWireError(err error, ctx *RequestContext, reason string) error {
	var protocolError *llmprotocol.ProtocolError
	if errors.As(err, &protocolError) && isClientProtocolError(protocolError.Category) {
		if ctx != nil {
			ctx.ImmediateProtocolError = protocolError
		}
		return err
	}
	return status.Errorf(codes.Internal, "%s: %v", reason, err)
}

// Categories a caller can fix by changing the request. Everything else,
// including ErrorInternal and the upstream categories, is a server fault.
func isClientProtocolError(category llmprotocol.ErrorCategory) bool {
	return category == llmprotocol.ErrorInvalidRequest ||
		category == llmprotocol.ErrorUnsupportedFeature
}

func (r *OpenAIRouter) startUpstreamSpanAndInjectHeaders(
	dispatch *providerDispatch,
	ctx *RequestContext,
) []*core.HeaderValueOption {
	spanContext, upstreamSpan := tracing.StartSpan(
		ctx.TraceContext, tracing.SpanUpstreamRequest, trace.WithSpanKind(trace.SpanKindClient),
		trace.WithAttributes(genAIRequestAttributes(dispatch)...),
	)
	ctx.UpstreamSpan = upstreamSpan
	tracing.SetSpanAttributes(upstreamSpan,
		attribute.String(tracing.AttrModelName, dispatch.logicalModel),
		attribute.String(tracing.AttrEndpointAddress, dispatch.backendAddress),
	)
	traceHeaders := tracing.InjectTraceContextToSlice(spanContext)
	result := make([]*core.HeaderValueOption, 0, len(traceHeaders))
	for _, header := range traceHeaders {
		result = append(result, &core.HeaderValueOption{Header: &core.HeaderValue{
			Key: header[0], RawValue: []byte(header[1]),
		}})
	}
	return result
}

func resolveProviderAuth(profile *config.ProviderProfile) (authz.LLMProvider, modelcatalog.ProviderAuth, error) {
	if profile == nil {
		return authz.ProviderOpenAI, modelcatalog.ProviderAuth{
			Strategy: "bearer", Header: "Authorization", Prefix: "Bearer",
		}, nil
	}
	providerType, err := profile.ProviderType()
	if err != nil {
		return "", modelcatalog.ProviderAuth{}, fmt.Errorf("resolve provider auth: %w", err)
	}
	providerAuth, err := profile.ResolveAuth()
	if err != nil {
		return "", modelcatalog.ProviderAuth{}, fmt.Errorf("resolve provider auth header: %w", err)
	}
	return authz.LLMProvider(providerType), providerAuth, nil
}

func (r *OpenAIRouter) appendProviderCredential(
	state *routeHeaderState,
	model string,
	backendName string,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	provider, providerAuth, err := resolveProviderAuth(state.profile)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "provider_auth_resolution_failed", map[string]interface{}{
			"request_id": ctx.RequestID, "model": model, "backend": backendName, "error": err.Error(),
		})
		return r.createErrorResponse(500, "Internal routing error. Contact your administrator.")
	}
	// No upstream receives the authenticator's delegated credential header; a
	// delegated backend receives its value under the provider auth header.
	state.removeHeaders = append(state.removeHeaders, r.delegatedCredentialHeadersForRemoval()...)
	if !state.profile.Caller() {
		// The ChatGPT account a login acts for goes only with that login, so
		// a model beside a caller pool, such as a local one, never sees it.
		state.removeHeaders = append(state.removeHeaders, callerCredentialCompanions["openai"]...)
	}
	if refused := r.delegatedCredentialRefusal(ctx); refused != nil {
		return refused
	}
	if state.profile.Delegated() {
		return r.appendDelegatedCredential(state, providerAuth, model, backendName, ctx)
	}
	if state.profile.Caller() {
		return r.appendCallerCredential(state, model, backendName, ctx)
	}
	if providerAuth.Strategy == "none" {
		if r.CredentialResolver != nil {
			state.removeHeaders = append(state.removeHeaders, r.CredentialResolver.HeadersToStrip()...)
		}
		removeClientCredentials(state, providerAuth.Header, false)
		return nil
	}
	if r.CredentialResolver == nil {
		return r.createErrorResponse(500, "Provider credentials are unavailable.")
	}
	state.removeHeaders = append(state.removeHeaders, r.CredentialResolver.HeadersToStrip()...)
	accessKey, err := r.CredentialResolver.KeyForProvider(provider, model, ctx.Headers)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "credential_resolution_failed", map[string]interface{}{
			"request_id": ctx.RequestID, "model": model, "backend": backendName,
		})
		return r.createErrorResponse(401, "Authentication failed. Check your API key configuration.")
	}
	if accessKey == "" {
		removeClientCredentials(state, providerAuth.Header, false)
		return nil
	}
	removeClientCredentials(state, providerAuth.Header, true)
	value := accessKey
	if providerAuth.Prefix != "" {
		value = providerAuth.Prefix + " " + accessKey
	}
	state.setHeaders = append(state.setHeaders, overwriteRequestHeader(providerAuth.Header, value))
	return nil
}

// removeClientCredentials keeps a client's own credentials from a provider the
// Router configures: the request carries only what the upstream's auth sets,
// under authHeader when sets is true.
func removeClientCredentials(state *routeHeaderState, authHeader string, sets bool) {
	names := headers.ProviderCredentials()
	if header := strings.ToLower(strings.TrimSpace(authHeader)); header != "" && !slices.Contains(names, header) {
		names = append(names, header)
	}
	for _, name := range names {
		if (sets && strings.EqualFold(name, authHeader)) || slices.Contains(state.removeHeaders, name) {
			continue
		}
		state.removeHeaders = append(state.removeHeaders, name)
	}
}

// appendDelegatedCredential presents the request's delegated credential to a
// delegated backend, replacing whatever the client sent under the auth
// header. Static and per-user provider keys are not consulted: a request
// without the credential fails before dispatch. The credential is the call's
// principal's, so a Looper hop's refusal is its client request's too.
func (r *OpenAIRouter) appendDelegatedCredential(
	state *routeHeaderState,
	providerAuth modelcatalog.ProviderAuth,
	model string,
	backendName string,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if r.CredentialResolver != nil {
		state.removeHeaders = append(state.removeHeaders, r.CredentialResolver.HeadersToStrip()...)
	}
	if providerAuth.Strategy == "none" || providerAuth.Header == "" {
		logging.ComponentErrorEvent("extproc", "delegated_auth_header_missing", map[string]interface{}{
			"request_id": ctx.RequestID, "model": model, "backend": backendName,
		})
		return r.createErrorResponse(500, "Internal routing error. Contact your administrator.")
	}
	credential, err := principal.Delegated(ctx.TraceContext)
	if err != nil {
		logging.ComponentWarnEvent("extproc", "delegated_credential_missing", map[string]interface{}{
			"request_id": ctx.RequestID, "model": model, "backend": backendName,
		})
		return r.delegatedCredentialMissing(ctx)
	}
	// The backend receives the delegated credential and no other: a client's
	// own Authorization or key header does not travel beside it when the
	// backend authenticates on a different header.
	for _, name := range config.CredentialCarrierHeaders() {
		if !strings.EqualFold(name, providerAuth.Header) {
			state.removeHeaders = append(state.removeHeaders, name)
		}
	}
	removeClientCredentials(state, providerAuth.Header, true)
	value := credential
	if providerAuth.Prefix != "" {
		value = providerAuth.Prefix + " " + credential
	}
	state.setHeaders = append(state.setHeaders, overwriteRequestHeader(providerAuth.Header, value))
	return nil
}

func appendProfileHeaders(headersOut *[]*core.HeaderValueOption, profile *config.ProviderProfile) {
	if profile == nil {
		return
	}
	for key, value := range profile.ExtraHeaders {
		*headersOut = append(*headersOut, overwriteRequestHeader(key, value))
	}
}

func overwriteRequestHeader(key, value string) *core.HeaderValueOption {
	return &core.HeaderValueOption{
		Header:       &core.HeaderValue{Key: key, RawValue: []byte(value)},
		AppendAction: core.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD,
	}
}

func setProviderRequestPath(
	headersOut *[]*core.HeaderValueOption,
	profile *config.ProviderProfile,
	format llmprotocol.WireFormat,
) {
	requestPath := requestWirePath(format)
	if profile != nil {
		if configured, err := profile.ResolveCreatePath(requestWireProtocol(format)); err == nil && configured != "" {
			requestPath = configured
		}
	}
	*headersOut = append(*headersOut, &core.HeaderValueOption{Header: &core.HeaderValue{
		Key: ":path", RawValue: []byte(requestPath),
	}})
}

func appendRoutingHeaders(headersOut *[]*core.HeaderValueOption, model string) {
	if model == "" {
		return
	}
	*headersOut = append(*headersOut, &core.HeaderValueOption{Header: &core.HeaderValue{
		Key: headers.VSRRouteModel, RawValue: []byte(model),
	}})
}

func appendContentLengthHeader(headersOut *[]*core.HeaderValueOption, bodyLength int) {
	*headersOut = append(*headersOut, &core.HeaderValueOption{Header: &core.HeaderValue{
		Key: "content-length", RawValue: []byte(fmt.Sprintf("%d", bodyLength)),
	}})
}

func (r *OpenAIRouter) applyDecisionHeaderMutations(state *routeHeaderState, ctx *RequestContext) {
	if ctx == nil {
		return
	}
	setHeaders, removeHeaders := r.buildHeaderMutations(ctx)
	state.setHeaders = append(state.setHeaders, setHeaders...)
	state.removeHeaders = append(state.removeHeaders, removeHeaders...)
	if ctx.VSRSelectedDecision != nil {
		r.runRequestExtensions(state, ctx)
	}
}

func buildRequestBodyContinueResponse(
	state *routeHeaderState,
	bodyMutation *ext_proc.BodyMutation,
	clearRouteCache bool,
) *ext_proc.ProcessingResponse {
	return &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
		RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{
			Status: ext_proc.CommonResponse_CONTINUE, ClearRouteCache: clearRouteCache,
			HeaderMutation: &ext_proc.HeaderMutation{
				SetHeaders: state.setHeaders, RemoveHeaders: state.removeHeaders,
			},
			BodyMutation: bodyMutation,
		}},
	}}
}

func (r *OpenAIRouter) getModelParams() map[string]config.ModelParams {
	if r == nil || r.Config == nil {
		return nil
	}
	return r.Config.ModelConfig
}
