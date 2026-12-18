package extproc

import (
	"strings"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/consts"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

type requestDecisionState struct {
	decisionName      string
	reasoningDecision entropy.ReasoningDecision
	selectedModel     string
}

// handleRequestBody processes the request body.
//
// The ingress codec decodes the wire request once into the neutral protocol
// contract used by routing, plugins, backend dispatch, and accounting.
func (r *OpenAIRouter) handleRequestBody(
	v *ext_proc.ProcessingRequest_RequestBody,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	ctx.ProcessingStartTime = time.Now()
	// A Videos status, content or delete call carries no body: the header stage
	// already decoded its route from the id, so there is nothing to decode and
	// nothing to route.
	if ctx.videosRoute != "" {
		ctx.SemanticRequest = &llmprotocol.Request{Generation: 1, Model: ctx.videosRoute}
		return continueRequestBodyResponse(), nil
	}
	requestBody := v.RequestBody.GetBody()
	if isCountTokensRequest(ctx) {
		requestBody = withCountTokensOutputLimit(requestBody)
	}
	request, earlyResponse := r.prepareProtocolRequest(requestBody, ctx)
	if earlyResponse != nil {
		return earlyResponse, nil
	}
	snapshot, err := r.extractRequestSignalSnapshot(ctx)
	if validationResp := r.validationResponseFromRequestError(err); validationResp != nil {
		return validationResp, nil
	}
	if err != nil {
		return nil, err
	}

	originalModel := r.routeUnservedModel(strings.TrimSpace(snapshot.Model), ctx)
	if rejected := r.listenerModelRejection(originalModel, ctx); rejected != nil {
		return rejected, nil
	}
	if isCountTokensRequest(ctx) {
		// Token budgets admit a count by its input, as they admit a turn.
		applyRequestContextEstimate(snapshot, ctx)
		return r.handleCountTokens(request, originalModel, ctx)
	}
	if ctx.RequestModel == "" {
		ctx.RequestModel = originalModel
	}
	if r.isLooperRequest(ctx) {
		logging.ComponentDebugEvent("extproc", "looper_internal_request_detected", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      originalModel,
		})
		return r.handleLooperInternalRequestWithPlugins(originalModel, ctx)
	}
	ctx.UserContent = snapshot.UserContent
	observeRoutingInput(ctx, snapshot.RoutingInput)
	ctx.RequestImageURL = snapshot.FirstImageURL
	ctx.RequestAudio = snapshot.FirstAudio

	decisionState, earlyResponse := r.runRequestPreRoutingStages(originalModel, request, snapshot, ctx)
	if refused := r.delegatedCredentialRefusal(ctx); refused != nil {
		return refused, nil
	}
	if earlyResponse != nil {
		return earlyResponse, nil
	}
	request, earlyResponse, err = r.prepareRequestForModelRouting(request, snapshot.UserContent, ctx)
	if earlyResponse != nil {
		return earlyResponse, nil
	}
	if validationResp := r.validationResponseFromRequestError(err); validationResp != nil {
		return validationResp, nil
	}
	if err != nil {
		return nil, err
	}
	captureRequestDemand(ctx, requestDemandStagePostContext, request, decisionState.selectedModel)
	return r.handleModelRoutingWithPersonalizedCache(
		request,
		originalModel,
		decisionState,
		ctx,
	)
}

func (r *OpenAIRouter) handleModelRoutingWithPersonalizedCache(
	request *llmprotocol.Request,
	originalModel string,
	decisionState requestDecisionState,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	if response, hit := r.lookupPersonalizedExactCache(ctx, decisionState.decisionName, decisionState.selectedModel); hit {
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightToken = 0
		return response, nil
	}
	return r.handleModelRouting(
		request,
		originalModel,
		decisionState.decisionName,
		decisionState.reasoningDecision,
		decisionState.selectedModel,
		ctx,
	)
}

// continueRequestBodyResponse forwards a request body the Router has no reason
// to change.
func continueRequestBodyResponse() *ext_proc.ProcessingResponse {
	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_RequestBody{
			RequestBody: &ext_proc.BodyResponse{
				Response: &ext_proc.CommonResponse{Status: ext_proc.CommonResponse_CONTINUE},
			},
		},
	}
}

// handleModelRouting handles model selection and routing logic
// decisionName, reasoningDecision, and selectedModel are pre-computed from ProcessRequest
func (r *OpenAIRouter) handleModelRouting(request *llmprotocol.Request, originalModel string, decisionName string, reasoningDecision entropy.ReasoningDecision, selectedModel string, ctx *RequestContext) (*ext_proc.ProcessingResponse, error) {
	if rejected := r.imagesEntryRejection(ctx); rejected != nil {
		return rejected, nil
	}
	if rejected := r.videosEntryRejection(ctx); rejected != nil {
		return rejected, nil
	}
	if changed, err := r.applyPreDispatchToolsPolicy(ctx); err != nil {
		return nil, err
	} else if changed {
		logging.ComponentDebugEvent("extproc", "pre_dispatch_tools_policy_applied", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   decisionName,
		})
	}
	captureRequestDemand(ctx, requestDemandStagePostToolPolicy, request, selectedModel)
	isEntrypoint := ctx.Routing.SelectedRecipe() != nil
	executesLooper := r.routeExecutesLooper(ctx)
	if !isEntrypoint && !executesLooper && !r.usesExternalGatewayDispatch(originalModel) {
		if unavailable := r.unavailableModelResponse(originalModel, ctx); unavailable != nil {
			return unavailable, nil
		}
	}
	if !isEntrypoint {
		return r.handleSpecifiedModelRouting(request, originalModel, decisionName, ctx)
	}
	return r.handleEntrypointRouting(
		request,
		originalModel,
		decisionName,
		reasoningDecision,
		selectedModel,
		ctx,
		continueRequestBodyResponse(),
	)
}

func (r *OpenAIRouter) routeExecutesLooper(ctx *RequestContext) bool {
	if r == nil || r.Config == nil {
		return false
	}
	return ctx != nil && r.shouldUseLooper(ctx.VSRSelectedDecision)
}

func (r *OpenAIRouter) handleEntrypointRouting(
	request *llmprotocol.Request,
	originalModel string,
	decisionName string,
	reasoningDecision entropy.ReasoningDecision,
	selectedModel string,
	ctx *RequestContext,
	response *ext_proc.ProcessingResponse,
) (*ext_proc.ProcessingResponse, error) {
	if r.shouldUseLooper(ctx.VSRSelectedDecision) {
		logging.ComponentDebugEvent("extproc", "looper_execution_selected", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   ctx.VSRSelectedDecision.Name,
			"algorithm":  ctx.VSRSelectedDecision.Algorithm.Type,
		})
		// Looper execution uses the same selected-decision contract as a
		// single-Model Entrypoint path.
		ctx.VSRSelectedDecisionName = ctx.VSRSelectedDecision.Name
		return r.handleLooperExecution(ctx.TraceContext, request, ctx.VSRSelectedDecision, ctx)
	}
	if selectedModel != "" {
		return r.handleEntrypointModelRouting(request, originalModel, decisionName, reasoningDecision, selectedModel, ctx)
	}

	logging.ComponentWarnEvent("extproc", "entrypoint_routing_no_selection", map[string]interface{}{
		"request_id": ctx.RequestID,
		"code":       routingFailureNoRoute.code,
		"model":      originalModel,
		"recipe":     ctx.Routing.RecipeName(),
		"decision":   decisionName,
		"reason":     "the Entrypoint selected no model",
	})
	metrics.RecordRequestError(originalModel, "no_model_selected")
	return r.routingFailureResponse(ctx, routingFailureNoRoute), nil
}

// handleEntrypointModelRouting dispatches the Model selected by a Recipe.
func (r *OpenAIRouter) handleEntrypointModelRouting(request *llmprotocol.Request, originalModel string, decisionName string, reasoningDecision entropy.ReasoningDecision, selectedModel string, ctx *RequestContext) (*ext_proc.ProcessingResponse, error) {
	logging.ComponentDebugEvent("extproc", "entrypoint_model_routing_selected", map[string]interface{}{
		"request_id":     ctx.RequestID,
		"original_model": originalModel,
		"decision":       decisionName,
		"selected_model": selectedModel,
	})

	matchedModel := selectedModel

	if matchedModel == originalModel || matchedModel == "" {
		ctx.RequestModel = originalModel
		dispatch, err := r.prepareProviderDispatch(
			request, originalModel, decisionName, reasoningDecision.UseReasoning, ctx,
		)
		if err != nil {
			return r.providerPreparationFailure(err, originalModel, ctx)
		}
		response := r.buildProviderDispatchResponse(dispatch, ctx)
		r.applyToolsPlugin(request, response, ctx)
		finalized, err := r.finalizeProviderDispatchResponse(dispatch, response, ctx)
		if err != nil {
			return nil, err
		}
		// A rejected request (an immediate response) never goes upstream, so it is
		// not mirrored to the shadow model either.
		if finalized.GetImmediateResponse() == nil {
			r.dispatchShadowIfConfigured(ctx, dispatch)
		}
		return finalized, nil
	}

	r.trackVSRDecision(ctx, ctx.VSRSelectedCategory, decisionName, matchedModel, reasoningDecision.UseReasoning)
	dispatch, err := r.prepareModelDispatch(
		request, matchedModel, decisionName, reasoningDecision.UseReasoning, originalModel, ctx,
	)
	if err != nil {
		return r.providerPreparationFailure(err, originalModel, ctx)
	}

	response := buildRequestBodyContinueResponse(&routeHeaderState{}, nil, false)

	// Persist the final dispatch demand, including automatic output resolved
	// below. Defer also preserves a record when finalization fails or panics;
	// Process owns its terminal lifecycle and response headers run afterwards.
	//
	// The shadow goes out from here too. Its job copies ctx.RouterReplayID when
	// the job is built, and a job built before the record exists carries an
	// empty one, which makes every shadow outcome drop silently.
	dispatched := false
	defer func() {
		r.startRouterReplay(ctx, originalModel, dispatch.logicalModel, decisionName)
		if dispatched {
			r.dispatchShadowIfConfigured(ctx, dispatch)
		}
	}()

	// Handle tool selection
	r.applyToolsPlugin(request, response, ctx)
	response, err = r.finalizeProviderDispatchResponse(dispatch, response, ctx)
	if err != nil {
		return nil, err
	}
	// An immediate response rejects the request, so there is nothing to mirror.
	dispatched = response.GetImmediateResponse() == nil
	if dispatched {
		reasoningDecision.UseReasoning = dispatch.useReasoning
		r.recordRoutingDecision(ctx, decisionName, originalModel, dispatch.logicalModel, reasoningDecision)
		metrics.RecordModelRouting(originalModel, dispatch.logicalModel)
		r.logRoutingDecision(ctx, "entrypoint_routing", originalModel, dispatch.logicalModel, decisionName, reasoningDecision.UseReasoning)
	}

	// Record routing latency
	r.recordRoutingLatency(ctx)

	return response, nil
}

// handleSpecifiedModelRouting handles routing for explicitly specified models
func (r *OpenAIRouter) handleSpecifiedModelRouting(request *llmprotocol.Request, originalModel string, decisionName string, ctx *RequestContext) (*ext_proc.ProcessingResponse, error) {
	logging.ComponentDebugEvent("extproc", "specified_model_routing_selected", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      originalModel,
	})
	if r.usesExternalGatewayDispatch(originalModel) {
		return r.handleExternalGatewayModelRouting(request, originalModel, ctx)
	}

	// Reject models that are not configured. Without this guard an unknown
	// model is forwarded with no resolvable backend credential and surfaces as
	// a misleading upstream "401 No api key" instead of a clear client error.
	if unavailable := r.unavailableModelResponse(originalModel, ctx); unavailable != nil {
		return unavailable, nil
	}

	// Concrete backend models bypass every recipe-local signal, decision, and
	// plugin. They still use shared provider/backend infrastructure.
	ctx.VSRSelectedDecisionName = decisionName
	ctx.VSRSelectedModel = originalModel
	ctx.VSRReasoningMode = "off" // Concrete Models do not use Recipe reasoning mode by default.

	dispatch, err := r.prepareProviderDispatch(request, originalModel, "", false, ctx)
	if err != nil {
		return r.providerPreparationFailure(err, originalModel, ctx)
	}
	response := r.buildProviderDispatchResponse(dispatch, ctx)

	// Log routing decision
	r.logRoutingDecision(ctx, "model_specified", originalModel, originalModel, decisionName, false)

	// Capture the final dispatch demand for pinned Models too, retaining a
	// record on finalization failure before Process handles the terminal state.
	defer r.startRouterReplay(ctx, originalModel, originalModel, decisionName)

	// Handle tool selection
	r.applyToolsPlugin(request, response, ctx)
	response, err = r.finalizeProviderDispatchResponse(dispatch, response, ctx)
	if err != nil {
		return nil, err
	}

	// Record routing latency
	r.recordRoutingLatency(ctx)

	return response, nil
}

func (r *OpenAIRouter) providerPreparationFailure(err error, model string, ctx *RequestContext) (*ext_proc.ProcessingResponse, error) {
	if isDispatchBudgetError(err) {
		return r.respondSelectionRejected(ctx, model, err), nil
	}
	return r.imageFileDispatchFailure(err, ctx)
}

func (r *OpenAIRouter) unavailableModelResponse(
	model string,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if r != nil && r.Config.RoutesModelToBackend(model) {
		return nil
	}
	requestID := ""
	if ctx != nil {
		requestID = ctx.RequestID
	}
	failure := modelNotFoundFailure(model)
	logging.ComponentWarnEvent("extproc", "specified_model_not_found", map[string]interface{}{
		"request_id": requestID,
		"code":       failure.code,
		"model":      model,
	})
	// The name is client text: a label per name would grow without bound.
	metrics.RecordRequestError(consts.UnknownLabel, failure.code)
	return r.routingFailureResponse(ctx, failure)
}
