package extproc

import (
	"errors"
	"fmt"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// getReasoningInfoFromDecision extracts reasoning configuration from a decision for a specific model.
func (r *OpenAIRouter) getReasoningInfoFromDecision(
	decision *config.Decision,
	modelName string,
) (bool, string) {
	if decision == nil {
		return false, ""
	}
	for _, ref := range decision.ModelRefs {
		if r.modelRefMatchesCandidate(ref, modelName) {
			if ref.UseReasoning == nil {
				break
			}

			reasoningEffort := ""
			if *ref.UseReasoning {
				reasoningEffort = r.getReasoningEffort(decision, modelName)
			}
			logging.ComponentDebugEvent("extproc", "looper_reasoning_config_found", map[string]interface{}{
				"model":             modelName,
				"source":            "model_ref",
				"reasoning_enabled": *ref.UseReasoning,
				"reasoning_effort":  reasoningEffort,
			})
			return *ref.UseReasoning, reasoningEffort
		}
	}

	if r.Config == nil || r.Config.ModelConfig == nil {
		return false, ""
	}

	params, ok := r.Config.ModelConfig[modelName]
	if !ok || params.ReasoningFamily == "" {
		return false, ""
	}

	reasoningEffort := r.getReasoningEffort(decision, modelName)
	logging.ComponentDebugEvent("extproc", "looper_reasoning_config_found", map[string]interface{}{
		"model":            modelName,
		"source":           "model_params",
		"reasoning_family": params.ReasoningFamily,
		"reasoning_effort": reasoningEffort,
	})
	return true, reasoningEffort
}

// modifyRequestBodyForLooper modifies the request body for looper internal requests.
func (r *OpenAIRouter) modifyRequestBodyForLooper(
	request *llmprotocol.Request,
	modelName string,
	decisionName string,
	useReasoning bool,
	ctx *RequestContext,
) error {
	if request == nil {
		return fmt.Errorf("neutral looper request is unavailable")
	}
	changed := request.Model != modelName || request.Stream != ctx.ExpectStreamingResponse
	request.Model = modelName
	request.Stream = ctx.ExpectStreamingResponse

	if decisionName != "" {
		targetFormat, err := wireFormatForModel(r.Config.GetModelAPIFormat(modelName))
		if err != nil {
			return fmt.Errorf("resolve looper target format: %w", err)
		}
		changed = r.applySemanticReasoningMode(request, modelName, targetFormat, useReasoning, ctx.VSRSelectedDecision) || changed
		injected, err := r.addSemanticSystemPromptIfConfigured(request, decisionName, modelName, ctx)
		if err != nil {
			return fmt.Errorf("apply looper system instruction: %w", err)
		}
		changed = injected || changed
	}
	if changed {
		request.Generation++
	}
	return nil
}

// buildLooperBackendDispatchResponse sends internal Looper hops through the
// same provider boundary as ordinary requests.
func (r *OpenAIRouter) buildLooperBackendDispatchResponse(
	modelName string,
	decisionName string,
	useReasoning bool,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	dispatch, err := r.prepareProviderDispatch(ctx.SemanticRequest, modelName, "", false, ctx)
	if err != nil {
		if isDispatchBudgetError(err) {
			return r.respondSelectionRejected(ctx, modelName, err), nil
		}
		return nil, err
	}
	// Semantic decision mutations already ran for this hop. Keep their stage
	// controls for final provider adaptation without inserting the prompt again.
	dispatch.decisionName = decisionName
	dispatch.useReasoning = useReasoning
	response := r.buildProviderDispatchResponse(dispatch, ctx)
	if response.GetImmediateResponse() != nil {
		return response, nil
	}
	common := response.GetRequestBody().GetResponse()
	if common == nil {
		return r.createErrorResponse(500, "Failed to build provider dispatch"), nil
	}
	if common.HeaderMutation == nil {
		common.HeaderMutation = &ext_proc.HeaderMutation{}
	}
	common.HeaderMutation.RemoveHeaders = append(
		common.HeaderMutation.RemoveHeaders,
		providerBoundRemovals(ctx.identity)...,
	)
	return r.finalizeProviderDispatchResponse(dispatch, response, ctx)
}

// handleLooperInternalRequest handles requests from looper to extproc.
func (r *OpenAIRouter) handleLooperInternalRequest(
	modelName string,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	logging.ComponentDebugEvent("extproc", "looper_request_handled", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      modelName,
	})

	if ctx.SemanticRequest == nil {
		return r.createErrorResponse(400, "Invalid inference request"), nil
	}
	ctx.SemanticRequest.Model = modelName
	ctx.SemanticRequest.Generation++
	ctx.VSRSelectedModel = modelName
	ctx.RequestModel = modelName
	if validationErr := validateDynamoBackendPool(r.Config, modelName, ctx, ctx.ProtocolEnvelope); validationErr != nil {
		var protocolError *llmprotocol.ProtocolError
		if errors.As(validationErr, &protocolError) {
			copy := *protocolError
			ctx.ImmediateProtocolError = &copy
		}
		return r.createErrorResponse(400, validationErr.Error()), nil
	}
	return r.buildLooperBackendDispatchResponse(modelName, "", false, ctx)
}

// handleLooperInternalRequestWithPlugins handles looper internal requests with plugin execution.
func (r *OpenAIRouter) handleLooperInternalRequestWithPlugins(
	modelName string,
	ctx *RequestContext,
) (*ext_proc.ProcessingResponse, error) {
	r.hydrateLooperRoutingContext(ctx)
	decisionName := looperHopDecision(ctx)
	decision, fallback := r.resolveLooperDecision(modelName, decisionName, ctx)
	if fallback != nil {
		return fallback, nil
	}

	r.prepareLooperInternalContext(decisionName, decision, modelName, ctx)
	useReasoning, reasoningEffort := r.getReasoningInfoFromDecision(decision, modelName)
	if useReasoning {
		// The same rule the single-model path applies: a request that states no
		// reasoning preference and sets an output limit below
		// providers.defaults.reasoning_min_output_tokens would spend the whole
		// budget thinking, so this hop stages reasoning off instead.
		if reason := r.unstatedReasoningOffReason(ctx, modelName); reason != "" {
			useReasoning, reasoningEffort = false, ""
			ctx.VSRReasoningMode, ctx.VSRReasoningReason = "off", reason
		}
	}
	applyLooperReasoningContext(ctx, modelName, useReasoning, reasoningEffort)

	request, err := r.parseLooperRequestForPlugins(ctx)
	if err != nil {
		return r.createErrorResponse(400, "Invalid request body"), nil
	}

	if validationErr := validateDynamoBackendPool(
		r.Config,
		modelName,
		ctx,
		ctx.ProtocolEnvelope,
	); validationErr != nil {
		var protocolError *llmprotocol.ProtocolError
		if errors.As(validationErr, &protocolError) {
			copy := *protocolError
			ctx.ImmediateProtocolError = &copy
		}
		return r.createErrorResponse(400, validationErr.Error()), nil
	}
	if response := r.runLooperInternalPlugins(ctx, decisionName); response != nil {
		return response, nil
	}
	// Recovery follow-ups already carry uncompressed retrieved payloads and
	// the reserved retrieve tool. Re-compressing that hop fails closed on
	// vsr_context_retrieve injection.
	if !isContextRecoveryFollowupRequest(request) {
		compressionErr := r.applySemanticContextCompression(ctx, request)
		if compressionErr != nil {
			return r.createErrorResponse(
				500,
				"Context compression failed under fail_closed policy",
			), nil
		}
	}
	err = r.modifyRequestBodyForLooper(
		request,
		modelName,
		decisionName,
		useReasoning,
		ctx,
	)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "looper_request_modify_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      modelName,
			"decision":   decisionName,
			"error":      err.Error(),
		})
		return r.createErrorResponse(500, "Failed to process looper request"), nil
	}

	r.startLooperInternalReplay(ctx, modelName, decisionName)
	return r.buildLooperBackendDispatchResponse(modelName, decisionName, useReasoning, ctx)
}

func (r *OpenAIRouter) resolveLooperDecision(
	modelName string,
	decisionName string,
	ctx *RequestContext,
) (*config.Decision, *ext_proc.ProcessingResponse) {
	if decisionName == "" {
		logging.ComponentWarnEvent("extproc", "looper_decision_missing", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      modelName,
			"fallback":   "simple_routing",
		})
		response, _ := r.handleLooperInternalRequest(modelName, ctx)
		return nil, response
	}

	logging.ComponentDebugEvent("extproc", "looper_request_processing", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      modelName,
		"decision":   decisionName,
	})

	decision := r.looperDecisionForRoutingContext(ctx, decisionName)
	if decision != nil {
		return decision, nil
	}

	logging.ComponentWarnEvent("extproc", "looper_decision_not_found", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      modelName,
		"decision":   decisionName,
		"fallback":   "simple_routing",
	})
	response, _ := r.handleLooperInternalRequest(modelName, ctx)
	return nil, response
}

func (r *OpenAIRouter) prepareLooperInternalContext(
	decisionName string,
	decision *config.Decision,
	modelName string,
	ctx *RequestContext,
) {
	ctx.VSRSelectedDecision = decision
	ctx.VSRSelectedDecisionName = decisionName
	ctx.VSRSelectedModel = modelName
	ctx.RequestModel = modelName

	ctx.RouterReplayPluginConfig = r.effectiveReplayConfigForRequest(ctx, decision)
	if replayCfg := ctx.RouterReplayPluginConfig; replayCfg != nil {
		cfgCopy := *replayCfg
		ctx.RouterReplayPluginConfig = &cfgCopy
		logging.ComponentDebugEvent("extproc", "looper_router_replay_enabled", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   decisionName,
		})
	}
}

func applyLooperReasoningContext(
	ctx *RequestContext,
	modelName string,
	useReasoning bool,
	reasoningEffort string,
) {
	if useReasoning {
		ctx.VSRReasoningMode = "on"
		logging.ComponentDebugEvent("extproc", "looper_reasoning_enabled", map[string]interface{}{
			"request_id":       ctx.RequestID,
			"model":            modelName,
			"reasoning_effort": reasoningEffort,
		})
		return
	}

	ctx.VSRReasoningMode = "off"
}

func (r *OpenAIRouter) parseLooperRequestForPlugins(
	ctx *RequestContext,
) (*llmprotocol.Request, error) {
	if ctx == nil || ctx.SemanticRequest == nil {
		err := fmt.Errorf("neutral looper request is unavailable")
		requestID := ""
		if ctx != nil {
			requestID = ctx.RequestID
		}
		logging.ComponentErrorEvent("extproc", "looper_request_parse_failed", map[string]interface{}{
			"request_id": requestID,
			"error":      err.Error(),
		})
		return nil, err
	}
	snapshot := extractSemanticRequestSignalsWith(ctx.SemanticRequest, r.routingInputSelector())
	ctx.UserContent, ctx.RoutingInput = snapshot.UserContent, snapshot.RoutingInput
	return ctx.SemanticRequest, nil
}

func (r *OpenAIRouter) runLooperInternalPlugins(
	ctx *RequestContext,
	decisionName string,
) *ext_proc.ProcessingResponse {
	if response := r.handleFastResponse(ctx, decisionName); response != nil {
		return response
	}

	if response, shouldReturn := r.handleCaching(ctx, decisionName); shouldReturn {
		return response
	}

	return nil
}

func (r *OpenAIRouter) startLooperInternalReplay(
	ctx *RequestContext,
	modelName string,
	decisionName string,
) {
	ctx.RouterReplayID = ""
	// A hop's record opens before its dispatch, from a request that already
	// carries the reasoning controls the hop's decision wrote for its model.
	ctx.dispatchReasoningMode, ctx.dispatchReasoningEffort = "", ""
	if ctx.SemanticRequest != nil {
		ctx.dispatchReasoningEffort = ctx.SemanticRequest.ReasoningEffort
	}
	if decisionName != "" && r.getModelReasoningFamily(modelName) != nil {
		ctx.dispatchReasoningMode = ctx.VSRReasoningMode
	}
	r.startRouterReplay(ctx, looperHopLabel(ctx.VSRSelectedDecision), modelName, decisionName)
	// A hop's usage and price belong to the request that made it, whose
	// record counts the call; this one says so rather than reading as unpriced.
	r.writeRouterReplayUsageCost(ctx, routerreplay.UsageCost{
		CostAccounting: &store.CostAccounting{UnpricedReason: store.UnpricedCountedInParent},
	})
}

// looperHopLabel is what a hop's record names as its requested model, since
// no client asked for one: the algorithm of the decision that made the call.
func looperHopLabel(decision *config.Decision) string {
	if decision == nil || decision.Algorithm == nil || decision.Algorithm.Type == "" {
		return "Looper"
	}
	return config.DecisionAlgorithmDisplayName(decision.Algorithm.Type)
}
