package extproc

import (
	"errors"
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pluginruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

type dispatchCandidate struct {
	request       *preparedProviderRequest
	alternate     *providerDispatch
	view          *RequestContext
	fallbackInput *llmprotocol.Request
	// fallbackPrompt is the system prompt fallbackInput carries.
	fallbackPrompt *appliedSystemPrompt
}

func (r *OpenAIRouter) prepareAdmittedDispatch(dispatch *providerDispatch, ctx *RequestContext) (dispatchCandidate, dispatchAdmission, error) {
	if ctx.SemanticRequest == nil {
		prepared, err := r.materializePreparedProviderRequest(dispatch, ctx)
		return dispatchCandidate{request: prepared}, dispatchAdmission{}, err
	}
	base := *ctx
	var fallbackInput *llmprotocol.Request
	// The inputs below carry the primary's system prompt.
	fallbackPrompt := ctx.systemPromptApplied
	if dispatch.compressionPending && len(ctx.VSREligibleModelRefs) > 1 {
		// Keep the input before candidate-specific compression and masking.
		request, err := cloneSemanticRequestForReplay(ctx.SemanticRequest)
		if err != nil {
			return dispatchCandidate{}, dispatchAdmission{}, err
		}
		base.SemanticRequest = request
		ctx.maskingScans = make(maskingScanCache)
		if r.shouldAttemptFallback(ctx) {
			fallbackInput = request
		}
	} else if ctx.SemanticRequest.Sampling.AutomaticOutput {
		request := *ctx.SemanticRequest
		base.SemanticRequest = &request
		if r.shouldAttemptFallback(ctx) {
			// Masking has run. Keep this input before the model's render and compression.
			fallbackInput = &request
		}
	}
	ctx.projectionObservations = new([]func())
	prepared, admission, err := r.prepareFinalCandidate(dispatch, ctx)
	missingCompressionBudget := dispatch.compressionPending && errors.Is(err, selection.ErrNoEligibleCandidates)
	crowded := err == nil && r.crowdsOutputLimit(ctx, admission)
	if !isDispatchBudgetError(err) && !missingCompressionBudget && !crowded {
		return dispatchCandidate{request: prepared, fallbackInput: fallbackInput, fallbackPrompt: fallbackPrompt}, admission, err
	}
	if cancellation := selectionRequestContext(ctx).Err(); cancellation != nil {
		return dispatchCandidate{request: prepared}, admission, cancellation
	}
	var other dispatchCandidate
	otherAdmission, otherErr := admission, err
	otherAdmission.ExcludedCandidates = 1
	if dispatch.entrypoint != "" && ctx.VSRSelectedDecision != nil && !finalModelLocked(ctx) {
		other, otherAdmission, otherErr = r.prepareAlternateDispatch(dispatch, ctx, base, otherAdmission, err)
	}
	if crowded && (otherErr != nil || other.alternate == nil || r.crowdsOutputLimit(other.view, otherAdmission)) {
		// No other model holds the whole limit either, and a move would write
		// the prompt to another cache.
		return dispatchCandidate{request: prepared, fallbackInput: fallbackInput, fallbackPrompt: fallbackPrompt}, admission, nil
	}
	other.fallbackInput, other.fallbackPrompt = fallbackInput, fallbackPrompt
	return other, otherAdmission, otherErr
}

// prepareAlternateDispatch prepares, in the selector's order, the decision's
// first other candidate whose window holds the request with the client's whole
// output limit, else the one that has room for the most of it. err is why
// dispatch was refused, if it was.
func (r *OpenAIRouter) prepareAlternateDispatch(
	dispatch *providerDispatch, ctx *RequestContext, base RequestContext, admission dispatchAdmission, err error,
) (dispatchCandidate, dispatchAdmission, error) {
	var roomiest dispatchCandidate
	var roomiestAdmission dispatchAdmission
	var incompatible error
	if !isDispatchBudgetError(err) {
		incompatible = err
	}
	for _, ref := range ctx.dispatchSelection.OrderCandidates(ctx.VSREligibleModelRefs) {
		model := candidateModelIdentity(ref)
		isPrimary := model == dispatch.logicalModel && (ctx.VSRSelectedCandidate == nil ||
			selection.CandidateIdentity(ref) == selection.CandidateIdentity(*ctx.VSRSelectedCandidate))
		if isPrimary || !modelRefInEligibility(ref, ctx.VSRSelectedDecision.ModelRefs) ||
			ctx.VSRPolicyEligibleModelRefs != nil && !modelRefInEligibility(ref, ctx.VSRPolicyEligibleModelRefs) {
			continue
		}
		view := base
		view.projectionObservations = new([]func())
		view.ProtocolDiagnostics = slices.Clone(base.ProtocolDiagnostics)
		view.maskingScans = ctx.maskingScans
		view.VSRSelectedCandidate = &ref
		useReasoning := r.noteReasoningChoice(&view, ref)
		alternate, resolveErr := r.resolveProviderDispatchForCandidate(model, dispatch.decisionName, useReasoning, &view)
		if resolveErr != nil {
			return dispatchCandidate{}, admission, resolveErr
		}
		request, cloneErr := cloneSemanticRequestForReplay(base.SemanticRequest)
		if cloneErr != nil {
			return dispatchCandidate{}, admission, cloneErr
		}
		request.Model = alternate.upstreamModel
		request.Generation++
		bindProviderRequest(&view, alternate, request)
		view.structuredOutputPass = nil
		dispatch.restoreCaller(request)
		r.trackVSRDecision(&view, ctx.VSRSelectedCategory, dispatch.decisionName, model, useReasoning)
		r.applyDispatchReasoning(request, alternate, &view)
		// The request carries the primary's system prompt; this candidate's
		// model ref may set another.
		systemPrompt, promptErr := r.swapCandidateSystemPrompt(&view, request, base.systemPromptApplied, model)
		if promptErr != nil {
			return dispatchCandidate{}, admission, promptErr
		}
		view.systemPromptApplied = systemPrompt
		if _, policyErr := pluginruntime.ApplyRequestParams(request, r.dispatchRequestParams(&view)); policyErr != nil {
			return dispatchCandidate{}, admission, policyErr
		}
		alternate.compressionPending = dispatch.compressionPending
		candidateRequest, candidateAdmission, candidateErr := r.prepareFinalCandidate(alternate, &view)
		candidateAdmission.ExcludedCandidates = admission.ExcludedCandidates
		if isDispatchBudgetError(candidateErr) {
			candidateAdmission.ExcludedCandidates++
			admission, err = candidateAdmission, candidateErr
			continue
		}
		if candidateErr != nil {
			var protocolError *llmprotocol.ProtocolError
			if errors.Is(candidateErr, selection.ErrNoEligibleCandidates) || errors.As(candidateErr, &protocolError) && protocolError.Category == llmprotocol.ErrorUnsupportedFeature {
				admission.ExcludedCandidates++
				incompatible = fmt.Errorf("%w: an alternate cannot serve the final request", selection.ErrNoEligibleCandidates)
				continue
			}
			return dispatchCandidate{}, candidateAdmission, candidateErr
		}
		alternate.entrypoint = dispatch.entrypoint
		candidate := dispatchCandidate{request: candidateRequest, alternate: alternate, view: &view}
		if !r.crowdsOutputLimit(&view, candidateAdmission) {
			return candidate, candidateAdmission, nil
		}
		admission.ExcludedCandidates++
		if roomiest.alternate == nil || *candidateAdmission.ReservedOutputTokens > *roomiestAdmission.ReservedOutputTokens {
			roomiest, roomiestAdmission = candidate, candidateAdmission
		}
	}
	if roomiest.alternate != nil {
		return roomiest, roomiestAdmission, nil
	}
	if incompatible != nil {
		return dispatchCandidate{}, admission, incompatible
	}
	return dispatchCandidate{}, admission, err
}

// restoreCaller gives a request to another model the reasoning and the output limit
// that it came with: what was written for this one is no wish of the client's.
func (d *providerDispatch) restoreCaller(request *llmprotocol.Request) {
	request.ReasoningMode, request.ReasoningEffort = d.callerMode, d.callerEffort
	request.ReasoningDisplay, request.ReasoningBudgetTokens = d.callerDisplay, d.callerBudget
	request.ReasoningPrefixMismatch = d.callerPrefixMismatch
	request.Sampling.MaxOutputTokens = d.callerOutputLimit
}

// finalModelLocked reports whether no other candidate may take the request
// once its model is selected. A tool loop is locked to its model, but not to
// one just selected for it in place of the model it had.
func finalModelLocked(ctx *RequestContext) bool {
	if policy, ok := protectionLearningPolicyForContext(ctx); ok && policy.Mode == config.DecisionAdaptationModeApply && policy.HardLocked() {
		return true
	}
	pending := ctx.pendingSessionDecision
	if pending == nil {
		return false
	}
	replaced := pending.PreviousModel != "" && pending.PreviousModel != pending.SelectedModel
	return pending.ActiveToolLoop && !replaced || pending.Policy["hard_locked"] == true
}

func commitDispatchCandidate(ctx *RequestContext, dispatch *providerDispatch, candidate dispatchCandidate) {
	view, alternate := candidate.view, candidate.alternate
	model := alternate.logicalModel
	ctx.VSRSelectedCandidate = view.VSRSelectedCandidate
	bindProviderRequest(ctx, alternate, view.SemanticRequest)
	ctx.responseGroundingRequest = view.responseGroundingRequest
	ctx.Masking = view.Masking
	if ctx.VSRSelectedDecision.HasModelSystemPrompts() {
		ctx.systemPromptApplied = view.systemPromptApplied
		ctx.VSRInjectedSystemPrompt = view.systemPromptApplied != nil
	}
	ctx.projectionObservations = view.projectionObservations
	ctx.structuredOutputPass, ctx.ProtocolDiagnostics = view.structuredOutputPass, view.ProtocolDiagnostics
	ctx.VSRReasoningMode, ctx.VSRReasoningReason = view.VSRReasoningMode, view.VSRReasoningReason
	ctx.PromptCacheAction, ctx.PromptCacheReason = view.PromptCacheAction, view.PromptCacheReason
	ctx.PromptCacheInserted, ctx.PromptCachePreserved = view.PromptCacheInserted, view.PromptCachePreserved
	ctx.TraceContext = view.TraceContext
	ctx.copyDispatchCompression(view)
	ctx.PluginBackendModel = model
	ctx.VSRSelectionReasoning = "Final context admission selected an alternate candidate"
	if pending := ctx.pendingSessionDecision; pending != nil {
		pending.SelectedModel, pending.SelectedCandidate = view.VSRSelectedCandidate.Model, view.VSRSelectedCandidate
	}
	if ctx.InflightToken != 0 && ctx.InflightModel != model {
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightModel, ctx.InflightToken = model, inflight.Begin(model)
	}
	*dispatch = *alternate
}
