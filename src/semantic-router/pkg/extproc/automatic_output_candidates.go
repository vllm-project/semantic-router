package extproc

import (
	"errors"
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func decisionDeclaresAutomaticOutput(decision *config.Decision) bool {
	if decision == nil {
		return false
	}
	if params := decision.GetRequestParamsConfig(); params != nil && params.DefaultMaxTokens.IsAuto() {
		return true
	}
	for i := range decision.ModelRefs {
		if params := decision.EffectiveRequestParams(&decision.ModelRefs[i]); params != nil && params.DefaultMaxTokens.IsAuto() {
			return true
		}
	}
	return false
}

func candidateUsesAutomaticOutput(request *llmprotocol.Request, decision *config.Decision, ref *config.ModelRef) bool {
	if request == nil {
		return false
	}
	if request.Sampling.AutomaticOutput {
		return true
	}
	if decision == nil {
		return false
	}
	params := decision.EffectiveRequestParams(ref)
	if params == nil || !params.DefaultMaxTokens.IsAuto() {
		return false
	}
	if request.Sampling.MaxOutputTokens == nil {
		return true
	}
	// Request params remove blocked fields before applying defaults. Recognize
	// that policy here without mutating ingress; EffectiveCandidateRequestForRef
	// still validates and applies the complete policy before any provider render.
	for _, field := range params.BlockedParams {
		switch strings.TrimSpace(field) {
		case "max_tokens", "max_completion_tokens", "max_output_tokens":
			return true
		}
	}
	return false
}

func decisionUsesAutomaticOutput(request *llmprotocol.Request, decision *config.Decision) bool {
	if request == nil || decision == nil {
		return false
	}
	if candidateUsesAutomaticOutput(request, decision, nil) {
		return true
	}
	for i := range decision.ModelRefs {
		if candidateUsesAutomaticOutput(request, decision, &decision.ModelRefs[i]) {
			return true
		}
	}
	return false
}

// prepareAutomaticCandidates preserves the full input whenever any candidate
// fits. Only a provider-confirmed overflow of the entire pool can activate the
// operator's existing compression policy. A failed renderer never means overflow.
func (r *OpenAIRouter) prepareAutomaticCandidates(ctx *RequestContext, refs []config.ModelRef) error {
	for attempt := 0; attempt < 2; attempt++ {
		demands, overflows, err := r.renderAutomaticCandidates(ctx, refs)
		if err != nil {
			return err
		}
		if len(demands) > 0 {
			ctx.AutomaticCandidateDemands = demands
			return nil
		}
		if len(overflows) == 0 {
			return automaticOutputUnsupported("at least one compatible configured candidate")
		}
		cfg := contextOverflowConfig(r.Config, ctx)
		if attempt > 0 || cfg == nil {
			return overflowBudgetError("The provider-rendered input exceeds every candidate's context window")
		}
		model, available := "", 0
		for _, ref := range overflows {
			budget := r.automaticOverflowInputBudget(ref.Model, cfg)
			if budget > available {
				model, available = ref.Model, budget
			}
		}
		if available <= 0 {
			return overflowBudgetError("The configured compression reserve leaves no usable input capacity")
		}
		if err := r.applyContextOverflow(ctx, ctx.SemanticRequest, cfg, ctx.VSRSelectedDecision, model, available); err != nil {
			return err
		}
	}
	return overflowBudgetError("The compressed input still exceeds the provider context window")
}

func (r *OpenAIRouter) renderAutomaticCandidates(ctx *RequestContext, refs []config.ModelRef) (map[selection.CandidateID]selection.CandidateDemand, []config.ModelRef, error) {
	demands := make(map[selection.CandidateID]selection.CandidateDemand, len(refs))
	overflow := []config.ModelRef{}
	for _, ref := range refs {
		if err := selectionRequestContext(ctx).Err(); err != nil {
			return nil, nil, err
		}
		view, err := selection.EffectiveCandidateRequestForRef(ctx.SemanticRequest, ctx.VSRSelectedDecision, &ref)
		if err != nil {
			return nil, nil, err
		}
		if !view.Sampling.AutomaticOutput {
			format, formatErr := wireFormatForModel(r.Config.GetModelAPIFormat(ref.Model))
			if formatErr != nil {
				continue
			}
			projected, projErr := r.projectCandidateRequest(ctx, ref, view, ctx.VSRSelectedDecision, format)
			if projErr != nil {
				continue
			}
			demand := selection.DemandForRequest(&projected)
			if demandErr := r.validateModelDemand(r.candidateRequirements(ctx), ref.Model, demand); demandErr != nil {
				continue
			}
			demands[selection.CandidateIdentity(ref)] = demand
			continue
		}
		// Preserve the existing capability/known-metadata filter before the
		// provider call. A one-token minimum tests admission, not a forecast.
		admission := selection.DemandForRequest(view)
		admission.InputTokens = 0
		admission.MaxOutputTokens = llmprotocol.Int64(1)
		if admissionErr := r.validateModelDemand(r.candidateRequirements(ctx), ref.Model, admission); admissionErr != nil {
			continue
		}
		if ref.LoRAName != "" {
			return nil, nil, automaticOutputUnsupported("a non-LoRA single-backend candidate")
		}
		useReasoning := ref.UseReasoning != nil && *ref.UseReasoning
		dispatch, err := r.resolveProviderDispatch(ref.Model, ctx.VSRSelectedDecision.Name, useReasoning)
		if err != nil {
			return nil, nil, err
		}
		if err := r.resolveAutomaticOutput(view, dispatch, ctx); err != nil {
			var budget *selection.RequestBudgetError
			if errors.As(err, &budget) && budget.Code == "context_length_exceeded" {
				overflow = append(overflow, ref)
				continue
			}
			return nil, nil, err
		}
		if err := selectionRequestContext(ctx).Err(); err != nil {
			return nil, nil, err
		}
		demand := selection.DemandForRequest(view)
		if err := r.validateModelDemand(r.candidateRequirements(ctx), ref.Model, demand); err != nil {
			continue
		}
		demands[selection.CandidateIdentity(ref)] = demand
	}
	return demands, overflow, nil
}

func (r *OpenAIRouter) automaticOverflowInputBudget(model string, cfg *config.ContextPluginConfig) int {
	params := r.Config.ModelConfig[model]
	reserve := 1
	if cfg.Budget != nil && cfg.Budget.ReserveOutputTokens != nil && !cfg.Budget.ReserveOutputTokens.Auto {
		reserve = max(reserve, cfg.Budget.ReserveOutputTokens.Value)
	}
	return max(0, params.ContextWindowSize-reserve)
}

func (r *OpenAIRouter) automaticEligibleRefs(refs []config.ModelRef, ctx *RequestContext) ([]config.ModelRef, error) {
	if ctx.AutomaticCandidateDemands == nil {
		if err := r.prepareAutomaticCandidates(ctx, refs); err != nil {
			return nil, err
		}
	}
	eligible := make([]config.ModelRef, 0, len(refs))
	for _, ref := range refs {
		if _, ok := ctx.AutomaticCandidateDemands[selection.CandidateIdentity(ref)]; ok {
			eligible = append(eligible, ref)
		}
	}
	if len(eligible) == 0 {
		return nil, fmt.Errorf("%w: no candidate has a provider-rendered output budget", selection.ErrNoEligibleCandidates)
	}
	ctx.VSREligibleModelRefs = cloneModelRefs(eligible)
	ctx.VSRPolicyEligibleModelRefs = cloneModelRefs(eligible)
	return eligible, nil
}

func (r *OpenAIRouter) compressAutomaticOverflow(ctx *RequestContext, request *llmprotocol.Request, dispatch *providerDispatch, overflow error) error {
	cfg := contextOverflowConfig(r.Config, ctx)
	if cfg == nil {
		return overflow
	}
	model := dispatch.effectiveBackendModel()
	available := r.automaticOverflowInputBudget(model, cfg)
	if available <= 0 {
		return overflow
	}
	generation := request.Generation
	if err := r.applyContextOverflow(ctx, request, cfg, nil, model, available); err != nil {
		return err
	}
	if request.Generation == generation {
		return overflow
	}
	return nil
}
