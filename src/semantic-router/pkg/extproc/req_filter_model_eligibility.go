package extproc

import (
	"errors"
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

var errNoContextEligibleDecisionModel = errors.New("no decision model can satisfy the request context")

// contextEligibleModelRefs applies only contracts that can be established from
// local configuration. Missing or zero context-window metadata remains
// eligible so a partial inventory does not turn into an accidental outage.
// The request's byte bound and the Router's count decide a model's window;
// the estimate decides only where they say nothing. Without a request (a
// preview), the estimate decides.
func (r *OpenAIRouter) contextEligibleModelRefs(
	ctx *RequestContext,
	refs []config.ModelRef,
	contextTokens int,
) (eligible []config.ModelRef, excluded int) {
	if len(refs) == 0 {
		return nil, 0
	}
	eligible = make([]config.ModelRef, 0, len(refs))
	for _, ref := range refs {
		if r.modelRefExceedsContextWindow(ctx, ref, contextTokens) {
			excluded++
			continue
		}
		eligible = append(eligible, ref)
	}
	return eligible, excluded
}

// contextEligibleDecisionModelRefs filters a decision's candidates by their
// windows. It refuses only when the Router's count rules out every candidate
// beyond its window's margin: one that only the estimate rules out stays when
// nothing else can serve.
func (r *OpenAIRouter) contextEligibleDecisionModelRefs(
	refs []config.ModelRef,
	decisionName string,
	contextTokens int,
	minimum int,
	ctx *RequestContext,
) ([]config.ModelRef, error) {
	eligible, excluded := r.contextEligibleModelRefs(ctx, refs, contextTokens)
	if excluded > 0 {
		if fallback, fallbackExcluded, ok := r.reserveFallbackModelRefs(refs, eligible, contextTokensWithoutReserves(ctx, contextTokens), minimum, ctx); ok {
			dropContextReserves(ctx, decisionName)
			eligible, excluded, contextTokens = fallback, fallbackExcluded, ctx.VSRContextTokenCount
		}
	}
	if excluded > 0 && r.capableModelRefCount(eligible, ctx) < minimum {
		eligible = r.keepUnprovenContextModels(ctx, refs, eligible, contextTokens, minimum, decisionName)
		excluded = len(refs) - len(eligible)
	}
	if len(eligible) == 0 && excluded > 0 {
		if refusal := r.contextLengthRefusal(ctx, modelRefNames(refs), contextTokens, fmt.Sprintf("decision %q", decisionName)); refusal != nil {
			return nil, refusal
		}
		return nil, fmt.Errorf(
			"%w: decision %q requires %d request tokens but every configured candidate has a smaller context window",
			errNoContextEligibleDecisionModel,
			decisionName,
			contextTokens,
		)
	}
	r.dropReservesTheCountOverrules(ctx, modelRefNames(eligible), decisionName)
	ctx.VSREligibleModelRefs = cloneModelRefs(eligible)
	if excluded > 0 && !ctx.contextPreview {
		logging.ComponentEvent("extproc", "decision_models_context_filtered", map[string]interface{}{
			"request_id":          ctx.RequestID,
			"decision":            decisionName,
			"context_tokens":      contextTokens,
			"excluded_candidates": excluded,
			"eligible_candidates": len(eligible),
		})
	}
	return eligible, nil
}

// The estimate keeps conservative reserves (llmprotocol.InputEstimate
// ReserveTokens) so that candidates are chosen safely, but a reserve is no
// evidence that a request does not fit. A refusal rests on the estimate
// without reserves, and when a decision has to fall back to that count, the
// request continues with it.
func contextTokensWithoutReserves(ctx *RequestContext, contextTokens int) int {
	return max(0, contextTokens-ctx.VSRContextReserveTokens)
}

// reserveFallbackModelRefs is the window filter's fallback, shared by routing
// and eval: when the conservative count leaves fewer capable candidates than
// the decision needs, it returns the refs the count without reserves admits,
// provided they hold more capable candidates.
func (r *OpenAIRouter) reserveFallbackModelRefs(
	refs, eligible []config.ModelRef,
	withoutReserves, minimum int,
	ctx *RequestContext,
) ([]config.ModelRef, int, bool) {
	usable := r.capableModelRefCount(eligible, ctx)
	if usable >= minimum {
		return nil, 0, false
	}
	fallback, excluded := r.contextEligibleModelRefs(ctx, refs, withoutReserves)
	if r.capableModelRefCount(fallback, ctx) <= usable {
		return nil, 0, false
	}
	return fallback, excluded, true
}

// capableModelRefCount counts the distinct candidates, as the minimum check
// counts them, that also declare what the request needs on the request the
// capability filter checks, so the fallback does not keep a model that
// filter drops while excluding one that would serve.
func (r *OpenAIRouter) capableModelRefCount(refs []config.ModelRef, ctx *RequestContext) int {
	request, err := r.selectionCapabilityRequest(ctx)
	if err != nil || request == nil {
		return distinctModelRefCount(refs)
	}
	requirements := r.candidateRequirements(ctx)
	capable := make([]config.ModelRef, 0, len(refs))
	for _, ref := range refs {
		if r.candidateCapabilityMismatch(ctx, ref, request, ctx.VSRSelectedDecision, requirements, ctx.AutomaticCandidateDemands, contextReservesCounted(ctx)) == nil {
			capable = append(capable, ref)
		}
	}
	return distinctModelRefCount(capable)
}

// distinctModelRefCount counts candidates by model and LoRA.
func distinctModelRefCount(refs []config.ModelRef) int {
	seen := make(map[string]struct{}, len(refs))
	for _, ref := range refs {
		if model := strings.TrimSpace(ref.Model); model != "" {
			seen[model+"\x00"+strings.TrimSpace(ref.LoRAName)] = struct{}{}
		}
	}
	return len(seen)
}

// contextReservesCounted reports whether checks after the window filter still
// count the estimate's reserves, which they do until a fallback drops them.
func contextReservesCounted(ctx *RequestContext) bool {
	return ctx != nil && ctx.VSRContextReserveTokens > 0
}

// candidateSelectionDemand is the demand live selection scores candidates on.
// It counts reserves exactly when the eligibility filters still do, so
// selection and preview rank on the count the filters used.
func candidateSelectionDemand(ctx *RequestContext, decision *config.Decision) selection.CandidateDemand {
	demand, _ := selection.EffectiveCandidateDemand(ctx.SemanticRequest, decision)
	if !contextReservesCounted(ctx) {
		demand = demand.WithoutReserves()
	}
	return demand
}

// minimumContextCandidates is how many candidates a decision needs to keep
// before the window filter falls back to the count without reserves.
func minimumContextCandidates(decision *config.Decision) int {
	if decision != nil && decision.Algorithm != nil && decision.Algorithm.MinimumCandidates > 1 {
		return decision.Algorithm.MinimumCandidates
	}
	return 1
}

// dropReservesTheCountOverrules drops the estimate's reserves once models
// that serve the request have windows that only the reserves put the
// estimate above: the window check found those models fitting, as the window
// filter drops the reserves when the estimate without them admits a
// candidate.
func (r *OpenAIRouter) dropReservesTheCountOverrules(ctx *RequestContext, models []string, decisionName string) {
	if !contextReservesCounted(ctx) {
		return
	}
	withoutReserves := contextTokensWithoutReserves(ctx, ctx.VSRContextTokenCount)
	for _, model := range models {
		if window := r.contextWindowSize(model); window > 0 && ctx.VSRContextTokenCount > window && withoutReserves <= window {
			dropContextReserves(ctx, decisionName)
			return
		}
	}
}

func dropContextReserves(ctx *RequestContext, decisionName string) {
	if !ctx.contextPreview {
		logging.ComponentEvent("extproc", "context_reserves_dropped", map[string]interface{}{
			"request_id":     ctx.RequestID,
			"decision":       decisionName,
			"context_tokens": ctx.VSRContextTokenCount,
			"reserve_tokens": ctx.VSRContextReserveTokens,
		})
	}
	ctx.VSRContextTokenCount = contextTokensWithoutReserves(ctx, ctx.VSRContextTokenCount)
	ctx.VSRContextReserveTokens = 0
}

func (r *OpenAIRouter) modelRefExceedsContextWindow(ctx *RequestContext, ref config.ModelRef, contextTokens int) bool {
	return r.modelExceedsContextWindow(ctx, ref.Model, contextTokens)
}

// decisionRouteActionDestination resolves a matched decision's route action.
// The action is terminal: the destination, or an eligible decision candidate
// when the destination cannot satisfy the request context, its output limit
// included, overrides a caller-pinned model so a detected prompt attack can
// never fall back to the caller's choice. With no eligible safe model at all
// the request fails closed.
func (r *OpenAIRouter) decisionRouteActionDestination(
	decision *config.Decision,
	ctx *RequestContext,
) (string, bool, error) {
	if decision == nil || decision.Action == nil ||
		decision.Action.Type != config.DecisionActionRoute {
		return "", false, nil
	}
	destination := strings.TrimSpace(decision.Action.Destination)
	if destination == "" {
		return "", false, nil
	}
	if decisionUsesAutomaticOutput(ctx.SemanticRequest, decision) {
		refs := append([]config.ModelRef{{Model: destination}}, decision.ModelRefs...)
		eligible, err := r.automaticEligibleRefs(refs, ctx)
		if err != nil {
			return "", false, err
		}
		return eligible[0].Model, true, nil
	}
	if requirements := r.candidateRequirements(ctx); selection.CandidateRequirementsEnabled(requirements) {
		refs := append([]config.ModelRef{{Model: destination}}, decision.ModelRefs...)
		eligible, err := r.eligibleRequestModelRefs(requirements, refs, ctx.SemanticRequest, decision, 1, ctx)
		if err != nil {
			return "", false, err
		}
		return eligible[0].Model, true, nil
	}
	model, err := r.routeActionModelForInput(decision, destination, ctx)
	if err != nil {
		return "", false, err
	}
	model = r.routeActionModelForOutput(decision, model, ctx)
	if model == destination {
		logging.ComponentEvent("extproc", "route_action_applied", map[string]interface{}{
			"request_id":  ctx.RequestID,
			"decision":    decision.Name,
			"destination": destination,
		})
	}
	return model, true, nil
}

// routeActionModelForInput is the destination, or the decision candidate that
// replaces it when its window cannot hold the request's input.
func (r *OpenAIRouter) routeActionModelForInput(
	decision *config.Decision,
	destination string,
	ctx *RequestContext,
) (string, error) {
	if !r.modelExceedsContextWindow(ctx, destination, ctx.VSRContextTokenCount) {
		r.dropReservesTheCountOverrules(ctx, []string{destination}, decision.Name)
		return destination, nil
	}
	eligible, _ := r.contextEligibleModelRefs(ctx, decision.ModelRefs, ctx.VSRContextTokenCount)
	if len(eligible) > 0 {
		logging.ComponentEvent("extproc", "route_action_destination_ineligible", map[string]interface{}{
			"request_id":     ctx.RequestID,
			"decision":       decision.Name,
			"destination":    destination,
			"fallback":       eligible[0].Model,
			"context_tokens": ctx.VSRContextTokenCount,
		})
		return eligible[0].Model, nil
	}
	withoutReserves := contextTokensWithoutReserves(ctx, ctx.VSRContextTokenCount)
	if !r.modelExceedsContextWindow(ctx, destination, withoutReserves) {
		dropContextReserves(ctx, decision.Name)
		return destination, nil
	}
	if eligible, _ := r.contextEligibleModelRefs(ctx, decision.ModelRefs, withoutReserves); len(eligible) > 0 {
		dropContextReserves(ctx, decision.Name)
		return eligible[0].Model, nil
	}
	candidates := append([]config.ModelRef{{Model: destination}}, decision.ModelRefs...)
	if kept := r.keepUnprovenContextModels(ctx, candidates, nil, withoutReserves, 1, decision.Name); len(kept) > 0 {
		return kept[0].Model, nil
	}
	if refusal := r.contextLengthRefusal(ctx, modelRefNames(candidates), withoutReserves, fmt.Sprintf("decision %q", decision.Name)); refusal != nil {
		return "", refusal
	}
	return "", fmt.Errorf(
		"%w: route action destination %q and every candidate of decision %q have a smaller context window than the %d request tokens",
		errNoContextEligibleDecisionModel,
		destination,
		decision.Name,
		ctx.VSRContextTokenCount,
	)
}

// routeActionModelForOutput is model, or the first decision candidate that
// holds the request beside its output limit and can serve it when final
// admission would refuse model for that limit. It leaves
// ctx.VSREligibleModelRefs unset: listing the candidates there would also
// retry a route action on them after a backend error. Compression fits the
// prompt to the model it is given, so a decision that compresses keeps model.
func (r *OpenAIRouter) routeActionModelForOutput(decision *config.Decision, model string, ctx *RequestContext) string {
	limit := decisionOutputBudget(ctx.SemanticRequest, decision)
	if r.windowHoldsOutputLimit(ctx, decision, model, limit) || contextCompression(decision.Plugins) != nil {
		return model
	}
	request, err := r.selectionCapabilityRequest(ctx)
	if err != nil {
		return model
	}
	for _, ref := range decision.ModelRefs {
		if r.modelRefExceedsContextWindow(ctx, ref, ctx.VSRContextTokenCount) ||
			!r.windowHoldsOutputLimit(ctx, decision, ref.Model, limit) ||
			r.candidateCapabilityMismatch(ctx, ref, request, decision, nil, nil, contextReservesCounted(ctx)) != nil {
			continue
		}
		logging.ComponentEvent("extproc", "route_action_output_limit_fallback", map[string]interface{}{
			"request_id":     ctx.RequestID,
			"decision":       decision.Name,
			"model":          model,
			"fallback":       ref.Model,
			"context_tokens": ctx.VSRContextTokenCount,
			"output_limit":   limit,
		})
		return ref.Model
	}
	return model
}

// windowHoldsOutputLimit reports whether final admission (admitFinalRequest)
// would accept limit output tokens beside the request's prompt in model's
// window. It reads the request's cached counts, and like final admission it
// passes a prompt the Router cannot count or the backend truncates, which only
// a Responses backend does.
func (r *OpenAIRouter) windowHoldsOutputLimit(ctx *RequestContext, decision *config.Decision, model string, limit int) bool {
	window := r.contextWindowSize(model)
	if window <= 0 || limit <= 0 {
		return true
	}
	available, request := window-limit, ctx.SemanticRequest
	carriesMedia := requestCarriesMedia(request)
	if available < 0 || available == 0 && carriesMedia {
		return false
	}
	truncates := request.Truncation == llmprotocol.TruncationAuto && r.Config.GetModelAPIFormat(model) == config.APIFormatResponses
	if carriesMedia || truncates {
		return true
	}
	bound := requestContextByteBound(ctx, decision)
	if bound < available {
		return true
	}
	if verdict, _, _, decided := r.addedPromptVerdict(ctx, decision, model, available, bound); decided {
		return verdict != contextExceeds
	}
	tokens, kind, counted := r.contextTokens(ctx, decision, model)
	return !counted || r.bandVerdict(available, tokens, kind) != contextExceeds
}

func validateMinimumEligibleDecisionModels(
	decision *config.Decision,
	eligible []config.ModelRef,
	contextTokens int,
) error {
	if decision == nil || decision.Algorithm == nil ||
		decision.Algorithm.MinimumCandidates <= 0 {
		return nil
	}
	count := distinctModelRefCount(eligible)
	if count >= decision.Algorithm.MinimumCandidates {
		return nil
	}
	return fmt.Errorf(
		"%w: decision %q requires at least %d eligible candidates for %d request tokens, got %d",
		errNoContextEligibleDecisionModel,
		decision.Name,
		decision.Algorithm.MinimumCandidates,
		contextTokens,
		count,
	)
}

// contextIneligibleAlgorithmModels covers explicit multi-model control
// models that can bypass decision.modelRefs during execution. The algorithm is
// rejected instead of rewritten so planner, judge, and synthesis semantics stay
// visible and deterministic. With a request, only the Router's count rules a
// model out; a preview without one can only estimate.
func (r *OpenAIRouter) contextIneligibleAlgorithmModels(
	ctx *RequestContext,
	decision *config.Decision,
	contextTokens int,
) []string {
	if decision == nil || decision.Algorithm == nil || contextTokens <= 0 {
		return nil
	}
	models := explicitAlgorithmModels(decision.Algorithm)
	seen := make(map[string]struct{}, len(models))
	var ineligible []string
	for _, model := range models {
		model = strings.TrimSpace(model)
		if model == "" {
			continue
		}
		if _, ok := seen[model]; ok {
			continue
		}
		seen[model] = struct{}{}
		verdict, _ := r.contextWindowVerdict(ctx, contextDecision(ctx), model, contextTokens)
		if verdict == contextExceeds || (ctx == nil && verdict == contextLikelyExceeds) {
			ineligible = append(ineligible, model)
		}
	}
	return ineligible
}

func explicitAlgorithmModels(algorithm *config.AlgorithmConfig) []string {
	if algorithm == nil {
		return nil
	}
	var models []string
	if fusion := algorithm.Fusion; fusion != nil {
		models = append(models, fusion.Model)
		models = append(models, fusion.AnalysisModels...)
	}
	if remom := algorithm.ReMoM; remom != nil {
		models = append(models, remom.SynthesisModel)
	}
	if workflows := algorithm.Workflows; workflows != nil {
		models = append(models, workflows.Planner.Model, workflows.Final.Model)
		for _, role := range workflows.Roles {
			models = append(models, role.Models...)
		}
	}
	return models
}
