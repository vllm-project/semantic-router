package extproc

import (
	"context"
	"errors"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// SelectModelForEval previews only selectors whose result exists before model
// execution. Looper algorithms deliberately report execution_required: their
// final model is part of the executed multi-model algorithm, not a candidate
// list ordering that Eval can honestly present as final.
func (r *OpenAIRouter) SelectModelForEval(
	input services.EvalModelSelectionInput,
) (result services.EvalModelSelection) {
	if input.Context == nil {
		input.Context = context.Background()
	}
	defer func() {
		if err := input.Context.Err(); err != nil {
			result = evalSelectionUnavailable(err.Error())
		}
	}()
	if err := input.Context.Err(); err != nil {
		return evalSelectionUnavailable(err.Error())
	}
	decision := input.Decision
	if r == nil || r.Config == nil || decision == nil {
		return evalSelectionUnavailable("router selection runtime is unavailable")
	}
	if decision.GetFastResponseConfig() != nil {
		return services.EvalModelSelection{
			Status: services.EvalSelectionNotRequired,
			Method: "fast_response",
			Reason: "the router returns an immediate response without selecting or invoking a generation backend",
		}
	}
	if input.SemanticRequest == nil && decisionDeclaresAutomaticOutput(decision) {
		return evalSelectionUnavailable("automatic output preview requires the prompt-bearing request")
	}
	if decisionUsesAutomaticOutput(input.SemanticRequest, decision) {
		return r.selectAutomaticEvalCandidate(input)
	}
	if input.Demand.AutomaticOutput {
		return evalSelectionUnavailable("automatic output preview requires the prompt-bearing request")
	}
	requestContext := &RequestContext{}
	if recipe, ok := r.Config.RecipeByName(input.Recipe); ok {
		requestContext.Routing.SelectRecipe(recipe)
	}
	requirements := r.candidateRequirements(requestContext)
	strict := selection.CandidateRequirementsEnabled(requirements)
	if strict && decision.Action != nil && decision.Action.Type == config.DecisionActionRoute && strings.TrimSpace(decision.Action.Destination) != "" {
		model, err := r.strictRouteActionDestination(&input, decision, requirements)
		if err != nil {
			return evalSelectionUnavailable(err.Error())
		}
		return services.EvalModelSelection{SelectedModel: model, Status: services.EvalSelectionSelected, Method: "route_action", Reason: "declared route action destination satisfying the effective request"}
	}
	var eligibleModelRefs []config.ModelRef
	var excluded int
	if strict {
		var err error
		eligibleModelRefs, err = r.evalStrictEligibleModelRefs(&input, decision, requirements)
		if err != nil {
			return evalSelectionUnavailable(err.Error())
		}
		excluded = len(decision.ModelRefs) - len(eligibleModelRefs)
	} else {
		var unavailable string
		eligibleModelRefs, excluded, unavailable = r.evalContextEligibleModelRefs(&input, decision)
		if unavailable != "" {
			return evalSelectionUnavailable(unavailable)
		}
	}
	if len(eligibleModelRefs) == 0 && excluded > 0 {
		return evalSelectionUnavailable(evalNoContextEligibleModel)
	}
	if excluded > 0 {
		eligibleDecision := *decision
		eligibleDecision.ModelRefs = eligibleModelRefs
		decision = &eligibleDecision
	}
	if err := validateMinimumEligibleDecisionModels(
		decision,
		eligibleModelRefs,
		input.ContextTokenCount,
	); err != nil {
		return evalSelectionUnavailable(err.Error())
	}
	algorithmType := evalAlgorithmType(decision)
	if strict && config.IsExecutorAlgorithmType(algorithmType) {
		return services.EvalModelSelection{Status: services.EvalSelectionExecutionRequired, Method: algorithmType, Reason: "each generated algorithm stage must satisfy its actual capabilities and output budget"}
	}
	if selectionResult, resolved := r.evalSelectionBeforeDryRun(decision, algorithmType); resolved {
		return selectionResult
	}

	method := r.getSelectionMethod(decision.Algorithm)
	if !evalSupportsDryRunSelection(method) {
		return services.EvalModelSelection{
			Status: services.EvalSelectionExecutionRequired,
			Method: string(method),
			Reason: "selector depends on request-time state that Eval does not mutate",
		}
	}
	return r.selectEvalCandidate(input, decision, method, nil)
}

// evalStrictEligibleModelRefs applies the known-limits filter, its reserve
// fallback included, and counts the eval request as that filter did.
func (r *OpenAIRouter) evalStrictEligibleModelRefs(input *services.EvalModelSelectionInput, decision *config.Decision, requirements *config.CandidateRequirements) ([]config.ModelRef, error) {
	eligible, err := r.evalDemandEligibleModelRefs(requirements, decision, input)
	input.ContextTokenCount, input.ContextReserveTokens = input.Demand.InputTokens, input.Demand.InputReserveTokens
	return eligible, err
}

func (r *OpenAIRouter) evalDemandEligibleModelRefs(
	requirements *config.CandidateRequirements,
	decision *config.Decision,
	input *services.EvalModelSelectionInput,
) ([]config.ModelRef, error) {
	return r.evalDemandEligibleRefs(requirements, decision, decision.ModelRefs, minimumContextCandidates(decision), input)
}

func (r *OpenAIRouter) evalDemandEligibleRefs(
	requirements *config.CandidateRequirements,
	decision *config.Decision,
	refs []config.ModelRef,
	minimum int,
	input *services.EvalModelSelectionInput,
) ([]config.ModelRef, error) {
	if input.SemanticRequest == nil {
		return r.eligibleDemandModelRefs(requirements, refs, &input.Demand, minimum)
	}
	ctx, ctxErr := r.newEvalRequestContext(*input, decision)
	if ctxErr != nil {
		return nil, ctxErr
	}
	eligible, dropped, err := eligibleModelRefsWithReserveFallback(refs, minimum, func(ref config.ModelRef, countReserves bool) error {
		format, formatErr := wireFormatForModel(r.Config.GetModelAPIFormat(ref.Model))
		if formatErr != nil {
			return formatErr
		}
		candidateReq, demandErr := selection.EffectiveCandidateRequestForRef(input.SemanticRequest, decision, &ref)
		if demandErr != nil {
			return demandErr
		}
		projected, projErr := r.projectCandidateRequest(ctx, ref, candidateReq, decision, format)
		if projErr != nil {
			return projErr
		}
		demand := selection.DemandForRequest(&projected)
		if !countReserves {
			demand = demand.WithoutReserves()
		}
		return r.validateModelDemand(requirements, ref.Model, demand)
	})
	if dropped {
		input.Demand = input.Demand.WithoutReserves()
	}
	return eligible, err
}

const (
	evalAlgorithmModelExceedsContext = "an explicitly configured algorithm model cannot satisfy the request context"
	evalNoContextEligibleModel       = "no decision model can satisfy the request context"
	evalFinalAdmissionRefused        = "no decision model's window holds the request with room for an answer"
)

// evalContextEligibleModelRefs applies the routing window filter to an eval
// request. With the decoded request it is live routing's filter, decided on
// the request's byte bound and the Router's count; without one, the estimate
// decides. A non-empty reason makes the selection unavailable.
func (r *OpenAIRouter) evalContextEligibleModelRefs(input *services.EvalModelSelectionInput, decision *config.Decision) ([]config.ModelRef, int, string) {
	if input.SemanticRequest == nil {
		return r.evalEstimatedContextEligibleModelRefs(input, decision)
	}
	ctx, err := r.newEvalRequestContext(*input, decision)
	if err != nil {
		return nil, 0, err.Error()
	}
	if len(r.contextIneligibleAlgorithmModels(ctx, decision, contextTokensWithoutReserves(ctx, ctx.VSRContextTokenCount))) > 0 {
		return nil, 0, evalAlgorithmModelExceedsContext
	}
	eligible, err := r.contextEligibleDecisionModelRefs(decision.ModelRefs, decision.Name, ctx.VSRContextTokenCount, minimumContextCandidates(decision), ctx)
	if err != nil {
		return nil, 0, evalNoContextEligibleModel
	}
	if eligible, err = r.evalFinalAdmission(ctx, eligible); err != nil {
		return nil, 0, err.Error()
	}
	if len(eligible) == 0 && len(decision.ModelRefs) > 0 {
		return nil, 0, evalFinalAdmissionRefused
	}
	input.ContextTokenCount, input.ContextReserveTokens = ctx.VSRContextTokenCount, ctx.VSRContextReserveTokens
	return eligible, len(decision.ModelRefs) - len(eligible), ""
}

// evalFinalAdmission keeps the candidates live routing's final admission
// accepts (admitFinalRequest): their windows hold the input with the client's
// whole output limit, or, when none of them does, with room for an answer. Live
// routing compresses a request, or renders its automatic output limit, before
// that check; Preview runs neither, so those keep every candidate.
func (r *OpenAIRouter) evalFinalAdmission(ctx *RequestContext, refs []config.ModelRef) ([]config.ModelRef, error) {
	request := ctx.SemanticRequest
	if request.Sampling.AutomaticOutput || contextOverflowConfig(r.Config, ctx) != nil {
		return refs, nil
	}
	admitted, whole := make([]config.ModelRef, 0, len(refs)), make([]config.ModelRef, 0, len(refs))
	for _, ref := range refs {
		window := r.contextWindowSize(ref.Model)
		if window <= 0 {
			admitted, whole = append(admitted, ref), append(whole, ref)
			continue
		}
		format, _ := wireFormatForModel(r.Config.GetModelAPIFormat(ref.Model))
		view, viewErr := selection.EffectiveCandidateRequestForRef(request, ctx.VSRSelectedDecision, &ref)
		if viewErr != nil {
			return nil, viewErr
		}
		if view.Sampling.AutomaticOutput {
			admitted, whole = append(admitted, ref), append(whole, ref)
			continue
		}
		admission, err := r.admitFinalRequest(dispatchAdmission{Model: ref.Model, ContextWindow: window}, view, format, ctx)
		if isDispatchBudgetError(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		admitted = append(admitted, ref)
		if !r.crowdsOutputLimit(ctx, admission) {
			whole = append(whole, ref)
		}
	}
	if len(whole) > 0 {
		return whole, nil
	}
	return admitted, nil
}

// evalEstimatedContextEligibleModelRefs is the window filter, its reserve
// fallback included, for an eval request the codec could not decode.
func (r *OpenAIRouter) evalEstimatedContextEligibleModelRefs(input *services.EvalModelSelectionInput, decision *config.Decision) ([]config.ModelRef, int, string) {
	if len(r.contextIneligibleAlgorithmModels(nil, decision, max(0, input.ContextTokenCount-input.ContextReserveTokens))) > 0 {
		return nil, 0, evalAlgorithmModelExceedsContext
	}
	eligible, excluded := r.contextEligibleModelRefs(nil, decision.ModelRefs, input.ContextTokenCount)
	if excluded == 0 || input.ContextReserveTokens <= 0 {
		return eligible, excluded, ""
	}
	ctx, err := r.prepareEvalRequest(*input, decision)
	if err != nil {
		return eligible, excluded, ""
	}
	withoutReserves := max(0, input.ContextTokenCount-input.ContextReserveTokens)
	if fallback, fallbackExcluded, ok := r.reserveFallbackModelRefs(decision.ModelRefs, eligible, withoutReserves, minimumContextCandidates(decision), ctx); ok {
		input.ContextTokenCount, input.ContextReserveTokens = withoutReserves, 0
		return fallback, fallbackExcluded, ""
	}
	return eligible, excluded, ""
}

func evalAlgorithmType(decision *config.Decision) string {
	if decision.Algorithm != nil && decision.Algorithm.Type != "" {
		return decision.Algorithm.Type
	}
	return config.DecisionAlgorithmStatic
}

func (r *OpenAIRouter) evalSelectionBeforeDryRun(
	decision *config.Decision,
	algorithmType string,
) (services.EvalModelSelection, bool) {
	if model, ok := configuredLooperFinalModel(decision); ok {
		return services.EvalModelSelection{
			SelectedModel: model,
			Status:        services.EvalSelectionPlannedFinal,
			Method:        algorithmType,
			Reason:        "configured final-output model for the multi-model algorithm",
		}, true
	}
	if config.IsExecutorAlgorithmType(algorithmType) {
		return services.EvalModelSelection{
			Status: services.EvalSelectionExecutionRequired,
			Method: algorithmType,
			Reason: "final model is produced only when the multi-model algorithm executes",
		}, true
	}
	return services.EvalModelSelection{}, false
}

func (r *OpenAIRouter) selectEvalCandidate(
	input services.EvalModelSelectionInput,
	decision *config.Decision,
	method selection.SelectionMethod,
	requestContext *RequestContext,
) services.EvalModelSelection {
	defaultCandidate := firstConfiguredEvalCandidate(decision.ModelRefs)
	if defaultCandidate == nil {
		return evalSelectionUnavailable("decision has no selectable model")
	}
	if requestContext == nil {
		var prepareErr error
		requestContext, prepareErr = r.prepareEvalRequest(input, decision)
		if prepareErr != nil {
			return evalSelectionUnavailable(prepareErr.Error())
		}
	}
	selectionContext := &selection.SelectionContext{
		Query:               input.Query,
		DecisionName:        decision.Name,
		RecipeName:          input.Recipe,
		SessionScope:        requestContext.Routing.SessionScope(),
		CategoryName:        input.Category,
		CandidateModels:     decision.ModelRefs,
		CandidateIterations: decision.CandidateIterations,
		InputTokens:         input.ContextTokenCount,
		CandidateDemands:    requestContext.AutomaticCandidateDemands,
	}
	if requestContext.learningPreview != nil {
		selectionContext.SessionID = requestContext.SessionID
		selectionContext.UserID = extractUserID(requestContext)
		selectionContext.AgenticSession = r.buildAgenticSessionContext(requestContext, decision.ModelRefs, requestContext.SessionID, selectionContext.UserID)
		selectionContext.CacheAffinityCtx = r.buildCacheAffinityContext(requestContext, decision.ModelRefs)
	}
	if err := r.validateProtectedCandidateOwnership(selectionContext, requestContext); err != nil {
		return evalSelectionUnavailable(err.Error())
	}
	if len(decision.ModelRefs) == 1 && method != selection.MethodMultiFactor {
		base := (&selection.SelectionResult{Reasoning: "single declared candidate"}).WithCandidate(*defaultCandidate)
		return r.finishEvalLearning(requestContext, selectionContext, base, defaultCandidate, "single")
	}
	// The input and the output budget are the effective request's, with or
	// without candidate requirements, as live selection reads them: the input
	// leaves the output limit out and counts reserves when the window filter
	// still does.
	if len(selectionContext.CandidateDemands) == 0 {
		demand := input.Demand
		if input.ContextReserveTokens <= 0 {
			demand = demand.WithoutReserves()
		}
		if demand.Known {
			selectionContext.InputTokens = demand.InputTokens
		}
		if input.Demand.MaxOutputTokens != nil && *input.Demand.MaxOutputTokens > 0 {
			selectionContext.ExpectedOutputTokens = int(*input.Demand.MaxOutputTokens)
		}
		selectionContext.CandidateOutputTokens = candidateOutputBudgets(input.SemanticRequest, decision, decision.ModelRefs)
	}
	selector := r.selectorForDecisionMethod(method, decision.Algorithm, requestContext)
	if selector == nil {
		return unavailableLearningFallback(requestContext, defaultCandidate, method, "selector is unavailable")
	}
	result, err := selector.Select(input.Context, selectionContext)
	if contextErr := input.Context.Err(); contextErr != nil {
		return evalSelectionUnavailable(contextErr.Error())
	}
	if err != nil {
		if errors.Is(err, selection.ErrNoEligibleCandidates) {
			return evalSelectionUnavailable(err.Error())
		}
		return unavailableLearningFallback(requestContext, defaultCandidate, method, "selector failed during dry-run")
	}
	if validateErr := selection.ValidateSelectionResult(selectionContext, result); validateErr != nil {
		if errors.Is(validateErr, selection.ErrNoEligibleCandidates) {
			return evalSelectionUnavailable(validateErr.Error())
		}
		return unavailableLearningFallback(requestContext, defaultCandidate, method, "selector returned an invalid candidate")
	}
	selectionContext, err = applySelectionEligibility(selectionContext, result, requestContext)
	if err != nil {
		return evalSelectionUnavailable(err.Error())
	}
	selected := selectedModelRefFromResult(selectionContext, result)
	if selected == nil {
		return unavailableLearningFallback(requestContext, defaultCandidate, method, "selected candidate is not declared")
	}
	return r.finishEvalLearning(requestContext, selectionContext, result, selected, string(method))
}

func configuredLooperFinalModel(decision *config.Decision) (string, bool) {
	if decision == nil || decision.Algorithm == nil {
		return "", false
	}
	var model string
	switch decision.Algorithm.Type {
	case config.DecisionAlgorithmFusion:
		if decision.Algorithm.Fusion != nil {
			model = decision.Algorithm.Fusion.Model
		}
	case config.DecisionAlgorithmWorkflows:
		if decision.Algorithm.Workflows != nil {
			model = decision.Algorithm.Workflows.Final.Model
		}
	case config.DecisionAlgorithmReMoM:
		if decision.Algorithm.ReMoM != nil {
			model = decision.Algorithm.ReMoM.SynthesisModel
		}
	}
	model = strings.TrimSpace(model)
	return model, model != ""
}

// evalSupportsDryRunSelection lists the selectors whose choice Eval can make
// without executing the request: the decision selector only asks the decision
// model, which keeps no state between requests.
func evalSupportsDryRunSelection(method selection.SelectionMethod) bool {
	switch method {
	case selection.MethodStatic, selection.MethodMultiFactor, selection.MethodSystemOne:
		return true
	default:
		return false
	}
}

func firstConfiguredEvalCandidate(modelRefs []config.ModelRef) *config.ModelRef {
	for index := range modelRefs {
		if strings.TrimSpace(modelRefs[index].Model) != "" {
			return &modelRefs[index]
		}
	}
	return nil
}

func selectedEvalModel(
	modelRef *config.ModelRef,
	method string,
	reason string,
) services.EvalModelSelection {
	selected := modelRef.Model
	if modelRef.LoRAName != "" {
		selected = modelRef.LoRAName
	}
	return services.EvalModelSelection{
		SelectedModel: selected,
		Status:        services.EvalSelectionSelected,
		Method:        method,
		Reason:        reason,
	}
}

func fallbackEvalModel(
	modelRef *config.ModelRef,
	method selection.SelectionMethod,
	reason string,
) services.EvalModelSelection {
	selection := selectedEvalModel(modelRef, string(method), reason)
	selection.Status = services.EvalSelectionFallback
	return selection
}

func evalSelectionUnavailable(reason string) services.EvalModelSelection {
	return services.EvalModelSelection{
		Status: services.EvalSelectionUnavailable,
		Reason: reason,
	}
}

func unavailableLearningFallback(ctx *RequestContext, candidate *config.ModelRef, method selection.SelectionMethod, reason string) services.EvalModelSelection {
	if ctx.learningPreview != nil || len(ctx.AutomaticCandidateDemands) > 0 {
		return evalSelectionUnavailable(reason)
	}
	return fallbackEvalModel(candidate, method, reason)
}
