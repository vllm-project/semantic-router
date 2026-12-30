package extproc

import (
	"fmt"
	"strings"
	"time"

	"go.opentelemetry.io/otel/codes"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

var selectionMethodByAlgorithmType = map[string]selection.SelectionMethod{
	config.DecisionAlgorithmStatic:      selection.MethodStatic,
	config.DecisionAlgorithmRandom:      selection.MethodRandom,
	config.DecisionAlgorithmMultiFactor: selection.MethodMultiFactor,
	config.DecisionAlgorithmSystemOne:   selection.MethodSystemOne,
}

func (r *OpenAIRouter) evaluateSignalsForDecision(
	originalModel string,
	signalInput signalEvaluationInput,
	nonUserMessages []string,
	ctx *RequestContext,
	candidates []config.Decision,
) (*classification.SignalResults, error) {
	signalStart := time.Now()
	_, signalSpan := tracing.StartSpan(ctx.TraceContext, tracing.SpanSignalEvaluation)
	defer signalSpan.End()
	defer observeRoutingStage(ctx, "signals", signalStart)
	defer ctx.timeStage(stageSignals, signalStart, "")

	classifier := r.classifierForRequest(ctx)
	if classifier == nil {
		signalSpan.SetStatus(codes.Error, "recipe_classifier_unavailable")
		return nil, fmt.Errorf("classifier for routing recipe %q is unavailable", ctx.Routing.RecipeName())
	}

	facts := signalInput.requestFacts
	var release func()
	facts.Context, release = ctx.contextAdmission.signals(facts.Context)
	input := classification.SignalEvaluationInput{
		ToolResultTexts:          signalInput.toolResultTexts,
		ToolResultScanIncomplete: signalInput.toolResultScanIncomplete,
		Text:                     signalInput.compressedText,
		ContextText:              signalInput.allMessagesText,
		CurrentUserText:          signalInput.currentUserText,
		PriorUserMessages:        signalInput.priorUserMessages,
		NonUserMessages:          nonUserMessages,
		HasPriorAssistantReply:   signalInput.hasAssistantReply,
		Headers:                  ctx.Headers,
		ImageURL:                 ctx.RequestImageURL,
		Audio:                    ctx.RequestAudio,
		UncompressedText:         signalInput.evaluationText,
		SkipCompressionSignals:   signalInput.skipCompressionSignals,
		ConversationFacts:        signalInput.conversationFacts,
		RequestFacts:             facts,
		Choice:                   decisionChoice(ctx, candidates),
	}
	var signals *classification.SignalResults
	var authzErr error
	if signalInput.toolTurnSignals != nil {
		signals = classifier.EvaluateToolTurnSignals(input, signalInput.toolTurnSignals)
	} else {
		signals, authzErr = classifier.EvaluateAllSignalsWithHeaders(input)
	}
	release()
	if admission := ctx.contextAdmission; admission != nil && admission.finished() {
		if refusal := r.contextAdmissionRefusal(ctx); refusal != nil {
			signalSpan.SetStatus(codes.Error, "context_window_exceeded")
			return nil, refusal
		}
	}
	if authzErr != nil {
		signalSpan.SetStatus(codes.Error, "signal_evaluation_failed")
		logging.ComponentErrorEvent("extproc", "signal_evaluation_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"stage":      "authz",
			"error":      authzErr.Error(),
		})
		return nil, authzErr
	}

	signalLatency := time.Since(signalStart).Milliseconds()
	r.applySignalResultsToContext(ctx, signals)
	ctx.routingSignalsRead, ctx.toolTurnSignals = signalInput.toolTurnSignals == nil, signalInput.toolTurnSignals
	ctx.ResponseStage = responseStageInput(signalInput)
	ensureContextTokenCount(ctx, signalInput)
	logSignalEvaluationResults(ctx, signalLatency, signals)
	logSignalPhaseTiming(ctx, signalLatency, signals)
	observeSignalEvidence(ctx, signalSpan)
	observeSignalDeployments(signalSpan, ctx.VSRSignalDeployments)
	observeProjectionResults(ctx, signalSpan)
	tracing.EndSignalSpan(signalSpan, collectMatchedSignalRules(signals), 0, signalLatency, false)
	return signals, nil
}

// decisionChoice is what the request's signals are evaluated for, nil without
// candidates.
func decisionChoice(ctx *RequestContext, candidates []config.Decision) *classification.DecisionChoice {
	if candidates == nil {
		return nil
	}
	choice := &classification.DecisionChoice{Candidates: candidates}
	if recipe := ctx.Routing.SelectedRecipe(); recipe != nil {
		choice.NoReading = recipe.Profile.NoReading
	}
	if request := ctx.routingMemory; request != nil {
		choice.Instruction, choice.SideCall = request.instruction != "", request.side
	}
	return choice
}

// responseStageInput is what the request gives its response-stage rules. The
// answer goes on from the instruction and from what the harness wrote after it.
func responseStageInput(signalInput signalEvaluationInput) classification.ResponseInput {
	answered := append([]string{signalInput.currentUserText}, signalInput.requestFacts.RoutingInput.Harness...)
	return classification.ResponseInput{
		Request: strings.Join(answered, "\n\n"), PriorUserMessages: signalInput.priorUserMessages,
		Turns: signalInput.requestFacts.Turns, ToolResultTexts: signalInput.toolResultTexts,
		ToolResultsIncomplete: signalInput.toolResultScanIncomplete,
		Images:                signalInput.requestFacts.Images, Videos: signalInput.requestFacts.Videos,
	}
}

func ensureContextTokenCount(ctx *RequestContext, signalInput signalEvaluationInput) {
	if ctx == nil {
		return
	}
	text := contextTokenText(signalInput)
	floor := signalInput.requestFacts.ContextTokenFloor
	ctx.VSRContextHasNonText = ctx.VSRContextHasNonText ||
		signalInput.requestFacts.ContextHasNonText
	if text == "" && floor <= 0 {
		return
	}
	if ctx.VSRContextTextBytes <= 0 {
		ctx.VSRContextTextBytes = signalInput.requestFacts.ContextTextBytes
		if ctx.VSRContextTextBytes <= 0 {
			ctx.VSRContextTextBytes = len(text)
		}
	}
	if ctx.VSRContextEquivalentBytes <= 0 {
		ctx.VSRContextEquivalentBytes = signalInput.requestFacts.ContextEquivalentBytes
	}
	count := ctx.VSRContextTokenCount
	if count <= 0 {
		counter := classification.CharacterBasedTokenCounter{}
		var err error
		count, err = counter.CountTokens(text)
		if err != nil {
			return
		}
	}
	if floor > count {
		count = floor
	}
	if count <= 0 {
		return
	}
	ctx.VSRContextTokenCount = count
}

func contextTokenText(signalInput signalEvaluationInput) string {
	text := strings.TrimSpace(signalInput.allMessagesText)
	if text == "" {
		text = strings.TrimSpace(signalInput.evaluationText)
	}
	return text
}

func logSignalEvaluationResults(ctx *RequestContext, signalLatencyMs int64, signals *classification.SignalResults) {
	logging.ComponentDebugEvent("extproc", "signal_evaluation_complete", map[string]interface{}{
		"request_id":     ctx.RequestID,
		"latency_ms":     signalLatencyMs,
		"keyword":        signals.MatchedKeywordRules,
		"domain":         signals.MatchedDomainRules,
		"fact_check":     signals.MatchedFactCheckRules,
		"user_feedback":  signals.MatchedUserFeedbackRules,
		"turn_relation":  signals.MatchedTurnRelationRules,
		"language":       signals.MatchedLanguageRules,
		"context":        signals.MatchedContextRules,
		"complexity":     signals.MatchedComplexityRules,
		"modality":       signals.MatchedModalityRules,
		"authz":          signals.MatchedAuthzRules,
		"jailbreak":      signals.MatchedJailbreakRules,
		"safety":         signals.MatchedSafetyRules,
		"pii":            signals.MatchedPIIRules,
		"conversation":   signals.MatchedConversationRules,
		"metadata":       signals.MatchedMetadataRules,
		"input_modality": signals.MatchedInputModalityRules,
		"agent":          signals.MatchedAgentRules,
		"decision":       signals.MatchedSystemOneRules,
		"projection":     signals.MatchedProjectionRules,
		"context_tokens": signals.TokenCount,
	})
}

// logSignalPhaseTiming emits an info-level per-request breakdown of the signal
// phase so production logs support end-to-end latency decomposition without
// enabling debug logging. Every signal evaluator already records its own
// ExecutionTimeMs into SignalMetricsCollection; signals that were not
// evaluated (0 ms) are omitted to keep the line compact. Together with
// routing_decision.routing_latency_ms and decision_phase_timing it allows
// per-request joins on request_id.
func logSignalPhaseTiming(ctx *RequestContext, signalLatencyMs int64, signals *classification.SignalResults) {
	fields := map[string]interface{}{
		"request_id":      ctx.RequestID,
		"signal_phase_ms": signalLatencyMs,
	}
	if signals != nil && signals.Metrics != nil {
		// Fixed order (Go map iteration is randomized); keep in sync with
		// classification.SignalMetricsCollection.
		timings := []struct {
			name string
			ms   float64
		}{
			{"keyword", signals.Metrics.Keyword.ExecutionTimeMs},
			{"domain", signals.Metrics.Domain.ExecutionTimeMs},
			{"fact_check", signals.Metrics.FactCheck.ExecutionTimeMs},
			{"user_feedback", signals.Metrics.UserFeedback.ExecutionTimeMs},
			{"turn_relation", signals.Metrics.TurnRelation.ExecutionTimeMs},
			{"language", signals.Metrics.Language.ExecutionTimeMs},
			{"context", signals.Metrics.Context.ExecutionTimeMs},
			{"complexity", signals.Metrics.Complexity.ExecutionTimeMs},
			{"modality", signals.Metrics.Modality.ExecutionTimeMs},
			{"authz", signals.Metrics.Authz.ExecutionTimeMs},
			{"jailbreak", signals.Metrics.Jailbreak.ExecutionTimeMs},
			{"safety", signals.Metrics.Safety.ExecutionTimeMs},
			{"pii", signals.Metrics.PII.ExecutionTimeMs},
			{"conversation", signals.Metrics.Conversation.ExecutionTimeMs},
			{"metadata", signals.Metrics.Metadata.ExecutionTimeMs},
			{"input_modality", signals.Metrics.InputModality.ExecutionTimeMs},
			{"systemone", signals.Metrics.SystemOne.ExecutionTimeMs},
		}
		for _, timing := range timings {
			if timing.ms > 0 {
				fields[timing.name+"_signal_ms"] = timing.ms
			}
		}
	}
	logging.ComponentEvent("extproc", "signal_phase_timing", fields)
}

func (r *OpenAIRouter) runDecisionEngine(
	originalModel string,
	ctx *RequestContext,
	signals *classification.SignalResults,
	candidates []config.Decision,
) (*decision.DecisionResult, string, error) {
	// llm_decision_evaluation_latency_seconds and llm_decision_match_total are
	// emitted by decision.DecisionEngine.EvaluateDecisionsWithSignals; do not
	// emit them here or both metrics will be double-counted.
	decisionStart := time.Now()
	defer observeRoutingStage(ctx, "decision", decisionStart)
	defer ctx.timeStage(stageDecision, decisionStart, "")
	defer func() {
		logging.ComponentEvent("extproc", "decision_phase_timing", map[string]interface{}{
			"request_id":  ctx.RequestID,
			"decision_ms": time.Since(decisionStart).Milliseconds(),
		})
	}()
	_, decisionSpan := tracing.StartSpan(ctx.TraceContext, tracing.SpanDecisionEvaluation)
	defer decisionSpan.End()
	classifier := r.classifierForRequest(ctx)
	if classifier == nil {
		logging.ComponentErrorEvent("extproc", "recipe_classifier_unavailable", map[string]interface{}{
			"request_id": ctx.RequestID,
			"recipe":     ctx.Routing.RecipeName(),
		})
		decisionSpan.SetStatus(codes.Error, "recipe_classifier_unavailable")
		tracing.EndDecisionSpan(decisionSpan, 0.0, []string{}, "", false)
		return nil, r.defaultModelForUnmatchedDecision(originalModel), nil
	}
	strategy := classifier.Config.Strategy

	var result *decision.DecisionResult
	var err error
	if candidates != nil {
		if len(candidates) == 0 {
			tracing.EndDecisionSpan(decisionSpan, 0.0, []string{}, string(strategy), false)
			return nil, r.defaultModelForUnmatchedDecision(originalModel), nil
		}
		result, err = classifier.EvaluateDecisionWithEngineForDecisions(signals, candidates)
	} else {
		result, err = classifier.EvaluateDecisionWithEngine(signals)
	}
	ctx.VSRDecisionDiagnostics = signals.Diagnostics
	if err != nil {
		decisionSpan.SetStatus(codes.Error, "decision_evaluation_failed")
		logging.ComponentErrorEvent("extproc", "decision_evaluation_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"strategy":   strategy,
			"error":      err.Error(),
		})
		tracing.EndDecisionSpan(decisionSpan, 0.0, []string{}, string(strategy), false)
		return nil, "", err
	}
	if result == nil || result.Decision == nil {
		tracing.EndDecisionSpan(decisionSpan, 0.0, []string{}, string(strategy), false)
		ctx.VSRGuardOverload = overloadedRules(classifier, signals, candidates, nil)
		return nil, r.defaultModelForUnmatchedDecision(originalModel), nil
	}

	observeDecisionIdentity(ctx, decisionSpan, result.Decision)
	tracing.EndDecisionSpan(decisionSpan, result.Confidence, result.MatchedRules, string(strategy), result.ConfidenceScored)
	ctx.VSRGuardOverload = overloadedRules(classifier, signals, candidates, result)
	return result, "", nil
}

// overloadedRules are, with on_signal_overload retry, the rules that failed
// on an overloaded decision runtime and decide the request: alone they make
// it refused, or it is not refused but one of them would have refused it.
// The request keeps its decision: answering the retryable error instead is
// guardOverloadResponse's, and nothing forwards it.
func overloadedRules(classifier *classification.Classifier, signals *classification.SignalResults, candidates []config.Decision, result *decision.DecisionResult) []string {
	if !classifier.Config.SignalOverloadRetries() {
		return nil
	}
	if rules := classifier.OverloadedRefusal(signals, candidates, result); rules != nil {
		return rules
	}
	return classifier.OverloadedUnread(signals, candidates, result)
}

func (r *OpenAIRouter) defaultModelForUnmatchedDecision(originalModel string) string {
	if r.requestModelActsAsAuto(originalModel) {
		return r.Config.DefaultModel
	}
	return ""
}

func (r *OpenAIRouter) finalizeDecisionEvaluation(
	result *decision.DecisionResult,
	originalModel string,
	userContent string,
	ctx *RequestContext,
) (string, float64, entropy.ReasoningDecision, string, error) {
	reasoningDecision := entropy.ReasoningDecision{}
	categoryName := r.applyDecisionResultToContext(result, ctx)
	if err := r.benchmarkCallLimitCheck(ctx); err != nil {
		return "", 0, reasoningDecision, "", err
	}
	if err := r.applyDecisionOutput(ctx); err != nil {
		return "", 0, reasoningDecision, "", err
	}
	decisionName := result.Decision.Name
	evaluationConfidence := result.Confidence

	ctx.VSRSelectedDecisionConfidence = evaluationConfidence
	ctx.VSRSelectedDecisionConfidenceScored = result.ConfidenceScored
	payload := map[string]interface{}{
		"request_id":           ctx.RequestID,
		"decision":             decisionName,
		"category":             categoryName,
		"confidence_available": result.ConfidenceScored,
		"matched_rules":        result.MatchedRules,
	}
	if result.ConfidenceScored {
		payload["confidence"] = evaluationConfidence
	}
	logging.ComponentDebugEvent("extproc", "decision_evaluated", payload)

	if err := r.prepareDecisionContextOverflow(ctx, originalModel); err != nil {
		return decisionName, evaluationConfidence, reasoningDecision, "", err
	}

	destination, terminal, actionErr := r.decisionRouteActionDestination(result.Decision, ctx)
	if actionErr != nil {
		return decisionName, evaluationConfidence, reasoningDecision, "", actionErr
	}
	if terminal {
		return decisionName, evaluationConfidence, reasoningDecision, destination, nil
	}

	if !r.requestModelActsAsAuto(originalModel) {
		logging.ComponentDebugEvent("extproc", "explicit_model_preserved", map[string]interface{}{
			"request_id":     ctx.RequestID,
			"original_model": originalModel,
			"decision":       decisionName,
		})
		return decisionName, evaluationConfidence, reasoningDecision, "", nil
	}

	selectedModel, reasoningDecision, err := r.selectDecisionRuntimeModel(
		result,
		decisionName,
		userContent,
		categoryName,
		evaluationConfidence,
		ctx,
	)
	return decisionName, evaluationConfidence, reasoningDecision, selectedModel, err
}

func (r *OpenAIRouter) applyDecisionResultToContext(result *decision.DecisionResult, ctx *RequestContext) string {
	ctx.VSRSelectedDecision = result.Decision
	ctx.RouterReplayPluginConfig = r.effectiveReplayConfigForRequest(ctx, result.Decision)

	// Snapshot the decision's retention attribute (deep clone) and observe
	// every declared field via log + trace. Both helpers are no-ops when the
	// decision declares no retention.
	applyDecisionRetention(result.Decision, ctx)
	observeDecisionRetention(ctx)

	categoryName := decision.MatchedDomainName(result.MatchedRules)
	ctx.VSRSelectedCategory = categoryName
	return categoryName
}

func (r *OpenAIRouter) selectDecisionRuntimeModel(
	result *decision.DecisionResult,
	decisionName string,
	userContent string,
	categoryName string,
	evaluationConfidence float64,
	ctx *RequestContext,
) (model string, reasoning entropy.ReasoningDecision, selectionErr error) {
	started := time.Now()
	_, span := tracing.StartSpan(ctx.TraceContext, tracing.SpanAlgorithmSelection)
	defer func() {
		observeAlgorithmSelection(ctx, span, model, selectionErr)
		observeRoutingStage(ctx, "algorithm", started)
		ctx.timeStage(stageSelection, started, "")
		span.End()
	}()
	if result.Decision.GetFastResponseConfig() != nil {
		ctx.VSRSelectedModel = ""
		ctx.VSRSelectionMethod = "fast_response"
		return "", entropy.ReasoningDecision{}, nil
	}
	if !decisionUsesAutomaticOutput(ctx.SemanticRequest, result.Decision) && !selection.CandidateRequirementsEnabled(r.candidateRequirements(ctx)) {
		withoutReserves := contextTokensWithoutReserves(ctx, ctx.VSRContextTokenCount)
		if ineligible := r.contextIneligibleAlgorithmModels(ctx, result.Decision, withoutReserves); len(ineligible) > 0 {
			scope := fmt.Sprintf("an algorithm model of decision %q", decisionName)
			if refusal := r.contextLengthRefusal(ctx, ineligible, withoutReserves, scope); refusal != nil {
				return "", entropy.ReasoningDecision{}, refusal
			}
		}
	}
	if len(result.Decision.ModelRefs) == 0 && !selection.CandidateRequirementsEnabled(r.candidateRequirements(ctx)) {
		return r.selectDecisionDefaultRuntimeModel(result.Decision, decisionName, ctx)
	}

	eligibleModelRefs, err := r.decisionEligibleModelRefs(result.Decision, ctx)
	if err != nil {
		return "", entropy.ReasoningDecision{}, err
	}
	eligibleForFailover := eligibleModelRefs
	move, moving := ctx.retentionMoves[decisionName]
	if hold := ctx.toolTurnHold; hold != nil {
		// The step the session holds, even under a decision that moves from it
		// when it matches: an instruction the decision model gave no reading
		// can be held on the decision that moved the session there.
		move, moving = hold.rung, true
	}
	if moving {
		if eligibleModelRefs, err = rungCandidates(move, eligibleModelRefs, decisionName); err != nil {
			return "", entropy.ReasoningDecision{}, err
		}
	}
	if minimumErr := validateMinimumEligibleDecisionModels(
		result.Decision,
		eligibleModelRefs,
		ctx.VSRContextTokenCount,
	); minimumErr != nil {
		return "", entropy.ReasoningDecision{}, minimumErr
	}

	selCtx := r.buildSelectionContext(
		eligibleModelRefs,
		decisionName,
		userContent,
		categoryName,
		result.Decision.CandidateIterations,
		ctx,
	)
	// The context count adds the request's output limit for the window
	// filters. Selection prices that limit as output, so it reads the input
	// from the demand, which leaves the limit out.
	demand := candidateSelectionDemand(ctx, result.Decision)
	if demand.Known {
		selCtx.InputTokens = demand.InputTokens
	}
	if selection.CandidateRequirementsEnabled(r.candidateRequirements(ctx)) {
		if demand.MaxOutputTokens != nil {
			selCtx.ExpectedOutputTokens = int(*demand.MaxOutputTokens)
		}
	} else {
		selCtx.ExpectedOutputTokens = decisionOutputBudget(ctx.SemanticRequest, result.Decision)
	}
	selCtx.CandidateDemands = ctx.AutomaticCandidateDemands
	var selectedModelRef *config.ModelRef
	var usedMethod string
	switch hold := ctx.toolTurnHold; {
	case hold != nil:
		selectedModelRef, usedMethod, err = r.selectHeldCandidate(selCtx, hold, ctx)
	case moving:
		selectedModelRef, usedMethod, err = r.selectRungCandidate(selCtx, move, ctx)
	default:
		selectedModelRef, usedMethod, err = r.selectModelFromCandidates(selCtx, result.Decision.Algorithm, ctx)
	}
	if err != nil {
		return "", entropy.ReasoningDecision{}, err
	}
	if ctx.toolTurnHold == nil && !moving {
		if gated, moved := r.applyFreshGate(ctx, result.Decision, selectedModelRef, eligibleModelRefs); moved {
			selectedModelRef, usedMethod = gated, selectionMethodFreshGate
		}
	}
	if ctx.toolTurnHold == nil {
		if chosen, moved := r.applySessionPolicy(ctx, result.Decision, selectedModelRef, eligibleForFailover); moved {
			selectedModelRef, usedMethod = chosen, selectionMethodSessionPolicy
		}
	}
	selectedModelRef = r.moveOffFailedVendor(ctx, selectedModelRef, eligibleForFailover)
	if selectedModelRef == nil {
		if selection.CandidateRequirementsEnabled(r.candidateRequirements(ctx)) {
			return "", entropy.ReasoningDecision{}, selection.ErrNoEligibleCandidates
		}
		selectedModel := r.Config.DefaultModel
		ctx.VSRSelectedModel = selectedModel
		ctx.VSRSelectionMethod = "default"
		logging.Warnf("[ModelSelection] No valid decision modelRefs for decision %s, using default model %s", decisionName, selectedModel)
		return selectedModel, entropy.ReasoningDecision{}, nil
	}
	selectedModel := selectedModelRef.Model
	selectionFields := map[string]interface{}{
		"request_id":        ctx.RequestID,
		"decision":          decisionName,
		"selected_model":    selectedModelRef.Model,
		"selection_method":  usedMethod,
		"uses_lora_adapter": selectedModelRef.LoRAName != "",
	}
	if selectedModelRef.LoRAName != "" {
		selectedModel = selectedModelRef.LoRAName
		selectionFields["selected_model"] = selectedModel
		selectionFields["base_model"] = selectedModelRef.Model
	}
	logging.ComponentDebugEvent("extproc", "decision_model_selected", selectionFields)
	ctx.VSRSelectedModel = selectedModel
	ctx.VSRSelectionMethod = usedMethod
	reasoning = applyReasoningModeFromSelectedModel(selectedModelRef, decisionName, evaluationConfidence, ctx)
	if reasoning.UseReasoning {
		if reason := r.unstatedReasoningOffReason(ctx, selectedModelRef.Model); reason != "" {
			reasoning.UseReasoning = false
			ctx.VSRReasoningMode, ctx.VSRReasoningReason = "off", reason
		}
	}
	return selectedModel, reasoning, nil
}

func applyReasoningModeFromSelectedModel(
	selectedModelRef *config.ModelRef,
	decisionName string,
	evaluationConfidence float64,
	ctx *RequestContext,
) entropy.ReasoningDecision {
	if selectedModelRef.UseReasoning == nil {
		return entropy.ReasoningDecision{}
	}

	useReasoning := *selectedModelRef.UseReasoning
	if useReasoning {
		ctx.VSRReasoningMode = "on"
	} else {
		ctx.VSRReasoningMode = "off"
	}

	return entropy.ReasoningDecision{
		UseReasoning:     useReasoning,
		Confidence:       evaluationConfidence,
		DecisionReason:   "decision_engine_evaluation",
		FallbackStrategy: "decision_based_routing",
		TopCategories: []entropy.CategoryProbability{
			{
				Category:    decisionName,
				Probability: float32(evaluationConfidence),
			},
		},
	}
}
