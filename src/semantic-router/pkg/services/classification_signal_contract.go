package services

import (
	"context"
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	modelselection "github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// ClassifyIntentForEval performs intent classification specifically for evaluation scenarios.
// This method forces evaluation of all signals and returns comprehensive signal information.
func (s *ClassificationService) ClassifyIntentForEval(ctx context.Context, req IntentRequest) (*EvalResponse, error) {
	s.runtimeMutex.RLock()
	defer s.runtimeMutex.RUnlock()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	input, err := req.resolveSignalInputWith(s.routingInputSelectorSnapshot())
	if err != nil {
		return nil, err
	}
	classifier, candidates, recipeName, configHash, err := s.evalRoutingScopeSnapshot(req.Model)
	if err != nil {
		return nil, err
	}
	if req.ExpectedConfigHash != "" {
		if !headers.ValidConfigHash(configHash) {
			return nil, ErrConfigHashUnavailable
		}
		if req.ExpectedConfigHash != configHash {
			return nil, ErrConfigHashMismatch
		}
	}

	if classifier == nil {
		return nil, ErrClassifierUnavailable
	}

	wantTrace := req.Options != nil && req.Options.Trace
	input.requestFacts.Context = ctx
	signalFacts := input.requestFacts
	if input.semanticRequest != nil && len(classifier.Config.ContextRules) > 0 {
		// Live context signals count input on the decoded request. Keep the
		// envelope estimate for callers that supply shapes the codec cannot decode.
		signalFacts.ContextTokenFloor = llmprotocol.EstimateInput(input.semanticRequest).Tokens
	}
	signals := classifier.EvaluateAllSignalsWithRequestFacts(
		input.evaluationText,
		input.contextText,
		input.currentUserText,
		input.priorUserMessages,
		input.nonUserMessages,
		input.hasAssistantReply,
		true,
		"",
		nil,
		input.conversationFacts,
		input.imageURL,
		signalFacts,
	)

	var decisionResult *decision.DecisionResult
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var traces []decision.DecisionTrace
	var decisionErr error
	stateful := classifier.ReadsRequestRepeats() || requiresToolSessionPreview(candidates)
	if len(candidates) > 0 && !stateful {
		decisionResult, traces, decisionErr = evaluateIntentDecision(
			classifier,
			signals,
			candidates,
			wantTrace,
		)
	}

	resp := s.buildEvalResponse(
		input.evaluationText,
		signals,
		decisionResult,
		classifier,
	)
	resp.RequestedModel = strings.TrimSpace(req.Model)
	resp.ConfigHash = configHash
	resp.Recipe = recipeName
	resp.EvalTrace = traces
	if stateful {
		// This endpoint previews a single input. Even a supplied session ID
		// does not reconstruct the sequence of previously dispatched windows.
		resp.DecisionResult = nil
		resp.SelectionStatus = EvalSelectionUnavailable
		resp.SelectionReason = "Tool routing requires prior session dispatches. Only request signals are shown."
		resp.SelectionProvenance = &SelectionProvenance{StateDependent: true, Caveat: resp.SelectionReason}
		return resp, nil
	}
	if decisionErr != nil {
		resp.DecisionError = decisionErr.Error()
		return resp, decisionErr
	}
	s.populateEvalModelSelection(resp, input, decisionResult, req.PreviewContext)
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return resp, nil
}

func (s *ClassificationService) populateEvalModelSelection(
	response *EvalResponse,
	input intentSignalInput,
	decisionResult *decision.DecisionResult,
	previewContext *PreviewContext,
) {
	if response == nil {
		return
	}
	if decisionResult == nil || decisionResult.Decision == nil {
		s.populateEvalFallbackSelection(response)
		return
	}
	selector := s.evalModelSelectorSnapshot()
	if selector == nil {
		response.SelectionStatus = EvalSelectionUnavailable
		response.SelectionReason = "live model selector is unavailable"
		return
	}
	demand, _ := modelselection.EffectiveCandidateDemand(input.semanticRequest, decisionResult.Decision)
	contextTokens, reserveTokens := input.requestFacts.ContextTokenFloor, input.requestFacts.ContextReserveTokens
	if input.semanticRequest != nil {
		// Live routing estimates the decoded request's input, without the
		// output limit.
		estimate := llmprotocol.EstimateInput(input.semanticRequest)
		contextTokens, reserveTokens = estimate.Tokens, estimate.ReserveTokens
	}
	selection := selector.SelectModelForEval(EvalModelSelectionInput{
		Context:           input.requestFacts.Context,
		PreviewContext:    previewContext,
		ConversationFacts: input.conversationFacts,
		SemanticRequest:   input.semanticRequest,
		Demand:            demand,
		Recipe:            response.Recipe,
		Decision:          decisionResult.Decision,
		Query:             input.currentUserText,
		Category:          evalDecisionCategory(decisionResult.MatchedRules),
		ContextTokenCount: contextTokens,
		// A refusal does not count the estimate's reserves.
		ContextReserveTokens: reserveTokens,
	})
	response.SelectedModel = selection.SelectedModel
	response.SelectionStatus = selection.Status
	response.SelectionMethod = selection.Method
	response.SelectionReason = selection.Reason
	response.SelectionProvenance = selection.Provenance
	response.SelectionTrace = selection.MultiFactor
}

// populateEvalFallbackSelection reports the model the live router sends an
// unmatched request to. Preview only accepts routing model names, and a routed
// request that matches no decision goes to providers.defaults.model. A
// configuration without routing decisions never reaches the decision engine:
// the live router answers no route, so Preview selects nothing.
func (s *ClassificationService) populateEvalFallbackSelection(response *EvalResponse) {
	defaultModel := s.evalDefaultModelSnapshot()
	if defaultModel == "" {
		return
	}
	response.SelectedModel = defaultModel
	response.SelectionStatus = EvalSelectionFallback
	response.SelectionMethod = "default"
	response.SelectionReason = "no decision matched; the router uses providers.defaults.model"
}

func (s *ClassificationService) evalDefaultModelSnapshot() string {
	s.configMutex.RLock()
	defer s.configMutex.RUnlock()
	if s.config == nil || !s.config.HasRoutingDecisions() {
		return ""
	}
	return s.config.DefaultModel
}

func evalDecisionCategory(matchedRules []string) string {
	for _, rule := range matchedRules {
		if strings.HasPrefix(rule, "domain:") {
			return strings.TrimPrefix(rule, "domain:")
		}
	}
	return ""
}

func evaluateIntentDecision(
	classifier *classification.Classifier,
	signals *classification.SignalResults,
	candidates []config.Decision,
	wantTrace bool,
) (*decision.DecisionResult, []decision.DecisionTrace, error) {
	if !wantTrace {
		decisionResult, err := classifier.EvaluateDecisionWithEngineForDecisions(signals, candidates)
		if err != nil && !strings.Contains(err.Error(), "no decisions configured") {
			return nil, nil, err
		}
		return decisionResult, nil, nil
	}

	decisionResult, traces, err := classifier.EvaluateDecisionWithEngineAndTraceForDecisions(
		signals,
		candidates,
	)
	if err != nil && !strings.Contains(err.Error(), "no decisions configured") {
		return nil, traces, err
	}
	return decisionResult, traces, nil
}

func (s *ClassificationService) evalRoutingScopeSnapshot(
	modelName string,
) (
	*classification.Classifier,
	[]config.Decision,
	config.RecipeName,
	string,
	error,
) {
	s.configMutex.RLock()
	defer s.configMutex.RUnlock()
	classifier, decisions, recipe, err := s.evalRoutingScope(modelName)
	hash := ""
	if s.config != nil {
		hash = s.config.DocumentHash
	}
	return classifier, decisions, recipe, hash, err
}

func (s *ClassificationService) evalRoutingScope(modelName string) (*classification.Classifier, []config.Decision, config.RecipeName, error) {
	if s.config == nil {
		return s.classifier, nil, "", nil
	}
	trimmed := strings.TrimSpace(modelName)
	if trimmed == "" {
		trimmed = s.config.DefaultEntrypointNames()[0]
	}
	recipe, ok := s.config.RecipeForRoutingModel(trimmed)
	if !ok {
		return nil, nil, "", fmt.Errorf("%w %q", ErrUnknownRoutingModel, trimmed)
	}
	classifier := s.classifier
	if s.recipeClassifiers != nil {
		var found bool
		classifier, found = s.recipeClassifiers.ForRecipe(recipe.Name)
		if !found {
			return nil, nil, "", fmt.Errorf("%w for routing recipe %q", ErrClassifierUnavailable, recipe.Name)
		}
	}
	return classifier, recipe.Profile.Decisions, recipe.Name, nil
}

func requiresToolSessionPreview(candidates []config.Decision) bool {
	for _, d := range candidates {
		if d.ToolTurnHoldSteps() > 0 {
			return true
		}
	}
	return false
}
