package extproc

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/turnselection"
)

type turnSelectionFailureError struct {
	reason string
	cause  error
}

func (e *turnSelectionFailureError) Error() string {
	return fmt.Sprintf("context turn selection failed (%s): %v", e.reason, e.cause)
}

func (e *turnSelectionFailureError) Unwrap() error {
	return e.cause
}

func isTurnSelectionFailure(err error) bool {
	var target *turnSelectionFailureError
	return errors.As(err, &target)
}

// prepareTurnSelectionStep builds the TransformSelectTurns action for one
// request when context.history.select_turns is enabled. It returns (nil, nil)
// when disabled, inapplicable, already registered in ctx.ContextHistorySteps,
// or executing an internal Looper hop.
func (r *OpenAIRouter) prepareTurnSelectionStep(
	callCtx context.Context,
	ctx *RequestContext,
	request *llmprotocol.Request,
) (*turnselection.Action, *contextcompression.TransformationStep) {
	if ctx == nil || request == nil || ctx.LooperRequest {
		return nil, nil
	}
	var routerConfig *config.RouterConfig
	if r != nil {
		routerConfig = r.Config
	}
	plugin := contextTurnSelection(requestPlugins(routerConfig, ctx))
	if plugin == nil {
		return nil, nil
	}
	if r != nil {
		if applies, _ := r.pluginApplies(ctx, config.DecisionPluginContext); !applies {
			return nil, nil
		}
	}
	for _, existing := range ctx.ContextHistorySteps {
		if existing.Kind == contextcompression.TransformSelectTurns {
			return nil, nil
		}
	}

	policy := turnselection.PolicyFromConfig(plugin.History.SelectTurns, plugin.Budget)
	backendModel := r.turnSelectionTargetModel(ctx, request)
	estimator, tokenizerKind := r.newTurnSelectionCostEstimator(callCtx, ctx, request, backendModel)
	modelBudget := r.turnSelectionModelBudget(ctx, request, backendModel, tokenizerKind)

	action := turnselection.NewAction(policy, turnselection.RequestInput{
		ModelBudget:   modelBudget,
		CostEstimator: estimator,
	})
	step := action.Step()
	return action, &step
}

// orderedHistorySteps preserves the canonical transformation order: any
// preceding steps such as optional topic-change reset (#3343) run before
// TransformSelectTurns (#3344), and compression runs afterwards.
func orderedHistorySteps(
	existing []contextcompression.TransformationStep,
	selectStep *contextcompression.TransformationStep,
) []contextcompression.TransformationStep {
	if selectStep == nil {
		return existing
	}
	steps := make([]contextcompression.TransformationStep, 0, len(existing)+1)
	inserted := false
	for _, step := range existing {
		if !inserted && step.Kind > selectStep.Kind {
			steps = append(steps, *selectStep)
			inserted = true
		}
		steps = append(steps, step)
	}
	if !inserted {
		steps = append(steps, *selectStep)
	}
	return steps
}

// reconcileTurnSelectionOutcome merges the action's diagnostics with the
// shared executor's authoritative receipts, refreshes the request context's
// token estimate when turns were removed, and classifies fail-closed budget
// conflicts separately from internal policy failures.
func (r *OpenAIRouter) reconcileTurnSelectionOutcome(
	ctx *RequestContext,
	request *llmprotocol.Request,
	ir *contextcompression.RequestIR,
	action *turnselection.Action,
	applyErr error,
	elapsed time.Duration,
) error {
	if ctx == nil || ir == nil || action == nil {
		return applyErr
	}
	diag := action.Reconcile(ir.Transformations.Receipts())
	ctx.TurnSelectionDiagnostics = &diag
	recordTurnSelectionObservation(ctx, diag, elapsed)

	if diag.Outcome == turnselection.OutcomeApplied && request != nil {
		estimate := llmprotocol.EstimateInput(request)
		ctx.VSRContextTokenCount = estimate.Tokens
		ctx.VSRContextReserveTokens = estimate.ReserveTokens
	}
	if applyErr == nil {
		return nil
	}
	if diag.Outcome == turnselection.OutcomeFailed {
		switch diag.Reason {
		case turnselection.ReasonBudgetUnsatisfiable, turnselection.ReasonMinRecencyConflict:
			return overflowBudgetError(fmt.Sprintf(
				"Request exceeds the turn selection context budget (%s: %d fixed tokens, %d effective input budget)",
				diag.Reason,
				diag.FixedOverheadTokens,
				diag.EffectiveInputBudget,
			))
		default:
			return &turnSelectionFailureError{reason: diag.Reason, cause: applyErr}
		}
	}
	return applyErr
}

// recordTurnSelectionObservation emits strictly content-minimized metrics and
// debug logs (closed enum tags and numeric counts only; never message text,
// tool arguments, content hashes, or raw callback error strings).
func recordTurnSelectionObservation(
	ctx *RequestContext,
	diag turnselection.Diagnostics,
	elapsed time.Duration,
) {
	decision := requestDecisionStateKey(ctx)
	requestID := ""
	if ctx != nil {
		requestID = ctx.RequestID
	}
	record := func() {
		metrics.RecordTurnSelection(
			decision,
			string(diag.Strategy),
			string(diag.Outcome),
			string(diag.BudgetStatus),
			diag.TokenCounterSource,
			diag.FallbackReason,
			diag.RemovedTurns,
			diag.RemovedHistoryTokens,
		)
		metrics.RecordPluginExecution("turn_selection", decision, string(diag.Outcome), elapsed.Seconds())
		logging.ComponentDebugEvent("extproc", "turn_selection_evaluated", map[string]interface{}{
			"request_id":               requestID,
			"strategy":                 string(diag.Strategy),
			"outcome":                  string(diag.Outcome),
			"reason":                   diag.Reason,
			"budget_status":            string(diag.BudgetStatus),
			"scoring_source":           string(diag.ScoringSource),
			"fallback_reason":          diag.FallbackReason,
			"token_counter_source":     diag.TokenCounterSource,
			"examined_turns":           diag.ExaminedTurns,
			"eligible_turns":           diag.EligibleTurns,
			"protected_turns":          diag.ProtectedTurns,
			"retained_turns":           diag.RetainedTurns,
			"removed_turns":            diag.RemovedTurns,
			"removed_messages":         diag.RemovedMessages,
			"continuity_boosted_turns": diag.ContinuityBoostedTurns,
			"effective_input_budget":   diag.EffectiveInputBudget,
			"available_history_budget": diag.AvailableHistoryBudget,
			"retained_history_tokens":  diag.RetainedHistoryTokens,
			"removed_history_tokens":   diag.RemovedHistoryTokens,
			"latency_millis":           elapsed.Milliseconds(),
		})
	}
	if ctx != nil {
		ctx.observeProjection(record)
		return
	}
	record()
}
