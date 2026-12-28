package extproc

import (
	"context"
	"errors"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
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
) error {
	if ctx == nil || ir == nil || action == nil {
		return applyErr
	}
	diag := action.Reconcile(ir.Transformations.Receipts())
	ctx.TurnSelectionDiagnostics = &diag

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
