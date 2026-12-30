package extproc

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// Reject a conflict between hard request ownership and candidate admission.
// A lock cannot authorize an excluded model, and selector fallback must not
// silently transfer the bound request to a different model. Checks run before
// selection and after selector filters, before learning records a new owner.
//
// A tool loop is portable by construction: the client resends the full
// conversation each turn. It keeps its model for as long as the model is
// there. When the model is gone - its decision no longer lists it or cannot use
// it for this request, or another decision routes the turn - selection goes on
// over the admitted candidates and the loop is held on the one it takes. The
// transfer is traced as loop_release rather than silent. Refusing it instead
// would refuse every later turn of the loop too, since each finds the same
// lock.
//
// Two refusals remain. Opaque provider state is physically bound to the model
// that created it. And a loop that outgrew its model's window gets the error
// its client compacts on, not another model (loopLengthRefusal).
func (r *OpenAIRouter) validateProtectedCandidateOwnership(selCtx *selection.SelectionContext, ctx *RequestContext) error {
	if r == nil || r.Config == nil || selCtx == nil || ctx == nil ||
		!r.Config.RouterLearning.Enabled || protectionMode(ctx) != config.DecisionAdaptationModeApply {
		return nil
	}
	cfg := r.Config.RouterLearning.Protection
	if !cfg.EffectiveEnabled() {
		return nil
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		return nil
	}
	learningCtx := r.protectionSelectionContext(selCtx, ctx, identity)
	session := learningCtx.AgenticSession
	if session == nil || (!session.ActiveToolLoop && !session.HasNonPortableContext) {
		return nil
	}
	current := currentLearningModel(learningCtx)
	if current == "" {
		return nil
	}
	if owner := session.PreviousCandidate; owner != nil {
		if modelRefInEligibility(*owner, learningCtx.CandidateModels) {
			return nil
		}
	} else if selectionContextContainsModel(learningCtx, current) {
		// Older session snapshots carry only model identity. Do not invent an
		// effort for those records, but never downgrade a recorded exact owner.
		return nil
	}
	if !session.HasNonPortableContext {
		if selectionDecisionDrift(learningCtx) {
			return nil
		}
		return r.loopLengthRefusal(session, ctx)
	}
	boundary := "nonportable context"
	if session.ActiveToolLoop {
		boundary = "active tool loop"
	}
	ownerDescription := fmt.Sprintf("model %q", current)
	if owner := session.PreviousCandidate; owner != nil {
		ownerDescription = fmt.Sprintf("candidate %q (effort=%q, lora=%q)", owner.Model, owner.ReasoningEffort, owner.LoRAName)
	}
	// The bound owner is still refused - no model transfers - but prefer the
	// request budget error that actually excluded it. The caller can shorten
	// the input, and the client-facing 400 context_length_exceeded (with the
	// count and window) stops the retry storm a transient 503 feeds. Without
	// a budget cause the refusal stays the generic fail-closed 503.
	if budgetErr := r.boundOwnerBudgetError(session, ctx); budgetErr != nil {
		ctx.VSRSelectionReasoning = budgetErr.Error()
		return budgetErr
	}
	err := fmt.Errorf("%w: %s is bound to %s outside the admitted candidate set", selection.ErrNoEligibleCandidates, boundary, ownerDescription)
	ctx.VSRSelectionReasoning = err.Error()
	return err
}

// loopLengthRefusal refuses a tool loop whose decision still lists its model
// when the prompt is longer than that model's window: by the request budget of
// a recipe with candidate requirements, else by the Router's own count. Agents
// compact on this error and go on with the model they had. Moving the loop to a
// wider model instead would write its longest prompt to a cache anew, and end
// at that model's window. It is nil for any other cause.
func (r *OpenAIRouter) loopLengthRefusal(session *selection.AgenticSessionContext, ctx *RequestContext) error {
	model := sessionOwnerModel(session)
	if ctx.VSRSelectedDecision == nil ||
		!slices.ContainsFunc(ctx.VSRSelectedDecision.ModelRefs, func(ref config.ModelRef) bool { return ref.Model == model }) {
		return nil
	}
	if budgetErr := r.boundOwnerBudgetError(session, ctx); isFinalContextOverflow(budgetErr) {
		ctx.VSRSelectionReasoning = budgetErr.Error()
		return budgetErr
	}
	refusal := r.contextLengthRefusal(ctx, []string{model}, ctx.VSRContextTokenCount, fmt.Sprintf("the tool loop's model %q", model))
	if refusal == nil {
		return nil
	}
	ctx.VSRSelectionReasoning = refusal.Error()
	return refusal
}

// decisionLists reports whether decision lists the candidate a session holds,
// or its model for a session that recorded no more.
func decisionLists(decision *config.Decision, model string, candidate *config.ModelRef) bool {
	switch {
	case decision == nil:
		return false
	case candidate != nil:
		return modelRefInEligibility(*candidate, decision.ModelRefs)
	}
	return selectionContextContainsModel(&selection.SelectionContext{CandidateModels: decision.ModelRefs}, model)
}

// loopRunsOn reports whether the request goes on with an instruction that
// protection holds on model: a turn of its tool loop, one the agent's harness
// wrote, or the first after a compaction, as heldToolTurn holds them.
func (r *OpenAIRouter) loopRunsOn(ctx *RequestContext, model string) bool {
	if ctx == nil || protectionMode(ctx) != config.DecisionAdaptationModeApply ||
		!conversationFactsIndicateActiveToolLoop(ctx.VSRConversationFacts) && !ctx.harnessTurn() && !ctx.continuesCompaction() {
		return false
	}
	if ctx.heldLoopModel == nil {
		held, _ := r.protectionHeldCandidate(ctx)
		ctx.heldLoopModel = &held.Model
	}
	return *ctx.heldLoopModel != "" && *ctx.heldLoopModel == strings.TrimSpace(model)
}

// logLoopRelease records a tool loop that was let go of the candidate its
// session held, and the model it goes on with.
func logLoopRelease(ctx *RequestContext, result *selection.SelectionResult) {
	trace := protectionTraceFromResult(result)
	if trace == nil || trace.LoopRelease == "" || ctx == nil || ctx.learningPreview != nil {
		return
	}
	fields := map[string]interface{}{
		"request_id": ctx.RequestID,
		"reason":     trace.LoopRelease,
		"from":       trace.CurrentModel,
		"to":         result.SelectedModel,
	}
	if ctx.VSRSelectedDecision != nil {
		fields["decision"] = ctx.VSRSelectedDecision.Name
	}
	logging.ComponentEvent("extproc", "tool_loop_released", fields)
}

// boundOwnerBudgetError reports the request budget error that excluded the
// bound owner from this request's admitted set, when that exclusion is a
// context or output-limit budget failure. Ownership semantics are unchanged:
// the request is still refused on the hard boundary, but the surfaced budget
// error answers with an actionable, non-retryable client error in the existing
// budget path (400 context_length_exceeded with the count and window) instead
// of the generic 503 no_eligible_model.
func (r *OpenAIRouter) boundOwnerBudgetError(session *selection.AgenticSessionContext, ctx *RequestContext) error {
	if session == nil || ctx == nil || ctx.VSRSelectedDecision == nil || ctx.SemanticRequest == nil {
		return nil
	}
	ownerModel := sessionOwnerModel(session)
	if ownerModel == "" {
		return nil
	}
	requirements := r.candidateRequirements(ctx)
	if !selection.CandidateRequirementsEnabled(requirements) {
		return nil
	}
	demand := candidateSelectionDemand(ctx, ctx.VSRSelectedDecision)
	if err := r.validateModelDemand(requirements, ownerModel, demand); err != nil {
		var budget *selection.RequestBudgetError
		if errors.As(err, &budget) {
			return budget
		}
	}
	return nil
}

// sessionOwnerModel is the model of the candidate a session holds.
func sessionOwnerModel(session *selection.AgenticSessionContext) string {
	if owner := session.PreviousCandidate; owner != nil {
		return strings.TrimSpace(owner.Model)
	}
	return strings.TrimSpace(session.PreviousModel)
}
