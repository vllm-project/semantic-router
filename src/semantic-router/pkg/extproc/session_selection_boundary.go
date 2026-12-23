package extproc

import (
	"errors"
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// Reject a conflict between hard request ownership and candidate admission.
// A lock cannot authorize an excluded model, and selector fallback must not
// silently transfer the bound request to a different model. Checks run before
// selection and after selector filters, before learning records a new owner.
//
// One carve-out: an active tool loop is portable by construction (the client
// resends the full conversation each turn), so its lock binds the loop to the
// decision state that admitted it. Decision drift is itself a continuity
// boundary - the drifted decision releases the lock instead of rejecting
// every candidate and deadlocking the loop, and the transfer is traced as
// decision_drift rather than silent. Opaque provider state keeps the stricter
// rule: it stays physically bound to the model that created it.
func (r *OpenAIRouter) validateProtectedCandidateOwnership(selCtx *selection.SelectionContext, ctx *RequestContext) error {
	learningCtx := r.boundSelectionContext(selCtx, ctx)
	if learningCtx == nil {
		return nil
	}
	session, current := learningCtx.AgenticSession, currentLearningModel(learningCtx)
	if owner := session.PreviousCandidate; owner != nil {
		if modelRefInEligibility(*owner, learningCtx.CandidateModels) {
			return nil
		}
	} else if selectionContextContainsModel(learningCtx, current) {
		// Older session snapshots carry only model identity. Do not invent an
		// effort for those records, but never downgrade a recorded exact owner.
		return nil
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

// boundSelectionContext is protection's view of selCtx when protection binds
// the request to the model that last served it, and nil when it does not.
func (r *OpenAIRouter) boundSelectionContext(selCtx *selection.SelectionContext, ctx *RequestContext) *selection.SelectionContext {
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
	if currentLearningModel(learningCtx) == "" {
		return nil
	}
	if session.ActiveToolLoop && !session.HasNonPortableContext && selectionDecisionDrift(learningCtx) {
		return nil
	}
	return learningCtx
}

// protectionBindsModel reports whether validateProtectedCandidateOwnership
// will hold the decision's selection among refs to the model that last served
// the request's session. Preview reads the session from its snapshot, and
// without one reports false.
func (r *OpenAIRouter) protectionBindsModel(ctx *RequestContext, decisionName string, refs []config.ModelRef) bool {
	if ctx == nil || (ctx.contextPreview && ctx.learningPreview == nil) {
		return false
	}
	return r.boundSelectionContext(&selection.SelectionContext{
		RecipeName: ctx.Routing.RecipeName(), DecisionName: decisionName, CandidateModels: refs,
	}, ctx) != nil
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
	ownerModel := strings.TrimSpace(session.PreviousModel)
	if owner := session.PreviousCandidate; owner != nil {
		ownerModel = strings.TrimSpace(owner.Model)
	}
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
