package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// A decision in apply mode routes the instructions it matches to the step the
// session policy chooses. The policy is scored at selection, after the fresh
// gate and before the failover, from the step the session holds; a session
// that holds no step keeps the decision's own choice, and tool turns keep
// their hold.

const selectionMethodSessionPolicy = "session_policy"

// applySessionPolicy scores the session policy for an instruction that a
// decision in apply mode matches, and selects the step it chooses when the
// request can be served there. It reports whether it moved the selection.
func (r *OpenAIRouter) applySessionPolicy(ctx *RequestContext, decision *config.Decision, selected *config.ModelRef, eligible []config.ModelRef) (*config.ModelRef, bool) {
	request := ctx.routingMemory
	if request == nil || request.instruction == "" || request.signals == nil {
		return selected, false
	}
	if config.SessionPolicyModeOf(decision, request.policy) != config.SessionPolicyModeApply {
		return selected, false
	}
	own := ""
	if selected != nil {
		own = candidateModelIdentity(*selected)
	}
	answers := sessionAnswersOf(ctx, request.policy, request.signals)
	trace := r.decideSessionPolicy(ctx, request, decision, own, request.signals, request.facts, answers)
	if trace == nil {
		return selected, false
	}
	trace.Mode = config.SessionPolicyModeApply
	request.trace, request.decided = trace, true
	step, ok := trace.Steps[trace.Chosen]
	if !ok {
		trace.ApplyReason = "no_step"
		return selected, false
	}
	if selected != nil && selected.Model == step.Model && selected.ReasoningEffort == step.Effort {
		trace.Applied = true
		return selected, false
	}
	var target *config.ModelRef
	for index := range eligible {
		if ref := eligible[index]; ref.Model == step.Model && ref.ReasoningEffort == step.Effort && (target == nil || ref.Rung < target.Rung) {
			target = &ref
		}
	}
	switch {
	case target == nil:
		trace.ApplyReason = "not_eligible"
		return selected, false
	case failoverHardLocked(ctx):
		trace.ApplyReason = "hard_locked"
		return selected, false
	}
	trace.Applied = true
	ctx.VSRSelectedCandidate = (&selection.SelectionResult{}).WithCandidate(*target).SelectedCandidate
	if pending := ctx.pendingSessionDecision; pending != nil {
		pending.SelectedModel, pending.SelectedCandidate = target.Model, ctx.VSRSelectedCandidate
	}
	return target, true
}
