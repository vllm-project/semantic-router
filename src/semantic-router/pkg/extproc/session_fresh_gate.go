package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// The fresh gate picks the step an agent session's new task starts on. On a
// decision that turns it on, coding work, by its harness or by the task-type
// answer, whose complexity and role answers clear the calibrated score
// starts on the gate's model; every other new task the decision matches
// starts on its otherwise model, and a move up from the gate's model goes to
// the otherwise model rather than the next rung. Observe mode records what
// the gate would do; apply routes by it.

const selectionMethodFreshGate = "fresh_gate"

// readFreshGate reads the fresh gate's inputs for an instruction that starts
// a task, once the decision model has answered: whether it is coding work and
// its score. The matched decision's gate decides on them.
func (r *OpenAIRouter) readFreshGate(ctx *RequestContext, signals *classification.SignalResults) {
	request := ctx.routingMemory
	if request == nil || request.instruction == "" {
		return
	}
	policy := request.policy
	calibration := policy.FreshGate
	if calibration.ScoreThreshold == nil || !request.memory.StartsTask(systemOneDistribution(ctx, signals, policy.Continuity)) {
		return
	}
	gate := &sessionpolicy.GateTrace{
		CalibrationID: calibration.CalibrationID, TypeSource: sessionpolicy.GateTypeNone, Threshold: *calibration.ScoreThreshold,
		Score: sessionpolicy.GateScore(systemOneDistribution(ctx, signals, policy.Complexity), systemOneDistribution(ctx, signals, policy.Role)),
	}
	taskType := systemOneDistribution(ctx, signals, policy.TaskType)
	gate.PCode = taskType["code"]
	switch {
	case request.harness != "" && slices.Contains(calibration.CodeHarnesses, request.harness):
		gate.Code, gate.TypeSource, gate.Harness = true, sessionpolicy.GateTypeHarness, request.harness
	case len(taskType) > 0:
		gate.Code, gate.TypeSource = gate.PCode >= calibration.TypeThreshold, sessionpolicy.GateTypeQuestion
	}
	gate.Pass = gate.Code && gate.Score >= gate.Threshold
	request.gate = gate
}

// applyFreshGate decides the matched decision's fresh gate on a selection the
// decision made for an instruction that starts a task: the step the gate
// starts it on, which apply mode selects when the request can be served
// there. It reports whether it moved the selection.
func (r *OpenAIRouter) applyFreshGate(ctx *RequestContext, decision *config.Decision, selected *config.ModelRef, eligible []config.ModelRef) (*config.ModelRef, bool) {
	gate := config.FreshGateOf(decision)
	if ctx.routingMemory == nil || ctx.routingMemory.gate == nil || gate == nil {
		return selected, false
	}
	trace := ctx.routingMemory.gate
	trace.Mode, trace.Model = gate.Mode, gate.Otherwise
	if trace.Pass {
		trace.Model = gate.Model
	}
	if gate.Mode != config.FreshGateModeApply {
		return selected, false
	}
	if selected != nil && selected.Model == trace.Model {
		trace.Applied = true
		return selected, false
	}
	target := lowestStepOf(eligible, trace.Model)
	if target == nil {
		trace.Reason = "not_eligible"
		return selected, false
	}
	if failoverHardLocked(ctx) {
		trace.Reason = "hard_locked"
		return selected, false
	}
	trace.Applied = true
	ctx.VSRSelectedCandidate = (&selection.SelectionResult{}).WithCandidate(*target).SelectedCandidate
	if pending := ctx.pendingSessionDecision; pending != nil {
		pending.SelectedModel, pending.SelectedCandidate = target.Model, ctx.VSRSelectedCandidate
	}
	return target, true
}

// freshGateOtherwise is where a decision's fresh gate moves a failure on its
// model: the lowest step its ladder lists for the otherwise model.
func freshGateOtherwise(decision *config.Decision, held config.ModelRef) (config.ModelRef, bool) {
	gate := config.FreshGateOf(decision)
	if gate == nil || held.Model != gate.Model {
		return config.ModelRef{}, false
	}
	if step := lowestStepOf(decision.ModelRefs, gate.Otherwise); step != nil {
		return *step, true
	}
	return config.ModelRef{}, false
}

// lowestStepOf is the lowest-rung ref of model among refs, nil without one.
func lowestStepOf(refs []config.ModelRef, model string) *config.ModelRef {
	var lowest *config.ModelRef
	for index := range refs {
		if ref := &refs[index]; ref.Model == model && (lowest == nil || ref.Rung < lowest.Rung) {
			lowest = ref
		}
	}
	if lowest == nil {
		return nil
	}
	step := *lowest
	return &step
}
