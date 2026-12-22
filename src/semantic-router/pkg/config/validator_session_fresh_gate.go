package config

import (
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// freshGateHarnesses are the agent harnesses fresh_gate.code_harnesses may name.
var freshGateHarnesses = []string{
	AgentHarnessClaudeCode, AgentHarnessCodex, AgentHarnessOpenCode, AgentHarnessDeepSeekHarness, AgentHarnessCursor, AgentHarnessOpenClaw,
	AgentHarnessAntigravity, AgentHarnessPi, AgentHarnessCopilotCLI,
}

// validateFreshGateCalibration checks the fresh gate's thresholds, that a
// score threshold names its calibration, and the harnesses it counts as
// coding work.
func validateFreshGateCalibration(gate SessionFreshGateConfig) error {
	if gate.ScoreThreshold != nil && (*gate.ScoreThreshold < -1 || *gate.ScoreThreshold > 2) {
		return fmt.Errorf("%s.fresh_gate.score_threshold must be within [-1, 2], got %v", sessionPolicyField, *gate.ScoreThreshold)
	}
	if gate.TypeThreshold != nil && (*gate.TypeThreshold < 0 || *gate.TypeThreshold > 1) {
		return fmt.Errorf("%s.fresh_gate.type_threshold must be within [0, 1], got %v", sessionPolicyField, *gate.TypeThreshold)
	}
	if gate.ScoreThreshold != nil && strings.TrimSpace(gate.CalibrationID) == "" {
		return fmt.Errorf("%s.fresh_gate.score_threshold needs the calibration_id it comes from", sessionPolicyField)
	}
	for _, harness := range gate.CodeHarnesses {
		if !slices.Contains(freshGateHarnesses, harness) {
			return fmt.Errorf("%s.fresh_gate.code_harnesses names %q, not one of %s", sessionPolicyField, harness, strings.Join(freshGateHarnesses, ", "))
		}
	}
	return nil
}

// validateDecisionFreshGate checks a decision's fresh gate: its mode, and
// that its two models are different models of the decision's ladder. Under
// an enabled session policy, a decision can turn the gate on only once the
// policy's fresh_gate has a calibrated score threshold.
func validateDecisionFreshGate(decision *Decision, policy SessionPolicy) error {
	gate := FreshGateOf(decision)
	if gate == nil {
		return nil
	}
	field := fmt.Sprintf("decision '%s' session_policy.fresh_gate", decision.Name)
	switch gate.Mode {
	case FreshGateModeObserve, FreshGateModeApply:
	default:
		return fmt.Errorf("%s.mode must be %q or %q, got %q", field, FreshGateModeObserve, FreshGateModeApply, gate.Mode)
	}
	if gate.Model == "" || gate.Otherwise == "" || gate.Model == gate.Otherwise {
		return fmt.Errorf("%s needs two different models, model and otherwise", field)
	}
	for _, model := range []string{gate.Model, gate.Otherwise} {
		if !slices.ContainsFunc(decision.ModelRefs, func(ref ModelRef) bool { return ref.Model == model }) {
			return fmt.Errorf("%s names %q, which is not on the decision's ladder", field, model)
		}
	}
	if !policy.Enabled {
		logging.Warnf("%s is read by %s, which is not enabled", field, sessionPolicyField)
		return nil
	}
	if policy.FreshGate.ScoreThreshold == nil {
		return fmt.Errorf("%s needs %s.fresh_gate.score_threshold from a calibration", field, sessionPolicyField)
	}
	return nil
}
