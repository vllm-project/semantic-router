package forecast

import "testing"

func TestCatalogCoversTurnsAndStepsSeparately(t *testing.T) {
	turns, ok := SpecByName(QuantityRemainingTurns)
	if !ok || turns.Horizon != HorizonTask || turns.Consumer != ConsumerProtection {
		t.Fatalf("remaining_turns spec = %+v, ok=%v", turns, ok)
	}
	steps, ok := SpecByName(QuantityRemainingSteps)
	if !ok || steps.Horizon != HorizonInstruction || steps.Consumer != ConsumerSession {
		t.Fatalf("remaining_steps spec = %+v, ok=%v", steps, ok)
	}
	nextTool, ok := SpecByName(QuantityNextTool)
	if !ok || nextTool.Apply != "never" {
		t.Fatalf("next_tool must stay observe-only: %+v", nextTool)
	}
}

func TestPredictUsesCandidateOutputAndLeavesMissingHeadsUnset(t *testing.T) {
	candidate := 640
	snap := Predict(Evidence{
		Scope:                   ScopeMain,
		InputTokens:             2000,
		TurnIndex:               0,
		InstructionRequests:     []int{2, 2},
		InstructionOutputs:      []int{400, 400},
		CandidateOutputTokens:   &candidate,
		CandidateEstimatesApply: true,
		SessionPolicyApply:      false,
	})
	if got, _ := snap.Value(QuantityNextOutputTokens); got != 640 {
		t.Fatalf("next_output_tokens = %v, want candidate estimate 640", got)
	}
	if _, ok := snap.Value(QuantityRemainingTurns); ok {
		t.Fatal("remaining_turns must stay unset without a loaded behavior model")
	}
	if _, ok := snap.Value(QuantityRemainingSteps); ok {
		t.Fatal("remaining_steps must stay unset without a loaded behavior model")
	}
	cloned := snap.Clone()
	*cloned.Quantities[0].Value = 1
	if got, _ := snap.Value(QuantityInputTokens); got != 2000 {
		t.Fatalf("clone mutated original: %v", got)
	}
}
