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

func TestRemainingTurnsUsesUserTurnIndex(t *testing.T) {
	total := 7.0
	got, source := RemainingTurns(&total, true, nil, false, 0, 3)
	if got != 6 || source != SourceCategoryPrior {
		t.Fatalf("first turn remaining = %v %s, want 6 category_prior", got, source)
	}
	got, source = RemainingTurns(&total, true, nil, false, 6, 3)
	if got != 0 || source != SourceCategoryPrior {
		t.Fatalf("last turn remaining = %v %s, want 0 category_prior", got, source)
	}
	got, source = RemainingTurns(&total, false, nil, false, 2, 3)
	if got != 3 || source != SourceDefault {
		t.Fatalf("default remaining = %v %s, want 3 default", got, source)
	}
}

func TestRemainingTurnsPrefersTurnConditionedPrior(t *testing.T) {
	total := 4.0
	atTurn := 5.0
	got, source := RemainingTurns(&total, true, &atTurn, true, 4, 3)
	if got != 5 || source != SourceCategoryPrior {
		t.Fatalf("surviving remaining = %v %s, want 5 category_prior", got, source)
	}
}

func TestRemainingStepsUsesMedianAndSpentRequests(t *testing.T) {
	got, source := RemainingSteps(nil, 0, 5, 4)
	if got != 5 || source != SourceDefault {
		t.Fatalf("empty history = %v %s, want 5 default", got, source)
	}
	got, source = RemainingSteps([]int{1, 1, 1, 40}, 0, 5, 4)
	if got != 3 || source != SourceSessionHistory {
		t.Fatalf("median history = %v %s, want 3 session_history", got, source)
	}
	got, _ = RemainingSteps([]int{8, 8, 8, 8}, 3, 5, 4)
	if got != 3.5 {
		t.Fatalf("spent tool-loop steps = %v, want 3.5", got)
	}
	got, _ = RemainingSteps([]int{2, 2, 8, 8}, 3, 5, 4)
	if got != 3 {
		t.Fatalf("surviving long loops = %v, want 3", got)
	}
}

func TestPredictPrefersSessionOutputHistory(t *testing.T) {
	configured := 1180
	candidate := 640
	total := 5.0
	snap := Predict(Evidence{
		Scope:                   ScopeMain,
		InputTokens:             2000,
		TurnIndex:               0,
		InstructionRequests:     []int{2, 2},
		InstructionOutputs:      []int{400, 400},
		RemainingTurnTotal:      &total,
		RemainingTurnTotalOK:    true,
		DefaultRemainingTurns:   3,
		ConfiguredOutputTokens:  &configured,
		CandidateOutputTokens:   &candidate,
		CandidateEstimatesApply: true,
		SessionPolicyApply:      false,
	})
	if got, _ := snap.Value(QuantityNextOutputTokens); got != 640 {
		t.Fatalf("next_output_tokens = %v, want candidate estimate 640", got)
	}
	if got, _ := snap.Value(QuantityRemainingTurns); got != 4 {
		t.Fatalf("remaining_turns = %v, want 4", got)
	}
	if got, _ := snap.Value(QuantityRemainingSteps); got != 4 {
		t.Fatalf("remaining_steps = %v, want 4", got)
	}
	if got, _ := snap.Value(QuantityRemainingTokens); got != 2560 {
		t.Fatalf("remaining_tokens = %v, want 4*640", got)
	}

	historyOnly := Predict(Evidence{
		InstructionRequests:    []int{2, 2},
		InstructionOutputs:     []int{400, 400},
		ConfiguredOutputTokens: &configured,
	})
	if got, _ := historyOnly.Value(QuantityNextOutputTokens); got != 200 {
		t.Fatalf("session output = %v, want 200", got)
	}
	cloned := snap.Clone()
	*cloned.Quantities[0].Value = 1
	if got, _ := snap.Value(QuantityInputTokens); got != 2000 {
		t.Fatalf("clone mutated original: %v", got)
	}
}
