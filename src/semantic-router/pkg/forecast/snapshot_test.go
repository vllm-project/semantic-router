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

func TestResolveRemainingTurnsPrefersPrior(t *testing.T) {
	prior := 6.0
	got, source := ResolveRemainingTurns(&prior, true, 3)
	if got != 6 || source != SourceCategoryPrior {
		t.Fatalf("got %v %s, want 6 category_prior", got, source)
	}
	got, source = ResolveRemainingTurns(&prior, false, 3)
	if got != 3 || source != SourceDefault {
		t.Fatalf("got %v %s, want 3 default", got, source)
	}
}

func TestAssembleRecordsApplyAndDerivedTokens(t *testing.T) {
	configured := 1180
	candidate := 640
	steps := 5.0
	prior := 4.0
	snap := Assemble(Input{
		Scope:                   ScopeMain,
		InputTokens:             2000,
		ConfiguredOutputTokens:  &configured,
		CandidateOutputTokens:   &candidate,
		CandidateEstimatesApply: true,
		RemainingTurnsPrior:     &prior,
		RemainingTurnsPriorOK:   true,
		DefaultRemainingTurns:   3,
		RemainingSteps:          &steps,
		SessionPolicyApply:      false,
	})
	if snap.Mode != "mixed" {
		t.Fatalf("mode = %s, want mixed", snap.Mode)
	}
	if got, _ := snap.Value(QuantityNextOutputTokens); got != 640 {
		t.Fatalf("next_output_tokens = %v, want candidate estimate 640", got)
	}
	if got, _ := snap.Value(QuantityRemainingTurns); got != 4 {
		t.Fatalf("remaining_turns = %v, want prior 4", got)
	}
	if got, _ := snap.Value(QuantityRemainingSteps); got != 5 {
		t.Fatalf("remaining_steps = %v, want 5", got)
	}
	if got, _ := snap.Value(QuantityRemainingTokens); got != 3200 {
		t.Fatalf("remaining_tokens = %v, want 5*640", got)
	}
	cloned := snap.Clone()
	*cloned.Quantities[0].Value = 1
	if got, _ := snap.Value(QuantityInputTokens); got != 2000 {
		t.Fatalf("clone mutated original: %v", got)
	}
}
