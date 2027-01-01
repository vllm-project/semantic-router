package forecast

import "testing"

func TestPredictUsesLoadedGBMHeads(t *testing.T) {
	model := &Model{
		Kind:      "histgbm_forecast",
		CatFields: []string{"model"},
		NumFields: []string{"prompt_tokens", "turn_index"},
		Maps: map[string]map[string]int{
			"model": {"backend-a": 0},
		},
		Heads: map[string]ExportedHead{
			QuantityRemainingTurns: {
				Baseline:      4,
				MissingBin:    255,
				BinThresholds: [][]float64{{}, {}},
				Trees: [][]TreeNode{{
					{Leaf: true, Value: 1},
				}},
			},
			QuantityRemainingSteps: {
				Baseline:      2,
				MissingBin:    255,
				BinThresholds: [][]float64{{}, {}},
				Trees: [][]TreeNode{{
					{Leaf: true, Value: 1},
				}},
			},
			QuantityNextOutputTokens: {
				Baseline:      100,
				MissingBin:    255,
				BinThresholds: [][]float64{{}, {}},
				Trees: [][]TreeNode{{
					{Leaf: true, Value: 20},
				}},
			},
		},
	}
	snap := Predict(Evidence{
		InputTokens: 32,
		TurnIndex:   0,
		ModelName:   "backend-a",
		Model:       model,
	})
	if got, _ := snap.Value(QuantityRemainingTurns); got != 5 {
		t.Fatalf("remaining_turns = %v, want GBM 5", got)
	}
	if got, _ := snap.Value(QuantityRemainingSteps); got != 3 {
		t.Fatalf("remaining_steps = %v, want GBM 3", got)
	}
	if got, _ := snap.Value(QuantityNextOutputTokens); got != 120 {
		t.Fatalf("next_output_tokens = %v, want GBM 120", got)
	}

	history := Predict(Evidence{
		InputTokens:         32,
		InstructionRequests: []int{2, 2},
		InstructionOutputs:  []int{400, 400},
		ModelName:           "backend-a",
		Model:               model,
	})
	if got, _ := history.Value(QuantityNextOutputTokens); got != 120 {
		t.Fatalf("GBM should outrank session output history, got %v", got)
	}
}
