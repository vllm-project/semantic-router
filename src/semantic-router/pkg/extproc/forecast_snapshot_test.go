package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

func TestForecastFromContextKeepsTurnsAndStepsSeparate(t *testing.T) {
	candidate := 640
	ctx := &RequestContext{
		SessionID:            "sess-1",
		VSRContextTokenCount: 2000,
		VSRSelectedDecision: &config.Decision{
			Algorithm: &config.AlgorithmConfig{
				MultiFactor: &config.MultiFactorSelectionConfig{},
			},
		},
		VSRSelectionTrace: &selectiontrace.MultiFactorObjective{
			Estimates: &selectiontrace.CandidateEstimates{
				Applied: true,
				Candidates: []selectiontrace.CandidateEstimate{
					{
						Candidate:            config.ModelRef{Model: "backend-a"},
						ExpectedOutputTokens: &candidate,
					},
				},
			},
		},
		routingMemory: &routingMemoryRequest{
			policy: config.SessionPolicy{Mode: config.DecisionAdaptationModeApply},
			memory: &sessionpolicy.Memory{
				Records: []sessionpolicy.Record{{Requests: 5, OutputTokens: 1000}},
			},
			instruction: "next",
		},
	}
	snap := forecastFromContext(ctx, "backend-a")
	if snap == nil {
		t.Fatal("expected a forecast snapshot")
	}
	if snap.Scope != forecast.ScopeMain {
		t.Fatalf("scope = %s, want main", snap.Scope)
	}
	if got, _ := snap.Value(forecast.QuantityNextOutputTokens); got != 640 {
		t.Fatalf("next_output_tokens = %v, want candidate 640", got)
	}
	if _, ok := snap.Value(forecast.QuantityRemainingTurns); ok {
		t.Fatal("remaining_turns must stay unset without a loaded behavior model")
	}
	if _, ok := snap.Value(forecast.QuantityRemainingSteps); ok {
		t.Fatal("remaining_steps must stay unset without a loaded behavior model")
	}
	for _, quantity := range snap.Quantities {
		if quantity.Name == forecast.QuantityRemainingTokens && quantity.Apply {
			t.Fatal("remaining_tokens must stay observe-only")
		}
	}
}
