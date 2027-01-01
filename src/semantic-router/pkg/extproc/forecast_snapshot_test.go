package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

func TestForecastFromContextKeepsTurnsAndStepsSeparate(t *testing.T) {
	configured := 1180
	candidate := 640
	ctx := &RequestContext{
		SessionID:            "sess-1",
		VSRContextTokenCount: 2000,
		VSRSelectedDecision: &config.Decision{
			Algorithm: &config.AlgorithmConfig{
				MultiFactor: &config.MultiFactorSelectionConfig{ExpectedOutputTokens: &configured},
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
			trace:  &sessionpolicy.Trace{Evidence: sessionpolicy.Evidence{Requests: 5}},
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
	if got, _ := snap.Value(forecast.QuantityRemainingTurns); got != 3 {
		t.Fatalf("remaining_turns = %v, want default 3", got)
	}
	if got, _ := snap.Value(forecast.QuantityRemainingSteps); got != 5 {
		t.Fatalf("remaining_steps = %v, want 5", got)
	}
	if got, _ := snap.Value(forecast.QuantityRemainingTokens); got != 3200 {
		t.Fatalf("remaining_tokens = %v, want 5*640", got)
	}
	for _, quantity := range snap.Quantities {
		if quantity.Name == forecast.QuantityRemainingTurns && !quantity.Apply {
			t.Fatal("remaining_turns must stay applied for cache economics")
		}
		if quantity.Name == forecast.QuantityRemainingTokens && quantity.Apply {
			t.Fatal("remaining_tokens must stay observe-only")
		}
	}
}
