package selectiontrace

import (
	"encoding/json"
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestMultiFactorObjectiveClone(t *testing.T) {
	var absent *MultiFactorObjective
	if absent.Clone() != nil {
		t.Fatal("nil trace became recorded evidence")
	}
	zero, enabled := 0.0, true
	ref := config.ModelRef{
		Model: "model", LoRAName: "adapter", Weight: 2,
		ModelReasoningControl: config.ModelReasoningControl{UseReasoning: &enabled, ReasoningEffort: "high"},
	}
	original := &MultiFactorObjective{
		Stages: []ObjectiveStage{{
			Factor: "latency", Metric: "ttft", Percentile: 95, Action: StageSkipped,
			Reason: IncompleteLatencyCoverage, Total: 2, Available: 1,
			Candidates: []CandidateValue{{Candidate: ref, Value: &zero}, {Candidate: config.ModelRef{Model: "unknown"}}},
		}},
		FinalSurvivors: []config.ModelRef{ref},
	}
	cloned := original.Clone()
	if !reflect.DeepEqual(original, cloned) {
		t.Fatal("clone changed evidence")
	}
	cloned.Stages[0].Action = StageApplied
	cloned.Stages[0].Candidates[0].Candidate.Model = "changed"
	*cloned.Stages[0].Candidates[0].Candidate.UseReasoning = false
	*cloned.Stages[0].Candidates[0].Value = 4
	cloned.Stages[0].Candidates[1].EliminationReason = MissingMeasurement
	cloned.FinalSurvivors[0].Model = "changed"
	*cloned.FinalSurvivors[0].UseReasoning = false
	if original.Stages[0].Action != StageSkipped || original.Stages[0].Candidates[0].Candidate.Model != "model" ||
		!enabled || zero != 0 || original.Stages[0].Candidates[1].EliminationReason != "" || original.FinalSurvivors[0].Model != "model" {
		t.Fatal("clone mutation crossed the persistence boundary")
	}
	for _, trace := range []*MultiFactorObjective{
		{},
		{Stages: []ObjectiveStage{}, FinalSurvivors: []config.ModelRef{}},
		{Stages: []ObjectiveStage{{}, {Candidates: []CandidateValue{}}}},
	} {
		if !reflect.DeepEqual(trace, trace.Clone()) {
			t.Fatal("clone changed nil/empty evidence shape")
		}
	}
}

func TestCandidateEstimatesClone(t *testing.T) {
	probability, tokens, capacity, cost, enabled := .86, 1180, 6400, .00041, true
	bands := map[string]float64{"under_256": .1, "256_to_1k": .3, "1k_to_4k": .5, "over_4k": .1}
	ref := config.ModelRef{Model: "qwen3-8b", ModelReasoningControl: config.ModelReasoningControl{UseReasoning: &enabled, ReasoningEffort: "high"}}
	base, chosen := config.ModelRef{Model: "qwen3-8b"}, ref
	chosen.UseReasoning = &enabled
	original := &MultiFactorObjective{Estimates: &CandidateEstimates{Mode: "apply", Applied: true, BaseChoice: &base, EstimateChoice: &chosen, Candidates: []CandidateEstimate{
		{Candidate: ref, Status: EstimateAvailable, SuccessProbability: &probability, ExpectedOutputTokens: &tokens, OutputLengthProbabilities: bands, OutputCapacity: &capacity, EstimatedCost: &cost, Currency: "USD", Source: EstimateSourceSystemOne, Deployment: "primary"},
		{Candidate: config.ModelRef{Model: "qwen3-8b"}, Status: EstimateDeadlineExceeded, Reason: "timeout", Source: EstimateSourceSystemOne},
	}}}
	cloned := original.Clone()
	if !reflect.DeepEqual(original, cloned) {
		t.Fatal("clone changed the estimates")
	}
	*cloned.Estimates.Candidates[0].SuccessProbability = 0
	*cloned.Estimates.Candidates[0].ExpectedOutputTokens = 0
	cloned.Estimates.Candidates[0].OutputLengthProbabilities["over_4k"] = 0
	*cloned.Estimates.Candidates[0].OutputCapacity = 0
	*cloned.Estimates.Candidates[0].EstimatedCost = 0
	*cloned.Estimates.Candidates[0].Candidate.UseReasoning = false
	cloned.Estimates.Candidates[1].Status = EstimateAvailable
	cloned.Estimates.BaseChoice.Model = "changed"
	cloned.Estimates.EstimateChoice.ReasoningEffort = "low"
	if probability != .86 || tokens != 1180 || bands["over_4k"] != .1 || capacity != 6400 || cost != .00041 || !enabled || original.Estimates.Candidates[1].Status != EstimateDeadlineExceeded ||
		base.Model != "qwen3-8b" || chosen.ReasoningEffort != "high" {
		t.Fatal("clone mutation crossed the persistence boundary")
	}
	for _, trace := range []*MultiFactorObjective{
		{Estimates: &CandidateEstimates{}},
		{Estimates: &CandidateEstimates{Candidates: []CandidateEstimate{}}},
	} {
		if !reflect.DeepEqual(trace, trace.Clone()) {
			t.Fatal("clone changed empty estimates")
		}
	}
}

// A weighted objective records no stages or survivors, so a trace of its
// estimates alone carries neither.
func TestEstimatesOnlyTraceOmitsObjectiveMembers(t *testing.T) {
	encoded, err := json.Marshal(&MultiFactorObjective{Estimates: &CandidateEstimates{Mode: "observe", Candidates: []CandidateEstimate{}}})
	if err != nil {
		t.Fatal(err)
	}
	if string(encoded) != `{"estimates":{"mode":"observe","applied":false,"candidates":[]}}` {
		t.Fatalf("encoded %s", encoded)
	}
}

// A fallback records why the estimates did not choose, and the base choice.
func TestEstimateFallbackJSON(t *testing.T) {
	encoded, err := json.Marshal(&CandidateEstimates{
		Mode: "apply", FallbackReason: FallbackEstimateUnavailable,
		BaseChoice: &config.ModelRef{Model: "tiny"}, Candidates: []CandidateEstimate{},
	})
	if err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded["applied"] != false || decoded["fallback_reason"] != "estimate_unavailable" || decoded["estimate_choice"] != nil {
		t.Fatalf("encoded %s", encoded)
	}
	if choice, ok := decoded["base_choice"].(map[string]any); !ok || choice["Model"] != "tiny" {
		t.Fatalf("encoded %s", encoded)
	}
}
