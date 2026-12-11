package selection

import (
	"context"
	"errors"
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

// A pool where the estimates and the base selection disagree. With 1,000
// input tokens and no output forecast, the base cost factor prices input only,
// and there is no quality index, so every base objective picks tiny, the
// cheapest.
// The estimated request costs are:
//
//	qwen, reasoning off:  (1000*1 + 128*2) / 1e6    = 0.001256, P = 0.40
//	qwen, effort high:    (1000*1 + 1600*2) / 1e6   = 0.004200, P = 0.86
//	tiny, reasoning off:  (1000*0.1 + 128*0.2) / 1e6 = 0.0001256, P = 0.20
var (
	estimatedPool = []config.ModelRef{effortRef("qwen", ""), effortRef("qwen", "high"), effortRef("tiny", "")}
	pooledPrices  = map[string]config.ModelParams{
		"qwen": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 2}},
		"tiny": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: .1, CompletionPer1M: .2}},
	}
	pooledAnswers = map[string]CandidateAnswer{
		"qwen/":     {Status: selectiontrace.EstimateAvailable, SuccessProbability: .4, OutputLength: lengths(1, 0, 0, 0)},
		"qwen/high": {Status: selectiontrace.EstimateAvailable, SuccessProbability: .86, OutputLength: lengths(0, .5, .5, 0)},
		"tiny/":     {Status: selectiontrace.EstimateAvailable, SuccessProbability: .2, OutputLength: lengths(1, 0, 0, 0)},
	}
	qualityFirst = MultiFactorObjective{
		Strategy:   config.MultiFactorObjectiveLexicographic,
		Priorities: []MultiFactorPriority{{Factor: config.MultiFactorFactorQuality}, {Factor: config.MultiFactorFactorCost}},
	}
)

func pooledSelector(mode string, objective MultiFactorObjective, answers map[string]CandidateAnswer, adjust func(*MultiFactorConfig)) (*MultiFactorSelector, *estimateRecorder) {
	recorder := &estimateRecorder{answers: answers}
	cfg := DefaultMultiFactorConfig()
	cfg.Objective = objective
	cfg.Estimates = recorder.estimates()
	cfg.Estimates.Mode = mode
	if adjust != nil {
		adjust(cfg)
	}
	return buildMFSelector(cfg, pooledPrices, func(string) int { return 0 }, nil, func(string, int) (float64, bool) { return 0, false }), recorder
}

func selectPooled(t *testing.T, selector *MultiFactorSelector) *SelectionResult {
	t.Helper()
	result, err := selector.Select(context.Background(), &SelectionContext{Query: "If 3x + 7 = 22, what is x?", CandidateModels: estimatedPool, InputTokens: 1000})
	if err != nil {
		t.Fatal(err)
	}
	return result
}

func utility(value float64) MultiFactorObjective {
	return MultiFactorObjective{Strategy: config.MultiFactorObjectiveUtility, ValuePerSuccess: value}
}

func sameCandidate(got *config.ModelRef, want config.ModelRef) bool {
	return got != nil && CandidateIdentity(*got) == CandidateIdentity(want)
}

// In apply mode the objective reads each candidate's estimated success
// probability as quality and its estimated request cost as cost, and records
// the choice it would have made without them.
func TestApplyEstimatesChooseWithEstimatedQualityAndCost(t *testing.T) {
	weighted := MultiFactorObjective{Strategy: config.MultiFactorObjectiveWeighted}
	tests := []struct {
		name      string
		objective MultiFactorObjective
		base      config.ModelRef
		chosen    config.ModelRef
	}{
		// Normalized over the pool, qwen off balances quality and cost best.
		{name: "weighted", objective: weighted, base: estimatedPool[2], chosen: estimatedPool[0]},
		// Quality first: the highest estimated success probability.
		{name: "lexicographic", objective: qualityFirst, base: estimatedPool[2], chosen: estimatedPool[1]},
		// 0.01*0.86 - 0.0042 = 0.0044 beats 0.002744 and 0.0018744; without
		// estimates, utility compares with the weights.
		{name: "utility", objective: utility(.01), base: estimatedPool[2], chosen: estimatedPool[1]},
		// A correct answer worth a tenth as much makes tiny's 0.0000744 the
		// only positive utility.
		{name: "utility at a lower value", objective: utility(.001), base: estimatedPool[2], chosen: estimatedPool[2]},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			selector, recorder := pooledSelector(config.MultiFactorEstimatesModeApply, test.objective, pooledAnswers, nil)
			result := selectPooled(t, selector)
			if !reflect.DeepEqual(*result.SelectedCandidate, test.chosen) {
				t.Fatalf("selected %+v, want %+v", *result.SelectedCandidate, test.chosen)
			}
			estimates := result.MultiFactor.Estimates
			if estimates.Mode != config.MultiFactorEstimatesModeApply || !estimates.Applied || estimates.FallbackReason != "" ||
				!sameCandidate(estimates.EstimateChoice, test.chosen) || !sameCandidate(estimates.BaseChoice, test.base) {
				t.Fatalf("estimates = %+v, base choice %+v, estimate choice %+v", estimates, estimates.BaseChoice, estimates.EstimateChoice)
			}
			if len(recorder.asked) != 1 || len(estimates.Candidates) != 3 {
				t.Fatalf("asked %v", recorder.asked)
			}
			if !strings.Contains(result.Reasoning, "estimates applied") {
				t.Fatalf("reasoning = %q", result.Reasoning)
			}
			for _, score := range result.CandidateScores {
				if score.Evidence != nil {
					t.Fatal("estimated quality was attributed to catalog evidence")
				}
			}
		})
	}
}

// The lexicographic stages record the estimated values they compared.
func TestApplyEstimatesTraceEstimatedValues(t *testing.T) {
	selector, _ := pooledSelector(config.MultiFactorEstimatesModeApply, qualityFirst, pooledAnswers, nil)
	result := selectPooled(t, selector)
	stages := result.MultiFactor.Stages
	if len(stages) != 1 || stages[0].Factor != config.MultiFactorFactorQuality || stages[0].Available != 3 {
		t.Fatalf("stages = %+v", stages)
	}
	for index, want := range []float64{.4, .86, .2} {
		if value := stages[0].Candidates[index].Value; value == nil || *value != want {
			t.Fatalf("candidate %d quality = %v, want %v", index, value, want)
		}
	}
	if len(result.MultiFactor.FinalSurvivors) != 1 || !reflect.DeepEqual(result.MultiFactor.FinalSurvivors[0], estimatedPool[1]) {
		t.Fatalf("survivors = %+v", result.MultiFactor.FinalSurvivors)
	}
}

// A candidate's utility depends only on its own estimate, so adding a
// candidate leaves the others' scores as they were.
func TestUtilityScoresDoNotDependOnThePool(t *testing.T) {
	selector, _ := pooledSelector(config.MultiFactorEstimatesModeApply, utility(.01), pooledAnswers, nil)
	pair, err := selector.Select(context.Background(), &SelectionContext{CandidateModels: estimatedPool[:2], InputTokens: 1000})
	if err != nil {
		t.Fatal(err)
	}
	all := selectPooled(t, selector)
	for _, ref := range estimatedPool[:2] {
		before, _ := pair.CandidateScores.Get(ref)
		after, _ := all.CandidateScores.Get(ref)
		if before != after {
			t.Fatalf("%+v scored %v with two candidates and %v with three", ref, before, after)
		}
	}
	high, _ := all.CandidateScores.Get(estimatedPool[1])
	if math.Abs(high-(.01*.86-.0042)) > 1e-12 || all.Score != high {
		t.Fatalf("utility of qwen high = %v, score %v", high, all.Score)
	}
}

// The estimated cost ceiling removes candidates before the objective. With
// quality first, that is CONCUR's per-request constrained rule: the most
// likely candidate within the budget.
func TestApplyEstimatesCostCeiling(t *testing.T) {
	ceiling := func(value float64, policy string) func(*MultiFactorConfig) {
		return func(cfg *MultiFactorConfig) {
			cfg.SLO.MaxEstimatedCost = value
			cfg.OnNoCandidates = policy
		}
	}
	for name, objective := range map[string]MultiFactorObjective{"lexicographic": qualityFirst, "utility": utility(.01)} {
		t.Run(name, func(t *testing.T) {
			selector, _ := pooledSelector(config.MultiFactorEstimatesModeApply, objective, pooledAnswers, ceiling(.002, ""))
			result := selectPooled(t, selector)
			if !reflect.DeepEqual(*result.SelectedCandidate, estimatedPool[0]) {
				t.Fatalf("selected %+v within a 0.002 ceiling", *result.SelectedCandidate)
			}
			if !strings.Contains(result.Reasoning, "estimated_cost_excluded=1") {
				t.Fatalf("reasoning = %q", result.Reasoning)
			}
			// Later learning and session policy stay within the ceiling.
			for _, ref := range result.EligibleModels {
				if CandidateIdentity(ref) == CandidateIdentity(estimatedPool[1]) {
					t.Fatalf("eligible models include a candidate over the ceiling: %+v", result.EligibleModels)
				}
			}
		})
	}
	t.Run("weighted objective keeps the ceiling as eligibility", func(t *testing.T) {
		selector, _ := pooledSelector(config.MultiFactorEstimatesModeApply, MultiFactorObjective{}, pooledAnswers, ceiling(.002, ""))
		result := selectPooled(t, selector)
		if len(result.EligibleModels) != 2 || !reflect.DeepEqual(result.EligibleModels, []config.ModelRef{estimatedPool[0], estimatedPool[2]}) {
			t.Fatalf("eligible models = %+v", result.EligibleModels)
		}
	})

	t.Run("no candidate fits", func(t *testing.T) {
		// cheapest picks the lowest estimated cost, which still exceeds the
		// ceiling; first picks the first candidate; fail refuses.
		selector, _ := pooledSelector(config.MultiFactorEstimatesModeApply, qualityFirst, pooledAnswers, ceiling(.0001, ""))
		result := selectPooled(t, selector)
		if !reflect.DeepEqual(*result.SelectedCandidate, estimatedPool[2]) || result.Reasoning != "multi_factor no-candidate policy: all_candidates_excluded_by_estimated_cost:cheapest" {
			t.Fatalf("cheapest: %+v (%s)", *result.SelectedCandidate, result.Reasoning)
		}
		if !result.MultiFactor.Estimates.Applied || !sameCandidate(result.MultiFactor.Estimates.EstimateChoice, estimatedPool[2]) {
			t.Fatalf("estimates = %+v", result.MultiFactor.Estimates)
		}
		selector, _ = pooledSelector(config.MultiFactorEstimatesModeApply, qualityFirst, pooledAnswers, ceiling(.0001, "first"))
		if result = selectPooled(t, selector); !reflect.DeepEqual(*result.SelectedCandidate, estimatedPool[0]) {
			t.Fatalf("first: %+v", *result.SelectedCandidate)
		}
		selector, _ = pooledSelector(config.MultiFactorEstimatesModeApply, qualityFirst, pooledAnswers, ceiling(.0001, "fail"))
		_, err := selector.Select(context.Background(), &SelectionContext{CandidateModels: estimatedPool, InputTokens: 1000})
		if !errors.Is(err, ErrNoEligibleCandidates) || !strings.Contains(err.Error(), "by estimated_cost") {
			t.Fatalf("fail: %v", err)
		}
	})
}

// Without everything the objective reads, apply mode selects exactly as
// without estimates, and records why.
func TestApplyEstimatesFallBackToTheBaseSelection(t *testing.T) {
	late := map[string]CandidateAnswer{
		"qwen/":     pooledAnswers["qwen/"],
		"qwen/high": pooledAnswers["qwen/high"],
		"tiny/":     {Status: selectiontrace.EstimateDeadlineExceeded, Reason: "deadline_exceeded"},
	}
	unpriced := func(cfg *MultiFactorConfig) {}
	tests := []struct {
		name      string
		objective MultiFactorObjective
		answers   map[string]CandidateAnswer
		params    map[string]config.ModelParams
		adjust    func(*MultiFactorConfig)
		reason    selectiontrace.EstimateFallbackReason
	}{
		{name: "late estimate, weighted", objective: MultiFactorObjective{}, answers: late, reason: selectiontrace.FallbackEstimateUnavailable},
		{name: "late estimate, lexicographic", objective: qualityFirst, answers: late, reason: selectiontrace.FallbackEstimateUnavailable},
		{name: "late estimate, utility", objective: utility(.01), answers: late, reason: selectiontrace.FallbackEstimateUnavailable},
		{
			name: "utility without rates", objective: utility(.01), answers: pooledAnswers, adjust: unpriced,
			params: map[string]config.ModelParams{"qwen": pooledPrices["qwen"]}, reason: selectiontrace.FallbackEstimatedCostUnavailable,
		},
		{
			name: "ceiling without rates", objective: qualityFirst, answers: pooledAnswers,
			adjust: func(cfg *MultiFactorConfig) { cfg.SLO.MaxEstimatedCost = 1 },
			params: map[string]config.ModelParams{"qwen": pooledPrices["qwen"]}, reason: selectiontrace.FallbackEstimatedCostUnavailable,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			params := pooledPrices
			if test.params != nil {
				params = test.params
			}
			build := func(estimates bool) *MultiFactorSelector {
				cfg := DefaultMultiFactorConfig()
				cfg.Objective = test.objective
				if test.adjust != nil {
					test.adjust(cfg)
				}
				if estimates {
					cfg.Estimates = (&estimateRecorder{answers: test.answers}).estimates()
					cfg.Estimates.Mode = config.MultiFactorEstimatesModeApply
				}
				return buildMFSelector(cfg, params, func(string) int { return 0 }, nil, func(string, int) (float64, bool) { return 0, false })
			}
			// Utility without estimates is the weighted objective.
			base := selectPooled(t, build(false))
			fallback := selectPooled(t, build(true))
			if !reflect.DeepEqual(fallback.SelectedCandidate, base.SelectedCandidate) || !reflect.DeepEqual(fallback.CandidateScores, base.CandidateScores) ||
				!reflect.DeepEqual(fallback.EligibleModels, base.EligibleModels) {
				t.Fatalf("fallback changed the selection:\nbase %+v\nfallback %+v", base, fallback)
			}
			estimates := fallback.MultiFactor.Estimates
			if estimates.Applied || estimates.FallbackReason != test.reason || estimates.EstimateChoice != nil ||
				!sameCandidate(estimates.BaseChoice, *base.SelectedCandidate) {
				t.Fatalf("estimates = %+v", estimates)
			}
			if !strings.Contains(fallback.Reasoning, "estimates not applied: "+string(test.reason)) {
				t.Fatalf("reasoning = %q", fallback.Reasoning)
			}
		})
	}

	// Weighted and lexicographic objectives read a missing estimated cost as
	// the cost factor reads a missing price, so they still apply.
	cfg := DefaultMultiFactorConfig()
	cfg.Objective = qualityFirst
	cfg.Estimates = (&estimateRecorder{answers: pooledAnswers}).estimates()
	cfg.Estimates.Mode = config.MultiFactorEstimatesModeApply
	selector := buildMFSelector(cfg, map[string]config.ModelParams{"qwen": pooledPrices["qwen"]}, nil, nil, nil)
	if result := selectPooled(t, selector); !result.MultiFactor.Estimates.Applied || !reflect.DeepEqual(*result.SelectedCandidate, estimatedPool[1]) {
		t.Fatalf("result = %+v", result.MultiFactor.Estimates)
	}
}

// In observe mode the selection is the base one, and the trace records the
// candidate the objective would have chosen with the estimates, ceiling
// included.
func TestObserveEstimatesRecordTheEstimateChoice(t *testing.T) {
	tests := []struct {
		name      string
		objective MultiFactorObjective
		ceiling   float64
		would     config.ModelRef
	}{
		{name: "lexicographic", objective: qualityFirst, would: estimatedPool[1]},
		{name: "lexicographic within a ceiling", objective: qualityFirst, ceiling: .002, would: estimatedPool[0]},
		{name: "utility", objective: utility(.01), would: estimatedPool[1]},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			selector, _ := pooledSelector(config.MultiFactorEstimatesModeObserve, test.objective, pooledAnswers, func(cfg *MultiFactorConfig) {
				cfg.SLO.MaxEstimatedCost = test.ceiling
			})
			result := selectPooled(t, selector)
			base, _ := pooledSelector(config.MultiFactorEstimatesModeObserve, test.objective, pooledAnswers, nil)
			base.config.Estimates = nil
			want := selectPooled(t, base)
			if !reflect.DeepEqual(result.SelectedCandidate, want.SelectedCandidate) || !reflect.DeepEqual(result.CandidateScores, want.CandidateScores) {
				t.Fatalf("observe mode changed the selection: %+v, want %+v", *result.SelectedCandidate, *want.SelectedCandidate)
			}
			estimates := result.MultiFactor.Estimates
			if estimates.Applied || estimates.FallbackReason != "" || !sameCandidate(estimates.BaseChoice, *want.SelectedCandidate) ||
				!sameCandidate(estimates.EstimateChoice, test.would) {
				t.Fatalf("estimates = %+v", estimates)
			}
			if strings.Contains(result.Reasoning, "estimates applied") {
				t.Fatalf("observe mode reasoning mentions estimates: %q", result.Reasoning)
			}
		})
	}
}

// Apply mode asks for the estimates before it reads the live signals, so the
// objective reads the load as it is once they are answered: the opposite of
// observe mode, whose selection is made before the wait.
func TestApplyEstimatesReadTheLiveSignalsAfterTheWait(t *testing.T) {
	load := map[string]int{"a": 0, "b": 4}
	cfg := DefaultMultiFactorConfig()
	cfg.Objective = MultiFactorObjective{
		Strategy:   config.MultiFactorObjectiveLexicographic,
		Priorities: []MultiFactorPriority{{Factor: config.MultiFactorFactorLoad}},
	}
	cfg.Estimates = &MultiFactorEstimates{
		Mode: config.MultiFactorEstimatesModeApply,
		Estimate: func(_ context.Context, _ string, refs []config.ModelRef) []CandidateAnswer {
			load["a"], load["b"] = load["b"], load["a"]
			answers := make([]CandidateAnswer, len(refs))
			for i := range answers {
				answers[i] = CandidateAnswer{Status: selectiontrace.EstimateAvailable, SuccessProbability: .5, OutputLength: lengths(1, 0, 0, 0)}
			}
			return answers
		},
	}
	selector := buildMFSelector(cfg, nil, func(model string) int { return load[model] }, nil, nil)
	result, err := selector.Select(context.Background(), &SelectionContext{CandidateModels: candidates("a", "b")})
	if err != nil {
		t.Fatal(err)
	}
	if result.SelectedModel != "b" || !result.MultiFactor.Estimates.Applied {
		t.Fatalf("selected %s on the load read before the estimates", result.SelectedModel)
	}
}

// The catalog quality floor is a hard filter in apply mode too: the estimates
// replace the values the objective compares, not eligibility.
func TestApplyEstimatesKeepTheCatalogQualityFloor(t *testing.T) {
	floor := 70.0
	cfg := DefaultMultiFactorConfig()
	cfg.Objective = qualityFirst
	cfg.QualityMinScore = &floor
	cfg.QualityOnMissing = config.QualityEvidenceOnMissingExclude
	cfg.Estimates = (&estimateRecorder{answers: map[string]CandidateAnswer{
		"weak/":   {Status: selectiontrace.EstimateAvailable, SuccessProbability: .9, OutputLength: lengths(1, 0, 0, 0)},
		"strong/": {Status: selectiontrace.EstimateAvailable, SuccessProbability: .6, OutputLength: lengths(1, 0, 0, 0)},
	}}).estimates()
	cfg.Estimates.Mode = config.MultiFactorEstimatesModeApply
	selector := buildMFSelector(cfg, map[string]config.ModelParams{
		"weak":   modelParamsWithTestQuality(.5),
		"strong": modelParamsWithTestQuality(.8),
	}, nil, nil, nil)
	result, err := selector.Select(context.Background(), &SelectionContext{CandidateModels: candidates("weak", "strong")})
	if err != nil {
		t.Fatal(err)
	}
	if result.SelectedModel != "strong" || !result.MultiFactor.Estimates.Applied {
		t.Fatalf("selected %s below the catalog floor", result.SelectedModel)
	}
}
