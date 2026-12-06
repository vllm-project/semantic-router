package extproc

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// estimateDecider answers both estimate questions about each candidate, by
// the candidate's first line, and holds the candidate named slow until the
// call's deadline.
type estimateDecider struct {
	mu          sync.Mutex
	deployments []string
	requests    []modelservice.Request
	success     map[string]float64
}

func (d *estimateDecider) Card(ctx context.Context, _ string) (modelservice.ModelCard, error) {
	if _, bounded := ctx.Deadline(); !bounded {
		panic("estimate discovery must have a preparation deadline")
	}
	return modelservice.ModelCard{Surfaces: []string{"decisions"}, QuestionTypes: []string{"noul", "choice"}}, nil
}

func (d *estimateDecider) Decide(ctx context.Context, deployment string, request modelservice.Request) (modelservice.Response, error) {
	d.mu.Lock()
	d.deployments = append(d.deployments, deployment)
	d.requests = append(d.requests, request)
	d.mu.Unlock()
	model, _, _ := strings.Cut(request.Parts[estimateCandidatePart], ":")
	model, _, _ = strings.Cut(model, "\n")
	if model == "slow" {
		<-ctx.Done()
		return modelservice.Response{}, ctx.Err()
	}
	return modelservice.Response{Answers: map[string]modelservice.Answer{
		candidateSuccessQuestionID: {Type: "noul", Noul: d.success[model]},
		outputLengthQuestionID: {Type: "choice", Choice: "256_to_1k", Probabilities: map[string]float64{
			"under_256": .25, "256_to_1k": .75, "1k_to_4k": 0, "over_4k": 0,
		}},
	}}, nil
}

func estimatesConfig(t *testing.T) *config.RouterConfig {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
providers:
  defaults: {model: qwen}
  models:
    - name: qwen
      description: General model with optional reasoning
      backend_refs: [{name: qwen, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
    - name: slow
      backend_refs: [{name: slow, endpoint: "127.0.0.1:8001", protocol: http, weight: 1}]
recipes:
  - name: default
    decisions:
      - name: choose
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs:
          - {model: qwen, use_reasoning: false}
          - {model: qwen, use_reasoning: true, reasoning_effort: high, reasoning_description: "Slower, for multi-step problems"}
          - {model: slow}
        algorithm:
          type: multi_factor
          multi_factor:
            estimates:
              mode: observe
              timeout_ms: 50
global:
  model_catalog:
    system:
      decision_model: {deployment: primary}
    deployments:
      primary:
        provider: model_runtime
        artifact: vllm-sr/Vela-2.0-4B
`))
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// A decision with estimates asks the decision model both questions about
// each candidate, one state per candidate that tells two efforts of a model
// apart, records the answers, and selects as it would without them. A
// candidate whose answer misses the deadline is marked so.
func TestMultiFactorEstimatesAskTheDecisionModelAboutEachCandidate(t *testing.T) {
	cfg := estimatesConfig(t)
	decision := cfg.GetDecisionByName("choose")
	decider := &estimateDecider{success: map[string]float64{"qwen": .6}}
	cards, err := prepareDecisionSelectionCards(cfg, decider)
	if err != nil {
		t.Fatal(err)
	}
	if _, prepared := cards["primary"]; !prepared {
		t.Fatal("the estimating deployment's card was not prepared")
	}
	router := &OpenAIRouter{Config: cfg, decisionDecider: decider, decisionCards: cards}
	selCtx := func() *selection.SelectionContext {
		return &selection.SelectionContext{Query: "If 3x + 7 = 22, what is x?", DecisionName: decision.Name, CandidateModels: decision.ModelRefs}
	}
	selector := router.selectorForDecisionMethod(router.getSelectionMethod(decision.Algorithm), decision.Algorithm, nil)
	result, err := selector.Select(t.Context(), selCtx())
	if err != nil {
		t.Fatal(err)
	}
	base, err := selection.NewMultiFactorSelector(buildMultiFactorSelectionConfig(decision.Algorithm.MultiFactor)).Select(t.Context(), selCtx())
	if err != nil {
		t.Fatal(err)
	}
	if result.SelectedModel != base.SelectedModel {
		t.Fatalf("estimates changed the selection: %s, want %s", result.SelectedModel, base.SelectedModel)
	}

	if len(decider.requests) != 3 {
		t.Fatalf("asked %d states, want one per candidate", len(decider.requests))
	}
	described := map[string]bool{}
	for index, request := range decider.requests {
		if decider.deployments[index] != "primary" || request.Parts[estimateRequestPart] != "If 3x + 7 = 22, what is x?" || len(request.Questions) != 2 ||
			request.Questions[0].ID != candidateSuccessQuestionID || request.Questions[1].ID != outputLengthQuestionID {
			t.Fatalf("state %d asked %s: %+v", index, decider.deployments[index], request)
		}
		described[request.Parts[estimateCandidatePart]] = true
	}
	for _, want := range []string{
		"qwen: General model with optional reasoning\nReasoning: off",
		"qwen: General model with optional reasoning\nReasoning: on, effort high\nSlower, for multi-step problems",
		"slow\nReasoning: off",
	} {
		if !described[want] {
			t.Fatalf("no state describes %q: %v", want, described)
		}
	}

	estimates := result.MultiFactor.Estimates
	if estimates == nil || estimates.Mode != config.MultiFactorEstimatesModeObserve || len(estimates.Candidates) != 3 {
		t.Fatalf("estimates = %+v", estimates)
	}
	for _, estimate := range estimates.Candidates[:2] {
		if estimate.Status != selectiontrace.EstimateAvailable || *estimate.SuccessProbability != .6 ||
			*estimate.ExpectedOutputTokens != 512 || estimate.Deployment != "primary" {
			t.Fatalf("estimate = %+v", estimate)
		}
	}
	if late := estimates.Candidates[2]; late.Status != selectiontrace.EstimateDeadlineExceeded || late.SuccessProbability != nil {
		t.Fatalf("late estimate = %+v", late)
	}
}

// A deployment that is not ready leaves every candidate unestimated, and the
// selection goes on.
func TestMultiFactorEstimatesWithoutACard(t *testing.T) {
	cfg := estimatesConfig(t)
	decision := cfg.GetDecisionByName("choose")
	router := &OpenAIRouter{Config: cfg, decisionDecider: &estimateDecider{}}
	result, err := router.newDecisionMultiFactorSelector(decision.Algorithm.MultiFactor).Select(t.Context(), &selection.SelectionContext{
		Query: "test", CandidateModels: decision.ModelRefs,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, estimate := range result.MultiFactor.Estimates.Candidates {
		if estimate.Status != selectiontrace.EstimateUnavailable || estimate.Reason != "not_ready" {
			t.Fatalf("estimate = %+v", estimate)
		}
	}
}

// budgetEstimatesConfig is a multi_factor decision with estimates over two
// models that price only output, small at $1,000 and large at $4,000 per
// million tokens, with the decision's plugins as YAML.
func budgetEstimatesConfig(t *testing.T, plugins string) *config.RouterConfig {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(strings.Replace(budgetEstimatesYAML, "{{plugins}}", plugins, 1)))
	require.NoError(t, err)
	return cfg
}

const budgetEstimatesYAML = `version: v0.5
providers:
  defaults: {model: small}
  models:
    - name: small
      pricing: {currency: USD, completion_per_1m: 1000}
      backend_refs: [{name: small, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
    - name: large
      pricing: {currency: USD, completion_per_1m: 4000}
      backend_refs: [{name: large, endpoint: "127.0.0.1:8001", protocol: http, weight: 1}]
recipes:
  - name: default
    decisions:
      - name: choose
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: small}, {model: large}]
        algorithm:
          type: multi_factor
          multi_factor:
            estimates: {mode: observe}
{{plugins}}
global:
  model_catalog:
    system:
      decision_model: {deployment: primary}
    deployments:
      primary:
        provider: model_runtime
        artifact: vllm-sr/Vela-2.0-4B
`

// Live selection and Preview bound each estimate by the output budget the
// backend receives: the caller's max_tokens or max_completion_tokens, after
// the decision's max_tokens_limit, without candidate requirements. The
// estimating model answers 25% under_256 and 75% 256_to_1k, 512 tokens
// unbounded.
func TestLiveAndPreviewEstimateWithinTheEffectiveOutputBudget(t *testing.T) {
	capped := `        plugins:
          - type: request_params
            configuration: {max_tokens_limit: 128}`
	for _, test := range []struct {
		name, limit, plugins string
		capacity, expected   int
	}{
		{name: "max_tokens", limit: `"max_tokens":256`, capacity: 256, expected: 224},
		{name: "max_completion_tokens", limit: `"max_completion_tokens":256`, capacity: 256, expected: 224},
		{name: "decision max_tokens_limit", limit: `"max_tokens":1024`, plugins: capped, capacity: 128, expected: 128},
	} {
		t.Run(test.name, func(t *testing.T) {
			cfg := budgetEstimatesConfig(t, test.plugins)
			decider := &estimateDecider{success: map[string]float64{"small": .6, "large": .8}}
			cards, err := prepareDecisionSelectionCards(cfg, decider)
			require.NoError(t, err)
			router := &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg), decisionDecider: decider, decisionCards: cards}
			classifier, err := classification.NewClassifier(cfg)
			require.NoError(t, err)
			t.Cleanup(func() { _ = classifier.Close() })
			router.Classifier = classifier
			body := `{"model":"vllm-sr/auto",` + test.limit + `,"messages":[{"role":"user","content":"Summarize the plot of Hamlet."}]}`

			ctx := &RequestContext{Headers: map[string]string{}}
			require.NoError(t, router.processRequestHeaders(NewMockStream(nil), newRequestHeaders("POST", "/v1/chat/completions"), ctx))
			stream := NewMockStream(nil)
			require.NoError(t, router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
				RequestBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
			}, ctx))
			require.NotEmpty(t, stream.Responses)
			require.Nil(t, stream.Responses[len(stream.Responses)-1].GetImmediateResponse())

			service := services.NewClassificationService(classifier, cfg)
			service.SetEvalModelSelector(router)
			var request services.IntentRequest
			require.NoError(t, json.Unmarshal([]byte(body), &request))
			preview, err := service.ClassifyIntentForEval(context.Background(), request)
			require.NoError(t, err)
			require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
			require.Equal(t, ctx.VSRSelectedModel, preview.SelectedModel)

			for name, trace := range map[string]*selectiontrace.MultiFactorObjective{"live": ctx.VSRSelectionTrace, "preview": preview.SelectionTrace} {
				require.NotNil(t, trace, name)
				require.NotNil(t, trace.Estimates, name)
				require.Len(t, trace.Estimates.Candidates, 2, name)
				for _, estimate := range trace.Estimates.Candidates {
					require.Equal(t, selectiontrace.EstimateAvailable, estimate.Status, "%s: %+v", name, estimate)
					require.NotNil(t, estimate.OutputCapacity, name)
					require.Equal(t, test.capacity, *estimate.OutputCapacity, name)
					require.Equal(t, test.expected, *estimate.ExpectedOutputTokens, name)
					require.NotNil(t, estimate.EstimatedCost, name)
					price := map[string]float64{"small": 1000, "large": 4000}[estimate.Candidate.Model]
					require.InDelta(t, float64(test.expected)*price/1_000_000, *estimate.EstimatedCost, 1e-12, name)
				}
			}
		})
	}
}

// Live selection and Preview price the request's input without its output
// limit: the window filters count the limit with the input, but the estimate
// already prices the expected output, so a larger max_tokens leaves the
// estimated cost of the same prompt unchanged.
func TestLiveAndPreviewPriceTheInputWithoutTheOutputLimit(t *testing.T) {
	yaml := strings.ReplaceAll(strings.Replace(budgetEstimatesYAML, "{{plugins}}", "", 1),
		"completion_per_1m: ", "prompt_per_1m: ")
	cfg, err := config.ParseYAMLBytes([]byte(yaml))
	require.NoError(t, err)
	costs := map[string][]float64{}
	for _, limit := range []string{"", `"max_tokens":256,`, `"max_tokens":16384,`} {
		body := `{"model":"vllm-sr/auto",` + limit + `"messages":[{"role":"user","content":"Summarize the plot of Hamlet."}]}`
		for name, trace := range liveAndPreviewTraces(t, cfg, body) {
			require.NotNil(t, trace, name)
			require.NotNil(t, trace.Estimates, name)
			for _, estimate := range trace.Estimates.Candidates {
				require.Equal(t, selectiontrace.EstimateAvailable, estimate.Status, "%s: %+v", name, estimate)
				require.NotNil(t, estimate.EstimatedCost, name)
				key := name + "/" + estimate.Candidate.Model
				costs[key] = append(costs[key], *estimate.EstimatedCost)
			}
		}
	}
	require.Len(t, costs, 4)
	for key, values := range costs {
		require.Len(t, values, 3, key)
		// The prompt is a few dozen tokens at $1,000 or $4,000 per million.
		require.Greater(t, values[0], 0.0, key)
		require.Less(t, values[0], 0.5, key)
		require.InDelta(t, values[0], values[1], 1e-12, key)
		require.InDelta(t, values[0], values[2], 1e-12, key)
	}
}

// liveAndPreviewTraces routes one request body live and through Preview and
// returns both selection traces after checking that they chose alike.
func liveAndPreviewTraces(t *testing.T, cfg *config.RouterConfig, body string) map[string]*selectiontrace.MultiFactorObjective {
	t.Helper()
	decider := &estimateDecider{success: map[string]float64{"small": .6, "large": .8}}
	cards, err := prepareDecisionSelectionCards(cfg, decider)
	require.NoError(t, err)
	router := &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg), decisionDecider: decider, decisionCards: cards}
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = classifier.Close() })
	router.Classifier = classifier

	ctx := &RequestContext{Headers: map[string]string{}}
	require.NoError(t, router.processRequestHeaders(NewMockStream(nil), newRequestHeaders("POST", "/v1/chat/completions"), ctx))
	stream := NewMockStream(nil)
	require.NoError(t, router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
	}, ctx))
	require.NotEmpty(t, stream.Responses)
	require.Nil(t, stream.Responses[len(stream.Responses)-1].GetImmediateResponse())

	service := services.NewClassificationService(classifier, cfg)
	service.SetEvalModelSelector(router)
	var request services.IntentRequest
	require.NoError(t, json.Unmarshal([]byte(body), &request))
	preview, err := service.ClassifyIntentForEval(context.Background(), request)
	require.NoError(t, err)
	require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
	require.Equal(t, ctx.VSRSelectedModel, preview.SelectedModel)
	return map[string]*selectiontrace.MultiFactorObjective{"live": ctx.VSRSelectionTrace, "preview": preview.SelectionTrace}
}

// In apply mode, live selection and Preview choose with the estimates. The
// estimating model answers 512 expected tokens for both candidates within a
// 1,024-token budget, so small costs $0.512 at P(success) 0.6 and large
// $2.048 at 0.8. Without estimates the utility objective compares with the
// weights, and the cheaper small wins on the configured budget. With a
// correct answer worth $10, large's utility of 5.952 beats small's 5.488; a
// $1 estimated cost ceiling leaves only small.
func TestLiveAndPreviewApplyTheEstimates(t *testing.T) {
	for _, test := range []struct {
		name, slo string
		selected  string
		eligible  []string
	}{
		{name: "utility", selected: "large"},
		{name: "utility within an estimated cost ceiling", slo: "            slo: {max_estimated_cost: 1}\n", selected: "small", eligible: []string{"small"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			source := strings.Replace(budgetEstimatesYAML, "            estimates: {mode: observe}\n",
				"            objective: {strategy: utility, value_per_success: 10}\n"+test.slo+
					"            estimates: {mode: apply}\n", 1)
			cfg, err := config.ParseYAMLBytes([]byte(strings.Replace(source, "{{plugins}}\n", "", 1)))
			require.NoError(t, err)
			decider := &estimateDecider{success: map[string]float64{"small": .6, "large": .8}}
			cards, err := prepareDecisionSelectionCards(cfg, decider)
			require.NoError(t, err)
			router := &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg), decisionDecider: decider, decisionCards: cards}
			classifier, err := classification.NewClassifier(cfg)
			require.NoError(t, err)
			t.Cleanup(func() { _ = classifier.Close() })
			router.Classifier = classifier
			body := `{"model":"vllm-sr/auto","max_tokens":1024,"messages":[{"role":"user","content":"Prove that there are infinitely many primes."}]}`

			ctx := &RequestContext{Headers: map[string]string{}}
			require.NoError(t, router.processRequestHeaders(NewMockStream(nil), newRequestHeaders("POST", "/v1/chat/completions"), ctx))
			stream := NewMockStream(nil)
			require.NoError(t, router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
				RequestBody: &ext_proc.HttpBody{Body: []byte(body), EndOfStream: true},
			}, ctx))
			require.NotEmpty(t, stream.Responses)
			require.Nil(t, stream.Responses[len(stream.Responses)-1].GetImmediateResponse())
			require.Equal(t, test.selected, ctx.VSRSelectedModel)
			if test.eligible != nil {
				eligible := []string{}
				for _, ref := range ctx.VSREligibleModelRefs {
					eligible = append(eligible, ref.Model)
				}
				require.Equal(t, test.eligible, eligible, "later choices must stay within the ceiling")
			}

			service := services.NewClassificationService(classifier, cfg)
			service.SetEvalModelSelector(router)
			var request services.IntentRequest
			require.NoError(t, json.Unmarshal([]byte(body), &request))
			preview, err := service.ClassifyIntentForEval(context.Background(), request)
			require.NoError(t, err)
			require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
			require.Equal(t, test.selected, preview.SelectedModel)

			for name, trace := range map[string]*selectiontrace.MultiFactorObjective{"live": ctx.VSRSelectionTrace, "preview": preview.SelectionTrace} {
				require.NotNil(t, trace, name)
				estimates := trace.Estimates
				require.NotNil(t, estimates, name)
				require.Equal(t, config.MultiFactorEstimatesModeApply, estimates.Mode, name)
				require.True(t, estimates.Applied, name)
				require.Empty(t, estimates.FallbackReason, name)
				require.Equal(t, "small", estimates.BaseChoice.Model, name)
				require.Equal(t, test.selected, estimates.EstimateChoice.Model, name)
				for _, estimate := range estimates.Candidates {
					require.Equal(t, 512, *estimate.ExpectedOutputTokens, name)
				}
			}
		})
	}
}
