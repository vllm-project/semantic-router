package classification

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/runtimetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// A response owns its unanswered rules, even when it came from a backup.
// Without an answer response, unknowns still belong to the configured primary.
func TestSystemOneSignalFailoverUnknownAttribution(t *testing.T) {
	t.Setenv("TEST_FAILOVER_PRIMARY_KEY", "primary-test-key")
	t.Setenv("TEST_FAILOVER_SPARE_KEY", "spare-test-key")
	t.Setenv("TEST_FAILOVER_CPU_KEY", "cpu-test-key")
	for _, stage := range []string{config.SystemOneStageRequest, config.SystemOneStageResponse} {
		t.Run(stage, func(t *testing.T) {
			for _, test := range []struct {
				name, reason string
				change       func(*api.DecisionResponse)
				exhausted    bool
			}{
				{name: "complete backup response"},
				{name: "backup missing answer", reason: "missing_answer", change: func(response *api.DecisionResponse) {
					delete(response.Answers, "systemone:incomplete")
				}},
				{name: "backup answer error", reason: "invalid_model_output", change: func(response *api.DecisionResponse) {
					errorCode := api.ItemError("invalid_model_output")
					answer := response.Answers["systemone:incomplete"]
					answer.Error, answer.Noul, answer.InputCoverage = &errorCode, nil, nil
					response.Answers["systemone:incomplete"] = answer
				}},
				{name: "backup unknown coverage", reason: "input_coverage_unknown", change: func(response *api.DecisionResponse) {
					answer := response.Answers["systemone:incomplete"]
					answer.InputCoverage = nil
					response.Answers["systemone:incomplete"] = answer
				}},
				{name: "chain exhausted", reason: "unavailable", exhausted: true},
			} {
				t.Run(test.name, func(t *testing.T) {
					unavailable := func(w http.ResponseWriter, r *http.Request) {
						writeFailoverTestAnswer(w, r, http.StatusServiceUnavailable)
					}
					primary := newFailoverTestServer(t, "primary-test-key", unavailable)
					spare := newFailoverTestServer(t, "spare-test-key", unavailable)
					native := runtimetest.New(runtimetest.Model{ID: "backup-model"})
					handler := native.Handler()
					cpu := newFailoverTestServer(t, "cpu-test-key", func(w http.ResponseWriter, r *http.Request) {
						if r.URL.Path != "/v1/decisions" {
							handler.ServeHTTP(w, r)
							return
						}
						if test.exhausted {
							unavailable(w, r)
							return
						}
						recorded := httptest.NewRecorder()
						handler.ServeHTTP(recorded, r)
						var response api.DecisionResponse
						if err := json.Unmarshal(recorded.Body.Bytes(), &response); err != nil || recorded.Code != http.StatusOK {
							t.Errorf("backup response: status %d, decode error %v", recorded.Code, err)
							http.Error(w, "invalid test response", http.StatusInternalServerError)
							return
						}
						if test.change != nil {
							test.change(&response)
						}
						w.Header().Set("Content-Type", "application/json")
						if err := json.NewEncoder(w).Encode(response); err != nil {
							t.Errorf("encode backup response: %v", err)
						}
					})
					classifier := newFailoverTestClassifier(t, primary.URL, spare.URL, cpu.URL)
					var rules []askedRule
					for _, name := range []string{"answered", "incomplete"} {
						rules = append(rules, systemOneAsked(config.SystemOneRule{
							Name: name, Deployment: "primary", Stage: stage, Coverage: config.SystemOneCoverageFull,
							Input:    config.SystemOneInput{Answer: stage == config.SystemOneStageResponse},
							Question: config.SystemOneQuestion{Type: config.SystemOneQuestionNoul, Instructions: "Does this need tools?"},
						}))
					}
					ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
					defer cancel()
					results := newSignalResults()
					before := systemOneFailoverUnknownCounts(t)
					outcome := "ok"
					if test.exhausted {
						outcome = "unavailable"
					}
					attempts := metrics.SystemOneSignalFailoverAttempts.WithLabelValues("cpu-backup", stage, "backup", outcome)
					attemptsBefore := testutil.ToFloat64(attempts)
					classifier.askSystemOneRules(ctx, results, &sync.Mutex{}, rules, systemOneReading{request: "Read a document", answer: "A document"})

					wantErrors := map[string]string{}
					wantDeployments := map[string]string{}
					wantUnknown := map[systemOneUnknownLabels]float64{}
					if test.reason != "" {
						wantErrors["systemone:incomplete"] = systemOneSignalErrorPrefix + test.reason
						wantUnknown[systemOneUnknownLabels{deployment: "cpu-backup", reason: test.reason}] = 1
					} else {
						wantDeployments["systemone:incomplete"] = "cpu-backup"
					}
					if test.exhausted {
						wantErrors["systemone:answered"] = systemOneSignalErrorPrefix + test.reason
						wantUnknown = map[systemOneUnknownLabels]float64{{deployment: "primary", reason: test.reason}: 2}
					} else {
						wantDeployments["systemone:answered"] = "cpu-backup"
					}
					require.Equal(t, wantErrors, results.SignalErrors)
					if !test.exhausted {
						calls := native.Decisions()
						require.Len(t, calls, 1, "partial answers must not trigger another attempt")
						require.Len(t, calls[0].Questions, 2, "one batch must contain the usable and incomplete answers")
					}
					require.True(t, maps.Equal(wantDeployments, results.SignalDeployments), "answering deployments = %v, want %v", results.SignalDeployments, wantDeployments)
					require.Equal(t, 1.0, testutil.ToFloat64(attempts)-attemptsBefore, "attempt outcome is independent of per-rule unknowns")
					assertSystemOneFailoverUnknownDelta(t, before, wantUnknown)
				})
			}
		})
	}
}

type systemOneUnknownLabels struct {
	deployment, reason string
}

func systemOneFailoverUnknownCounts(t *testing.T) map[systemOneUnknownLabels]float64 {
	t.Helper()
	families, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	counts := make(map[systemOneUnknownLabels]float64)
	for _, family := range families {
		if family.GetName() != "vsr_model_runtime_unknown_answers_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			var labels systemOneUnknownLabels
			for _, label := range metric.GetLabel() {
				switch label.GetName() {
				case "deployment":
					labels.deployment = label.GetValue()
				case "reason":
					labels.reason = label.GetValue()
				}
			}
			counts[labels] = metric.GetCounter().GetValue()
		}
	}
	return counts
}

func assertSystemOneFailoverUnknownDelta(t *testing.T, before, want map[systemOneUnknownLabels]float64) {
	t.Helper()
	delta := systemOneFailoverUnknownCounts(t)
	for labels, count := range delta {
		delta[labels] = count - before[labels]
		if delta[labels] == 0 {
			delete(delta, labels)
		}
	}
	require.True(t, maps.Equal(want, delta), "unknown counter deltas = %v, want %v", delta, want)
}
