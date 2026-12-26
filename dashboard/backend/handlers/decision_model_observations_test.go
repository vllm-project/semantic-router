package handlers

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

const syntheticDecisionMetrics = `# HELP vsr_model_runtime_requests_total Calls to model runtime deployments by outcome.
# TYPE vsr_model_runtime_requests_total counter
vsr_model_runtime_requests_total{deployment="remote-decider",outcome="ok"} 18
vsr_model_runtime_requests_total{deployment="remote-decider",outcome="timeout"} 2
vsr_model_runtime_request_duration_seconds_bucket{deployment="remote-decider",surface="decisions",le="0.1"} 0
vsr_model_runtime_request_duration_seconds_bucket{deployment="remote-decider",surface="decisions",le="0.2"} 4
vsr_model_runtime_request_duration_seconds_bucket{deployment="remote-decider",surface="decisions",le="0.5"} 16
vsr_model_runtime_request_duration_seconds_bucket{deployment="remote-decider",surface="decisions",le="1"} 18
vsr_model_runtime_request_duration_seconds_bucket{deployment="remote-decider",surface="decisions",le="+Inf"} 20
vsr_model_runtime_request_duration_seconds_count{deployment="remote-decider",surface="decisions"} 20
`

// syntheticReplayRouter serves two pages of replay records: two requests that
// asked the decision model, one of which timed out on a question, and one
// that did not ask it.
func syntheticReplayRouter(t *testing.T, pages *atomic.Int32) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != routerReplayListPath || r.URL.Query().Get("since") == "" {
			t.Errorf("replay request %s", r.URL.String())
		}
		pages.Add(1)
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Query().Get("offset") == "0" {
			_, _ = w.Write([]byte(`{"has_more":true,"data":[
				{"timestamp":"2026-11-30T10:00:00Z","signals":{"user_feedback":["satisfied"],"turn_relation":["continue"]},
				 "cost_accounting":{"router_calls":[{"model":"synthetic-decider","kind":"systemone","calls":1},{"model":"embedder","kind":"embeddings","calls":3}]}},
				{"timestamp":"2026-11-30T09:00:00Z","signals":{"turn_relation":["new_task"]},
				 "signal_errors":{"user_feedback:wrong_answer":"systemone_timeout","keyword:urgent":"keyword_failed"},
				 "cost_accounting":{"router_calls":[{"model":"synthetic-decider","kind":"systemone","unpriced_calls":1}]}}]}`))
			return
		}
		_, _ = w.Write([]byte(`{"has_more":false,"data":[{"timestamp":"2026-11-30T08:00:00Z","signals":{}}]}`))
	}))
	t.Cleanup(server.Close)
	return server
}

// Monitoring without Prometheus reads the decision calls from the Router's
// recent replay records, and their latency from the Router's metrics.
func TestDecisionObservationsComeFromReplayAndRouterMetrics(t *testing.T) {
	var pages atomic.Int32
	router := syntheticReplayRouter(t, &pages)
	metrics := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(syntheticDecisionMetrics))
	}))
	t.Cleanup(metrics.Close)

	handler := DecisionModelObservationsHandler(router.URL, metrics.URL)
	response := httptest.NewRecorder()
	handler(response, httptest.NewRequest(http.MethodGet, "/api/decision-model/observations", nil))
	var observed decisionObservations
	if err := json.Unmarshal(response.Body.Bytes(), &observed); err != nil || response.Code != http.StatusOK {
		t.Fatalf("observations %d: %s", response.Code, response.Body.String())
	}
	if observed.Records != 3 || observed.Requests != 2 || observed.Failed != 1 || observed.TimedOut != 1 || observed.ReplayUnavailable != "" {
		t.Errorf("counts %+v", observed)
	}
	if observed.Since == nil || observed.Until == nil || !observed.Since.Equal(time.Date(2026, 11, 30, 8, 0, 0, 0, time.UTC)) {
		t.Errorf("window %v..%v", observed.Since, observed.Until)
	}
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{Model: "synthetic-decider", Calls: 2, Requests: 2, Failed: 1, TimedOut: 1}) {
		t.Errorf("models %+v", observed.Models)
	}
	if len(observed.Questions) != 1 || observed.Questions[0].Question != "user_feedback:wrong_answer" || observed.Questions[0].Timeouts != 1 || observed.Questions[0].Reasons["timeout"] != 1 {
		t.Errorf("questions %+v", observed.Questions)
	}
	answers := map[string]int{}
	for _, answer := range observed.Answers {
		answers[answer.Question+"="+answer.Answer] = answer.Count
	}
	if fmt.Sprint(answers) != "map[turn_relation=continue:1 turn_relation=new_task:1 user_feedback=satisfied:1]" {
		t.Errorf("answers %v", answers)
	}
	if len(observed.Latency) != 1 || observed.LatencyUnavailable != "" {
		t.Fatalf("latency %+v (%s)", observed.Latency, observed.LatencyUnavailable)
	}
	latency := observed.Latency[0]
	if latency.Deployment != "remote-decider" || latency.Calls != 20 || latency.Timeouts != 2 || latency.Failures != 2 {
		t.Errorf("latency counts %+v", latency)
	}
	// The median, rank 10 of 20, lies halfway through (0.2 s, 0.5 s], which
	// holds ranks 5-16; the 95th percentile, rank 19, falls in (1 s, +Inf),
	// shown as 1 s.
	if latency.P50MS == nil || math.Abs(*latency.P50MS-350) > 0.01 || latency.P95MS == nil || *latency.P95MS != 1000 {
		t.Errorf("latency quantiles p50=%v p95=%v", optionalMS(latency.P50MS), optionalMS(latency.P95MS))
	}

	read := pages.Load()
	handler(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/api/decision-model/observations", nil))
	if pages.Load() != read {
		t.Error("a second read within the minute read the replay again")
	}
}

// Without the Router's metrics, the observations say why latency is missing.
func TestDecisionObservationsSayWhyLatencyIsMissing(t *testing.T) {
	var pages atomic.Int32
	router := syntheticReplayRouter(t, &pages)
	unreachable := closedHTTPAddress(t) + "/metrics"
	response := httptest.NewRecorder()
	DecisionModelObservationsHandler(router.URL, unreachable)(response, httptest.NewRequest(http.MethodGet, "/api/decision-model/observations", nil))
	var observed decisionObservations
	if err := json.Unmarshal(response.Body.Bytes(), &observed); err != nil {
		t.Fatal(err)
	}
	if len(observed.Latency) != 0 || !strings.Contains(observed.LatencyUnavailable, "does not answer at "+unreachable) || observed.Requests != 2 {
		t.Errorf("observations %+v", observed)
	}
}

func optionalMS(value *float64) any {
	if value == nil {
		return nil
	}
	return *value
}

// A failure counts against the deployments its request asked, not against a
// deployment another request asked.
func TestDecisionFailuresCountPerDeployment(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{"timestamp":"2026-11-30T10:00:00Z","cost_accounting":{"router_calls":[{"model":"decider-a","kind":"systemone","calls":1}]}},
		{"timestamp":"2026-11-30T10:01:00Z","signal_errors":{"user_feedback:x":"systemone_timeout"},
		 "cost_accounting":{"router_calls":[{"model":"decider-b","kind":"systemone","calls":1}]}}]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	byModel := map[string]decisionModelCalls{}
	for _, entry := range observed.Models {
		byModel[entry.Model] = entry
	}
	if a := byModel["decider-a"]; a.Requests != 1 || a.Failed != 0 || a.TimedOut != 0 {
		t.Errorf("decider-a %+v", a)
	}
	if b := byModel["decider-b"]; b.Requests != 1 || b.Failed != 1 || b.TimedOut != 1 {
		t.Errorf("decider-b %+v", b)
	}
}

// Real Router Replay records store signal errors and deployments under
// route_diagnostics, report bundled runtime calls as kind decision_model,
// and record learned answers across complexity, domain, and decision rules.
func TestDecisionObservationsReadRouteDiagnosticsAndLearnedSignals(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{"timestamp":"2026-11-30T10:00:00Z",
		 "signals":{"complexity":["difficulty:hard"],"domain":["sciences"],"decision":["task_type:structured_output"]},
		 "cost_accounting":{"router_calls":[{"model":"vela3-1-pico-380m","kind":"decision_model","calls":1}]}},
		{"timestamp":"2026-11-30T10:01:00Z",
		 "route_diagnostics":{
			"signal_errors":{"complexity:difficulty":"systemone_timeout","systemone:task_type":"systemone_unavailable"},
			"signal_error_deployments":{"complexity:difficulty":"vela3-1-pico-380m","systemone:task_type":"vela3-1-pico-380m"}
		 }}]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Records != 2 || observed.Requests != 2 || observed.Failed != 1 || observed.TimedOut != 1 {
		t.Fatalf("counts %+v", observed)
	}
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{
		Model: "vela3-1-pico-380m", Calls: 2, Requests: 2, Failed: 1, TimedOut: 1,
	}) {
		t.Fatalf("models %+v", observed.Models)
	}
	if len(observed.Questions) != 2 {
		t.Fatalf("questions %+v", observed.Questions)
	}
	answers := map[string]int{}
	for _, answer := range observed.Answers {
		answers[answer.Question+"="+answer.Answer] = answer.Count
	}
	if fmt.Sprint(answers) != "map[complexity=difficulty:hard:1 domain=sciences:1 task_type=structured_output:1]" {
		t.Fatalf("answers %v", answers)
	}
}

// When one deployment answers and another times out on the same request,
// SignalErrorDeployments is always counted alongside cost_accounting and only
// the timed-out deployment gets the failure/timeout attribution.
func TestMixedAnsweredAndTimedOutDeploymentsInSingleRecord(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{"timestamp":"2026-11-30T10:02:00Z",
		 "signals":{"domain":["sciences"]},
		 "cost_accounting":{"router_calls":[{"model":"decider-ok","kind":"decision_model","calls":1}]},
		 "route_diagnostics":{
			"signal_deployments":{"domain:sciences":"decider-ok"},
			"signal_errors":{"systemone:tone":"systemone_timeout"},
			"signal_error_deployments":{"systemone:tone":"decider-slow"}
		 }}]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Records != 1 || observed.Requests != 1 || observed.Failed != 1 || observed.TimedOut != 1 {
		t.Fatalf("counts %+v", observed)
	}
	byModel := map[string]decisionModelCalls{}
	for _, entry := range observed.Models {
		byModel[entry.Model] = entry
	}
	if okModel := byModel["decider-ok"]; okModel != (decisionModelCalls{
		Model: "decider-ok", Calls: 1, Requests: 1, Failed: 0, TimedOut: 0,
	}) {
		t.Fatalf("decider-ok %+v", okModel)
	}
	if slowModel := byModel["decider-slow"]; slowModel != (decisionModelCalls{
		Model: "decider-slow", Calls: 1, Requests: 1, Failed: 1, TimedOut: 1,
	}) {
		t.Fatalf("decider-slow %+v", slowModel)
	}
}

// A remote System One deployment that returns an HTTP error or an invalid
// answer records both a RouterCalls entry (with the served model) and
// SignalErrorDeployments (with the deployment alias). Correlating deployment
// and served model avoids double-counting the single physical call.
func TestFailedRemoteSystemOneCallCorrelatesDeploymentAndServedModel(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{"timestamp":"2026-11-30T10:03:00Z",
		 "cost_accounting":{"router_calls":[{"deployment":"remote-decider","model":"synthetic-decider","kind":"systemone","calls":1,"unpriced_calls":1}]},
		 "route_diagnostics":{
			"signal_errors":{"systemone:tone":"systemone_unavailable"},
			"signal_error_deployments":{"systemone:tone":"remote-decider"}
		 }},
		{"timestamp":"2026-11-30T10:04:00Z",
		 "cost_accounting":{"router_calls":[{"model":"synthetic-decider","kind":"systemone","calls":1,"unpriced_calls":1}]},
		 "route_diagnostics":{
			"signal_errors":{"systemone:tone":"systemone_invalid_answer"},
			"signal_error_deployments":{"systemone:tone":"remote-decider"}
		 }},
		{"timestamp":"2026-11-30T10:05:00Z",
		 "cost_accounting":{"router_calls":[{"model":"synthetic-decider","kind":"systemone","calls":2,"unpriced_calls":1}]}}]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCallsWithModels(records, map[string]string{"remote-decider": "synthetic-decider"})
	if observed.Records != 3 || observed.Requests != 3 || observed.Failed != 2 || observed.TimedOut != 0 {
		t.Fatalf("counts %+v", observed)
	}
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{
		Model: "synthetic-decider", Calls: 4, Requests: 3, Failed: 2, TimedOut: 0,
	}) {
		t.Fatalf("models %+v", observed.Models)
	}
}

// DecisionModelObservationsHandlerWithConfig resolves configured System One
// deployment aliases to their served models so timeouts and HTTP failures share
// one row with answered calls.
func TestDecisionObservationsHandlerResolvesConfiguredSystemOneModel(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	configPath := writeCatalogDecisionConfig(t, "https://decisions.example.test/v1/systemone", "")
	router := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"has_more":false,"data":[
			{"timestamp":"2026-11-30T10:05:00Z",
			 "cost_accounting":{"router_calls":[{"model":"synthetic-decider","kind":"systemone","calls":1,"unpriced_calls":1}]},
			 "route_diagnostics":{
				"signal_errors":{"systemone:tone":"systemone_unavailable"},
				"signal_error_deployments":{"systemone:tone":"remote-decider"}
			 }},
			{"timestamp":"2026-11-30T10:06:00Z",
			 "route_diagnostics":{
				"signal_errors":{"systemone:tone":"systemone_timeout"},
				"signal_error_deployments":{"systemone:tone":"remote-decider"}
			 }}]}`))
	}))
	t.Cleanup(router.Close)

	response := httptest.NewRecorder()
	DecisionModelObservationsHandlerWithConfig(router.URL, "", configPath)(response, httptest.NewRequest(http.MethodGet, "/api/decision-model/observations", nil))
	var observed decisionObservations
	if err := json.Unmarshal(response.Body.Bytes(), &observed); err != nil || response.Code != http.StatusOK {
		t.Fatalf("observations %d: %s", response.Code, response.Body.String())
	}
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{
		Model: "synthetic-decider", Calls: 2, Requests: 2, Failed: 2, TimedOut: 1,
	}) {
		t.Fatalf("models %+v", observed.Models)
	}
}
