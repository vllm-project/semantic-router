package handlers

import (
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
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

func TestDecisionObservationsReadRouteDiagnosticsDecisionModelAndAllSignals(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-22T10:00:00Z",
			"signals": {
				"domain": ["math"],
				"complexity": ["hard"],
				"safety": ["safe"],
				"decision": ["needs_tools:yes", "fallback_label"]
			},
			"cost_accounting": {
				"router_calls": [
					{"model": "vela3-1-pico-380m", "kind": "decision_model", "calls": 2}
				]
			}
		},
		{
			"timestamp": "2026-12-22T10:01:00Z",
			"signals": {"modality": ["text"]},
			"route_diagnostics": {
				"signal_errors": {"complexity:hard": "systemone_timeout", "keyword:urgent": "keyword_failed"},
				"signal_deployments": {"complexity:hard": "vela-2.0-0.8b"}
			}
		},
		{
			"timestamp": "2026-12-22T10:02:00Z",
			"signals": {"domain": ["unasked"]}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}

	observed := summarizeDecisionCalls(records)
	if observed.Records != 3 || observed.Requests != 2 || observed.Failed != 1 || observed.TimedOut != 1 {
		t.Fatalf("unexpected summary counts: %+v", observed)
	}

	byModel := map[string]decisionModelCalls{}
	for _, entry := range observed.Models {
		byModel[entry.Model] = entry
	}
	if got := byModel["vela3-1-pico-380m"]; got != (decisionModelCalls{Model: "vela3-1-pico-380m", Calls: 2, Requests: 1, Failed: 0, TimedOut: 0}) {
		t.Errorf("decision_model call mismatch: %+v", got)
	}
	if got := byModel["vela-2.0-0.8b"]; got != (decisionModelCalls{Model: "vela-2.0-0.8b", Calls: 0, Requests: 1, Failed: 1, TimedOut: 1}) {
		t.Errorf("signal_deployments fallback mismatch: %+v", got)
	}

	if len(observed.Questions) != 1 || observed.Questions[0].Question != "complexity:hard" || observed.Questions[0].Timeouts != 1 || observed.Questions[0].Reasons["timeout"] != 1 {
		t.Errorf("unexpected questions: %+v", observed.Questions)
	}

	answers := map[string]int{}
	for _, a := range observed.Answers {
		answers[a.Question+"="+a.Answer] = a.Count
	}
	for _, want := range []string{"domain=math", "complexity=hard", "safety=safe", "needs_tools=yes", "decision=fallback_label", "modality=text"} {
		if answers[want] != 1 {
			t.Errorf("missing expected answer %q in %v", want, answers)
		}
	}
	if _, exists := answers["domain=unasked"]; exists {
		t.Errorf("unasked record should not contribute answers: %v", answers)
	}
}

func TestDecisionObservationsUnpricedCallsNotDoubleCounted(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-23T10:00:00Z",
			"cost_accounting": {
				"router_calls": [
					{"model": "vela3-1-pico-380m", "kind": "decision_model", "calls": 1, "unpriced_calls": 1}
				]
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{Model: "vela3-1-pico-380m", Calls: 1, Requests: 1}) {
		t.Fatalf("expected unpriced measured call to be counted once, got %+v", observed.Models)
	}
}

func TestDecisionObservationsSignalDeploymentsKeepAttributionWithoutFabricatingCallCount(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-23T10:00:00Z",
			"route_diagnostics": {
				"signal_deployments": {
					"domain:math": "cpu-backup",
					"complexity:hard": "cpu-backup"
				}
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Requests != 1 {
		t.Fatalf("expected 1 request, got %d", observed.Requests)
	}
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{Model: "cpu-backup", Calls: 0, Requests: 1}) {
		t.Fatalf("expected attribution with unknown call count (Calls: 0, Requests: 1), got %+v", observed.Models)
	}
}

func TestDecisionObservationsIgnorePreInvocationSignalDiagnostics(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-23T10:00:00Z",
			"signals": {"pii": ["unknown"]},
			"route_diagnostics": {
				"signal_errors": {"pii:unknown": "systemone_unreadable_tool_result"}
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Requests != 0 || observed.Failed != 0 || len(observed.Questions) != 0 || len(observed.Answers) != 0 {
		t.Fatalf("pre-invocation diagnostic should not count as model invocation: %+v", observed)
	}
}

func TestDecisionObservationsExcludeFailClosedPolicyMatchesFromModelAnswers(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-23T10:00:00Z",
			"signals": {
				"jailbreak": ["attack"],
				"domain": ["math"]
			},
			"signal_error_matches": {"jailbreak:attack": true},
			"route_diagnostics": {
				"signal_errors": {"jailbreak:attack": "systemone_unavailable"},
				"signal_deployments": {"domain:math": "vela3-1-pico-380m"}
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Requests != 1 || observed.Failed != 1 {
		t.Fatalf("expected 1 failed request, got %+v", observed)
	}
	answers := map[string]int{}
	for _, a := range observed.Answers {
		answers[a.Question+"="+a.Answer] = a.Count
	}
	if _, exists := answers["jailbreak=attack"]; exists {
		t.Errorf("fail-closed policy match should not be counted as a model answer: %v", answers)
	}
	if answers["domain=math"] != 1 {
		t.Errorf("genuine model answer should still be counted: %v", answers)
	}
}

func TestDecisionObservationsCountPostCallInputCoverageUnknownAsFailure(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-24T09:00:00Z",
			"cost_accounting": {
				"router_calls": [
					{"model": "cpu-backup", "kind": "systemone", "calls": 1}
				]
			},
			"route_diagnostics": {
				"signal_errors": {"jailbreak:guard": "systemone_input_coverage_unknown"},
				"signal_deployments": {"jailbreak:guard": "cpu-backup"}
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Requests != 1 || observed.Failed != 1 {
		t.Fatalf("post-call input_coverage_unknown with call evidence should count as failure: %+v", observed)
	}
	if len(observed.Questions) != 1 || observed.Questions[0].Question != "jailbreak:guard" || observed.Questions[0].Reasons["input_coverage_unknown"] != 1 {
		t.Fatalf("expected jailbreak:guard input_coverage_unknown error, got %+v", observed.Questions)
	}
}

func TestDecisionObservationsExcludeUnscannedPolicyMatchesFromModelAnswers(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-24T09:00:00Z",
			"signals": {
				"jailbreak": ["prompt_attack", "prompt_attack:jailbreak", "confirmed_attack"],
				"domain": ["math"]
			},
			"scan_coverage": {
				"jailbreak:prompt_attack": "partial 1/2",
				"jailbreak:confirmed_attack": "partial 1/2"
			},
			"signal_confidences": {
				"jailbreak:confirmed_attack": 0.98
			},
			"cost_accounting": {
				"router_calls": [
					{"model": "primary", "kind": "systemone", "calls": 2}
				]
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	answers := map[string]int{}
	for _, a := range observed.Answers {
		answers[a.Question+"="+a.Answer] = a.Count
	}
	if _, exists := answers["jailbreak=prompt_attack"]; exists {
		t.Errorf("unscanned policy match should not be counted as a model answer: %v", answers)
	}
	if _, exists := answers["jailbreak=prompt_attack:jailbreak"]; exists {
		t.Errorf("unscanned policy counted label should not be counted as a model answer: %v", answers)
	}
	if answers["jailbreak=confirmed_attack"] != 1 {
		t.Errorf("genuine model match on partial scan with confidence should still be counted: %v", answers)
	}
	if answers["domain=math"] != 1 {
		t.Errorf("genuine model answer should still be counted: %v", answers)
	}
}

func TestDecisionObservationsExcludeSingleWindowUnscannedPolicyMatchButKeepGenuineMatch(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-25T07:00:00Z",
			"signals": {"jailbreak": ["guard"]},
			"jailbreak_type": "unscanned",
			"cost_accounting": {
				"router_calls": [
					{"model": "kai", "kind": "systemone", "calls": 1}
				]
			}
		},
		{
			"timestamp": "2026-12-25T07:01:00Z",
			"signals": {"jailbreak": ["guard"]},
			"jailbreak_type": "jailbreak",
			"signal_confidences": {"jailbreak:guard": 0.96},
			"signal_values": {"jailbreak:guard": 0.96},
			"cost_accounting": {
				"router_calls": [
					{"model": "kai", "kind": "systemone", "calls": 1}
				]
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Requests != 2 || observed.Failed != 0 {
		t.Fatalf("expected 2 requests and 0 failures, got %+v", observed)
	}
	answers := map[string]int{}
	for _, a := range observed.Answers {
		answers[a.Question+"="+a.Answer] = a.Count
	}
	if answers["jailbreak=guard"] != 1 {
		t.Fatalf("expected only the genuine single-window match to be counted (count=1), got %v", answers)
	}
}

func TestDecisionObservationsHonorSkippedNoInputInMixedRuleRequest(t *testing.T) {
	var records []observedReplayRecord
	if err := json.Unmarshal([]byte(`[
		{
			"timestamp": "2026-12-25T07:05:00Z",
			"signals": {"domain": ["math"]},
			"route_diagnostics": {
				"signal_errors": {"systemone:tool_guard": "systemone_unreadable_tool_result"},
				"skipped_questions": {"tool_guard": "no_input"}
			},
			"cost_accounting": {
				"router_calls": [
					{"model": "primary", "kind": "systemone", "calls": 1}
				]
			}
		}
	]`), &records); err != nil {
		t.Fatal(err)
	}
	observed := summarizeDecisionCalls(records)
	if observed.Requests != 1 || observed.Failed != 0 || observed.TimedOut != 0 {
		t.Fatalf("expected successful call preserved with Failed=0, got %+v", observed)
	}
	if len(observed.Questions) != 0 {
		t.Fatalf("skipped no_input rule should not be recorded as a failed question: %+v", observed.Questions)
	}
	if len(observed.Models) != 1 || observed.Models[0] != (decisionModelCalls{Model: "primary", Calls: 1, Requests: 1, Failed: 0, TimedOut: 0}) {
		t.Fatalf("expected primary model call preserved without failure, got %+v", observed.Models)
	}
	answers := map[string]int{}
	for _, a := range observed.Answers {
		answers[a.Question+"="+a.Answer] = a.Count
	}
	if answers["domain=math"] != 1 {
		t.Fatalf("expected domain=math answer preserved, got %v", answers)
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
		Model: "decider-slow", Calls: 0, Requests: 1, Failed: 1, TimedOut: 1,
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
// and attached model_runtime deployment aliases to their served models so
// timeouts and HTTP failures share one row with answered calls.
func TestDecisionObservationsHandlerResolvesConfiguredDeploymentModels(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	config := "version: v0.5\nglobal:\n  model_catalog:\n    deployments:\n" +
		"      remote-decider:\n        provider: systemone\n        endpoint: https://decisions.example.test/v1/systemone\n        model: synthetic-decider\n" +
		"      attached-runtime:\n        provider: model_runtime\n        endpoint: http://127.0.0.1:8085\n        model: vela3-1-pico-380m\n"
	configPath := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(configPath, []byte(config), 0o600); err != nil {
		t.Fatal(err)
	}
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
			 }},
			{"timestamp":"2026-11-30T10:07:00Z",
			 "cost_accounting":{"router_calls":[{"model":"vela3-1-pico-380m","kind":"decision_model","calls":1,"unpriced_calls":1}]},
			 "route_diagnostics":{
				"signal_deployments":{"domain:math":"attached-runtime"}
			 }},
			{"timestamp":"2026-11-30T10:08:00Z",
			 "route_diagnostics":{
				"signal_errors":{"domain:math":"systemone_timeout"},
				"signal_error_deployments":{"domain:math":"attached-runtime"}
			 }}]}`))
	}))
	t.Cleanup(router.Close)

	response := httptest.NewRecorder()
	DecisionModelObservationsHandlerWithConfig(router.URL, "", configPath)(response, httptest.NewRequest(http.MethodGet, "/api/decision-model/observations", nil))
	var observed decisionObservations
	if err := json.Unmarshal(response.Body.Bytes(), &observed); err != nil || response.Code != http.StatusOK {
		t.Fatalf("observations %d: %s", response.Code, response.Body.String())
	}
	if len(observed.Models) != 2 {
		t.Fatalf("models %+v", observed.Models)
	}
	byModel := map[string]decisionModelCalls{}
	for _, entry := range observed.Models {
		byModel[entry.Model] = entry
	}
	if got := byModel["synthetic-decider"]; got != (decisionModelCalls{
		Model: "synthetic-decider", Calls: 1, Requests: 2, Failed: 2, TimedOut: 1,
	}) {
		t.Fatalf("synthetic-decider %+v", got)
	}
	if got := byModel["vela3-1-pico-380m"]; got != (decisionModelCalls{
		Model: "vela3-1-pico-380m", Calls: 1, Requests: 2, Failed: 1, TimedOut: 1,
	}) {
		t.Fatalf("vela3-1-pico-380m %+v", got)
	}
}
