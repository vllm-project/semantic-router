package classification

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

type breakerTestEndpoint struct {
	status atomic.Int32
	posts  atomic.Int32
	states atomic.Int64
	hung   chan struct{}
	noul   float64
}

func (e *breakerTestEndpoint) serve(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.NotFound(w, r)
		return
	}
	e.posts.Add(1)
	var req struct {
		api.DecisionRequest
		Requests map[string]api.DecisionState `json:"requests"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "invalid test request", http.StatusBadRequest)
		return
	}
	states := req.Requests
	e.states.Store(int64(len(states)))
	code := int(e.status.Load())
	if code == 0 {
		if e.hung != nil {
			select {
			case e.hung <- struct{}{}:
			default:
			}
		}
		<-r.Context().Done()
		return
	}
	if code < 0 {
		_, _ = w.Write([]byte("not a System One response"))
		return
	}
	if code != http.StatusOK {
		http.Error(w, "test response", code)
		return
	}
	answer := func(questions map[string]api.Question) map[string]api.Answer {
		answers := make(map[string]api.Answer, len(questions))
		kind := "noul"
		for id := range questions {
			answers[id] = api.Answer{Type: &kind, Noul: &e.noul}
		}
		return answers
	}
	response := struct {
		api.DecisionResponse
		Responses map[string]api.DecisionStateResponse `json:"responses,omitempty"`
	}{}
	if req.Model != nil {
		response.Model = *req.Model
	}
	if len(states) == 0 {
		response.Answers = answer(req.Questions)
	} else {
		batch := make(map[string]api.DecisionStateResponse, len(states))
		for id, state := range states {
			batch[id] = api.DecisionStateResponse{Model: response.Model, Answers: answer(state.Questions)}
		}
		response.Responses = batch
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(response)
}

func breakerClassifier(t *testing.T, primary, backup *breakerTestEndpoint, rulesTimeout int, multi bool, opts ...modelservice.RemoteSystemOneOption) *Classifier {
	t.Helper()
	t.Setenv("TEST_FAILOVER_PRIMARY_KEY", "primary-test-key")
	t.Setenv("TEST_FAILOVER_SPARE_KEY", "spare-test-key")
	primaryServer := newFailoverTestServer(t, "primary-test-key", primary.serve)
	spareServer := newFailoverTestServer(t, "spare-test-key", backup.serve)
	doc, _, _ := strings.Cut(decisionFailoverRouteConfig, "\n      cpu-backup:")
	doc = strings.Replace(doc, "[spare, cpu-backup]", "[spare]", 1)
	doc = strings.Replace(doc, "timeout_ms: 2000", fmt.Sprintf("timeout_ms: %d", rulesTimeout), 1)
	if multi {
		doc = strings.Replace(doc, "    decisions:", `        - name: reads_history
          input: {previous_turns: 1}
          question: {type: noul, instructions: "Does the prior turn need tools?"}
        - name: reads_tool_results
          input: {tool_results: true}
          question: {type: noul, instructions: "Do the results need more tools?"}
    decisions:`, 1)
	}
	return newFailoverClassifierFromConfig(t, fmt.Sprintf(doc, primaryServer.URL, spareServer.URL), opts...)
}

func breakerRoute(t *testing.T, c *Classifier, sequence int) (*SignalResults, string, error) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	signals, err := c.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
		Text: fmt.Sprintf("Read document %d", sequence), ForceEvaluateAll: true,
		ToolResultTexts: []string{"tool result"},
		RequestFacts:    RequestFacts{Context: ctx, Turns: []ConversationTurn{{Role: "user", Text: "prior turn"}}},
	})
	if err != nil {
		return nil, "", err
	}
	decision, err := c.EvaluateDecisionWithEngine(signals)
	if err == nil && decision == nil {
		err = fmt.Errorf("no routing decision")
	}
	if err != nil {
		return signals, "", err
	}
	return signals, decision.Decision.Name, nil
}

func TestSystemOneSignalFailoverBreakerRoutesFusedProbes(t *testing.T) {
	primary := &breakerTestEndpoint{hung: make(chan struct{}, 1), noul: 0.1}
	backup := &breakerTestEndpoint{noul: 0.9}
	primary.status.Store(http.StatusServiceUnavailable)
	backup.status.Store(http.StatusOK)
	now := time.Now()
	var elapsed atomic.Int64
	c := breakerClassifier(t, primary, backup, 2000, true, modelservice.WithDecisionBreakerClock(func() time.Time {
		return now.Add(time.Duration(elapsed.Load()))
	}))
	remote, ok := c.systemOne().(*modelservice.RemoteSystemOne)
	require.True(t, ok)
	scrape := metrics.NewServeMux(metrics.NewSystemOneBreakerCollector(remote.DecisionBreakerStates))
	readMetrics := func() string {
		recorder := httptest.NewRecorder()
		scrape.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		require.Equal(t, http.StatusOK, recorder.Code)
		return recorder.Body.String()
	}
	requireState := func(state string) {
		t.Helper()
		require.Contains(t, readMetrics(), fmt.Sprintf(`sr_systemone_signal_breaker_state{deployment="primary",state=%q} 1`, state))
	}
	skips := func() float64 {
		t.Helper()
		for line := range strings.SplitSeq(readMetrics(), "\n") {
			if value, found := strings.CutPrefix(line, `sr_systemone_signal_breaker_skips_total{deployment="primary"} `); found {
				count, err := strconv.ParseFloat(value, 64)
				require.NoError(t, err)
				return count
			}
		}
		return 0
	}
	require.NotContains(t, readMetrics(), `sr_systemone_signal_breaker_state{deployment="primary"`, "a deployment has no state before admission")
	var sequence atomic.Int32
	type outcome struct {
		signals *SignalResults
		route   string
		err     error
	}
	read := func() outcome {
		signals, route, err := breakerRoute(t, c, int(sequence.Add(1)))
		return outcome{signals, route, err}
	}
	fields := []string{"systemone:needs_tools", "systemone:reads_history", "systemone:reads_tool_results"}
	check := func(got outcome, route, deployment string) {
		t.Helper()
		require.NoError(t, got.err)
		require.Equal(t, route, got.route)
		for _, signal := range fields {
			require.Equal(t, deployment, got.signals.SignalDeployments[signal], signal)
		}
	}
	for i := int32(1); i <= 3; i++ {
		check(read(), "tools", "spare")
		require.Equal(t, i, primary.posts.Load(), "one upstream exchange per stage")
		require.EqualValues(t, 3, primary.states.Load(), "three states in the same exchange")
		if i < 3 {
			requireState("closed")
		}
	}
	requireState("open")
	attempts := metrics.SystemOneSignalFailoverAttempts.WithLabelValues("primary", "request", "primary", "unavailable")
	before := testutil.ToFloat64(attempts)
	beforeSkips := skips()
	check(read(), "tools", "spare")
	require.Equal(t, before, testutil.ToFloat64(attempts), "a skipped primary is not an attempt")
	require.Equal(t, beforeSkips+1, skips(), "a denied three-state exchange counts as one skip")
	require.EqualValues(t, 3, primary.posts.Load())

	elapsed.Add(int64(31 * time.Second))
	requireState("open") // An elapsed cooldown does not reserve the probe slot.
	primary.status.Store(0)
	probe := make(chan outcome, 1)
	go func() { probe <- read() }()
	select {
	case <-primary.hung:
	case <-time.After(3 * time.Second):
		t.Fatal("the half-open probe never reached primary")
	}
	requireState("half_open")
	beforeSkips = skips()
	check(read(), "tools", "spare")
	require.Equal(t, beforeSkips+1, skips(), "a request during the probe is one more skip")
	select {
	case got := <-probe:
		check(got, "tools", "spare")
	case <-time.After(3 * time.Second):
		t.Fatal("the timed-out probe did not fall back")
	}
	check(read(), "tools", "spare")
	require.EqualValues(t, 4, primary.posts.Load(), "one probe followed by a fresh cooldown")

	elapsed.Add(int64(31 * time.Second))
	primary.status.Store(http.StatusUnauthorized)
	// The route caller can return at its deadline before the HTTP transport
	// has unwound. Wait for the rejected probe, not for a fixed wall delay.
	var rejected outcome
	require.Eventually(t, func() bool {
		rejected = read()
		return rejected.err == nil && rejected.signals.SignalErrors[fields[0]] == "systemone_rejected"
	}, time.Second, 10*time.Millisecond)
	require.Equal(t, "ordinary", rejected.route)
	for _, signal := range fields {
		require.Equal(t, "systemone_rejected", rejected.signals.SignalErrors[signal])
	}
	for _, test := range []struct {
		status int32
		reason string
	}{
		{http.StatusBadRequest, "systemone_rejected"},
		{-1, "systemone_failed"},
	} {
		primary.status.Store(test.status)
		failed := read()
		require.NoError(t, failed.err)
		for _, signal := range fields {
			require.Equal(t, test.reason, failed.signals.SignalErrors[signal])
		}
	}
	primary.status.Store(http.StatusOK)
	check(read(), "ordinary", "primary")
	check(read(), "ordinary", "primary")
	requireState("closed")
	require.EqualValues(t, 9, primary.posts.Load(), "rejection does not postpone recovery")
	require.EqualValues(t, 3, primary.states.Load(), "the primary recovered the whole stage")

	primary.status.Store(http.StatusServiceUnavailable)
	backup.status.Store(http.StatusServiceUnavailable)
	for range 3 {
		require.NoError(t, read().err)
	}
	primaryPosts, backupPosts := primary.posts.Load(), backup.posts.Load()
	beforeUnknown := systemOneFailoverUnknownCounts(t)
	exhausted := read()
	require.NoError(t, exhausted.err)
	require.Equal(t, "ordinary", exhausted.route)
	for _, signal := range fields {
		require.Equal(t, "systemone_unavailable", exhausted.signals.SignalErrors[signal])
	}
	require.Equal(t, primaryPosts, primary.posts.Load())
	require.Equal(t, backupPosts, backup.posts.Load())
	assertSystemOneFailoverUnknownDelta(t, beforeUnknown, map[systemOneUnknownLabels]float64{
		{deployment: "primary", reason: "unavailable"}: 3,
	})
}

func TestSystemOneSignalFailoverBreakerDeadlineOwnership(t *testing.T) {
	for _, test := range []struct {
		name                  string
		ruleTimeout, wantPOST int
	}{
		{"equal rule and deployment deadlines", 250, 3},
		{"caller cuts the deployment short", 80, 4},
	} {
		t.Run(test.name, func(t *testing.T) {
			primary, backup := &breakerTestEndpoint{}, &breakerTestEndpoint{noul: 0.9}
			backup.status.Store(http.StatusOK)
			c := breakerClassifier(t, primary, backup, test.ruleTimeout, false)
			call := &systemOneCall{
				deployment: "primary", fallbackChain: []string{"primary", "spare"},
				rules: []askedRule{systemOneAsked(c.Config.SystemOneRules[0])},
			}
			// The unbundled path waits for the transport and breaker observation
			// to finish, even if the rule budget has already expired.
			for i := range 4 {
				call.request = modelservice.Request{State: fmt.Sprintf("Request %d", i)}
				_, _, err := c.sendCall(t.Context(), call)
				if i < 3 || test.wantPOST == 4 {
					require.ErrorIs(t, err, context.DeadlineExceeded)
				} else {
					require.NoError(t, err)
				}
			}
			require.EqualValues(t, test.wantPOST, primary.posts.Load())
		})
	}
}
