package modelservice

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
)

// TestSystemOneDecisionBreakerReportsState drives the deployment circuit
// through closed, open, half-open and recovered and checks the snapshot the
// metrics collector samples. A deployment has no state until its first
// admission, so an unused deployment never appears as a guessed "closed".
func TestSystemOneDecisionBreakerReportsState(t *testing.T) {
	var status atomic.Int32
	status.Store(http.StatusOK)
	probeStarted := make(chan struct{}, 1)
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		if status.Load() == 0 {
			select {
			case probeStarted <- struct{}{}:
			default:
			}
			<-release
		} else if code := int(status.Load()); code != http.StatusOK {
			http.Error(w, "test upstream failure", code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(routeAnswer))
	}))
	defer server.Close()

	now := time.Now()
	var elapsed atomic.Int64
	remote := newBreakerMetricsSystemOne(t, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n", func() time.Time {
		return now.Add(time.Duration(elapsed.Load()))
	})

	if states := remote.DecisionBreakerStates(); len(states) != 0 {
		t.Fatalf("a deployment reported a breaker state before admission: %v", states)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	deadline, _ := ctx.Deadline()
	ask := func(state string) error {
		_, err := remote.Decide(WithDecisionFailover(ctx, deadline), "remote-d3", Request{
			State: state, Questions: []Question{routeQuestion},
		})
		return err
	}

	if err := ask("warm"); err != nil {
		t.Fatal(err)
	}
	if got := remote.DecisionBreakerStates()["remote-d3"]; got != "closed" {
		t.Fatalf("after a success state = %q, want closed", got)
	}

	status.Store(http.StatusServiceUnavailable)
	for i := range systemOneFailureThreshold {
		if err := ask(fmt.Sprintf("failing input %d", i)); err == nil || errors.Is(err, ErrDecisionCircuitOpen) {
			t.Fatalf("failure %d: got %v, want upstream unavailable", i, err)
		}
	}
	if got := remote.DecisionBreakerStates()["remote-d3"]; got != "open" {
		t.Fatalf("after the failure threshold state = %q, want open", got)
	}

	elapsed.Add(int64(systemOneProbeCooldown))
	status.Store(0) // Hold the probe open so the half-open phase is observable.
	probe := make(chan error, 1)
	go func() { probe <- ask("recovery probe") }()
	select {
	case <-probeStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("the half-open probe never reached the server")
	}
	if got := remote.DecisionBreakerStates()["remote-d3"]; got != "half_open" {
		t.Fatalf("while the probe is in flight state = %q, want half_open", got)
	}
	close(release)
	if err := <-probe; err != nil {
		t.Fatalf("recovery probe failed: %v", err)
	}
	if got := remote.DecisionBreakerStates()["remote-d3"]; got != "closed" {
		t.Fatalf("after the recovery probe succeeded state = %q, want closed", got)
	}
}

// TestSystemOneDecisionBreakerSkipsCountOncePerFusedExchange denies a fused
// exchange that carries three states and checks that admission counts one skip
// while the upstream sees no extra attempt.
func TestSystemOneDecisionBreakerSkipsCountOncePerFusedExchange(t *testing.T) {
	var posts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		posts.Add(1)
		http.Error(w, "test upstream failure", http.StatusServiceUnavailable)
	}))
	defer server.Close()

	now := time.Now()
	var elapsed atomic.Int64
	remote := newBreakerMetricsSystemOne(t, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n", func() time.Time {
		return now.Add(time.Duration(elapsed.Load()))
	})
	deployment := remote.deployment("remote-d3")

	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	deadline, _ := ctx.Deadline()
	ask := func(state string) error {
		_, err := remote.Decide(WithDecisionFailover(ctx, deadline), "remote-d3", Request{
			State: state, Questions: []Question{routeQuestion},
		})
		return err
	}
	for i := range systemOneFailureThreshold {
		if err := ask(fmt.Sprintf("failing input %d", i)); err == nil || errors.Is(err, ErrDecisionCircuitOpen) {
			t.Fatalf("failure %d: got %v, want upstream unavailable", i, err)
		}
	}
	if got := deployment.breaker.state(); got != "open" {
		t.Fatalf("breaker state = %q, want open", got)
	}
	if got := posts.Load(); got != int32(systemOneFailureThreshold) {
		t.Fatalf("upstream POSTs = %d, want %d", got, systemOneFailureThreshold)
	}

	calls := make([]*bundleCall, 0, 3)
	for _, state := range []string{"one", "two", "three"} {
		request := Request{State: state, Questions: []Question{routeQuestion}}
		body, err := systemOneBody(ctx, request)
		if err != nil {
			t.Fatal(err)
		}
		calls = append(calls, &bundleCall{
			ctx: ctx, task: api.BundleTask{Decisions: &body}, done: make(chan struct{}),
			decision: &decisionCall{request: request, deployment: "remote-d3", failoverDeadline: deadline},
		})
	}
	tasks := fuseDecisions(3, calls)
	if len(tasks) != 1 || len(tasks[0].calls) != 3 || len(tasks[0].decision.states) != 3 {
		t.Fatalf("expected one three-state fused task, got %d tasks for %d calls", len(tasks), len(calls))
	}

	skip := systemOneSignalBreakerSkipsTotal.WithLabelValues("remote-d3")
	before := testutil.ToFloat64(skip)
	deployment.send(ctx, tasks[0])
	if got := testutil.ToFloat64(skip) - before; got != 1 {
		t.Fatalf("a denied three-state exchange counted %v skips, want 1", got)
	}
	for _, call := range calls {
		if !errors.Is(call.err, ErrDecisionCircuitOpen) {
			t.Fatalf("a denied call got %v, want ErrDecisionCircuitOpen", call.err)
		}
	}
	if got := posts.Load(); got != int32(systemOneFailureThreshold) {
		t.Fatalf("a denied exchange reached the upstream: %d posts, want %d", got, systemOneFailureThreshold)
	}
}

// newBreakerMetricsSystemOne builds a remote whose breaker reads the given clock.
func newBreakerMetricsSystemOne(t *testing.T, deployment string, clock func() time.Time) *RemoteSystemOne {
	t.Helper()
	remote, err := NewRemoteSystemOne(systemOneConfig(t, deployment), WithDecisionBreakerClock(clock))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = remote.Close() })
	return remote
}
