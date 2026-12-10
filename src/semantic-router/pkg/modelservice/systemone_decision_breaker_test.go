package modelservice

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestSystemOneDecisionBreakerIgnoresStaleResults(t *testing.T) {
	var breaker systemOneDecisionBreaker
	now := time.Now()
	stale, admitted := breaker.begin(now)
	if !admitted {
		t.Fatal("closed circuit refused a call")
	}
	for range systemOneFailureThreshold {
		attempt, allowed := breaker.begin(now)
		if !allowed || attempt.probe {
			t.Fatal("closed circuit refused normal traffic")
		}
		breaker.finish(attempt, now, ErrOverloaded, false)
	}
	now = now.Add(systemOneProbeCooldown)
	probe, allowed := breaker.begin(now)
	if !allowed || !probe.probe {
		t.Fatal("expired cooldown did not admit a probe")
	}
	breaker.finish(stale, now, nil, false)
	if _, allowed := breaker.begin(now.Add(2 * systemOneProbeCooldown)); allowed {
		t.Fatal("stale success or a long-running probe allowed a second probe")
	}
	breaker.finish(probe, now, context.Canceled, true)
	if p, allowed := breaker.begin(now); !allowed || !p.probe {
		t.Fatal("abandoned probe did not release its slot")
	}
}

func TestSystemOneDecisionBreakerRemoteProbe(t *testing.T) {
	var calls, status atomic.Int32
	status.Store(http.StatusOK)
	probeStarted := make(chan struct{}, 1)
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		if calls.Add(1) == systemOneFailureThreshold+2 {
			probeStarted <- struct{}{}
			select {
			case <-release:
			case <-r.Context().Done():
				return
			}
		}
		if code := int(status.Load()); code != http.StatusOK {
			http.Error(w, "test upstream failure", code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(routeAnswer))
	}))
	defer server.Close()
	remote := newSystemOne(t, systemOneConfig(t, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n"))
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	deadline, _ := ctx.Deadline()
	ask := func(state string) error {
		_, err := remote.Decide(WithDecisionFailover(ctx, deadline), "remote-d3", Request{
			State: state, Questions: []Question{routeQuestion},
		})
		return err
	}
	if err := ask("cached input"); err != nil {
		t.Fatal(err)
	}
	status.Store(http.StatusServiceUnavailable)
	for i := range systemOneFailureThreshold {
		if err := ask(fmt.Sprintf("failing input %d", i)); !errors.Is(err, ErrUnavailable) || errors.Is(err, ErrDecisionCircuitOpen) {
			t.Fatalf("failure %d: got %v, want upstream unavailable", i, err)
		}
	}
	if err := ask("cached input"); !errors.Is(err, ErrDecisionCircuitOpen) {
		t.Fatalf("open breaker served cached input instead of skipping: %v", err)
	}
	breaker := &remote.deployment("remote-d3").breaker
	expireCooldown := func() {
		breaker.mu.Lock()
		defer breaker.mu.Unlock()
		breaker.retryAfter = time.Now().Add(-time.Second)
	}
	expireCooldown()
	probe := make(chan error, 1)
	go func() { probe <- ask("cached input") }()
	select {
	case <-probeStarted:
	case <-ctx.Done():
		t.Fatal("half-open probe never reached the server")
	}
	if err := ask("concurrent input"); !errors.Is(err, ErrDecisionCircuitOpen) {
		t.Errorf("request bypassed the half-open gate: %v", err)
	}
	close(release)
	if err := <-probe; !errors.Is(err, ErrUnavailable) {
		t.Fatalf("failed probe returned %v", err)
	}
	if err := ask("after failed probe"); !errors.Is(err, ErrDecisionCircuitOpen) {
		t.Fatalf("failed probe did not restart cooldown: %v", err)
	}
	status.Store(http.StatusOK)
	expireCooldown()
	if err := ask("successful probe"); err != nil {
		t.Fatal(err)
	}
	if err := ask("normal traffic"); err != nil {
		t.Fatal(err)
	}
	if got, want := calls.Load(), int32(systemOneFailureThreshold+4); got != want {
		t.Fatalf("upstream POSTs = %d, want %d", got, want)
	}
}

func TestSystemOneDecisionBreakerNonRetryableProbe(t *testing.T) {
	var b systemOneDecisionBreaker
	now := time.Now()
	for range systemOneFailureThreshold {
		attempt, _ := b.begin(now)
		b.finish(attempt, now, ErrOverloaded, false)
	}
	now = now.Add(systemOneProbeCooldown)
	for _, err := range []error{ErrRejected, ErrFailed} {
		probe, allowed := b.begin(now)
		if !allowed || !probe.probe {
			t.Fatal("expected a recovery probe")
		}
		b.finish(probe, now, err, false)
	}
	if probe, allowed := b.begin(now); !allowed || !probe.probe {
		t.Fatal("non-retryable error prolonged the cooldown or restored traffic")
	}
}

func newClockedSystemOne(t *testing.T, schema, deployment string) (*RemoteSystemOne, func(time.Duration), func() time.Time) {
	t.Helper()
	var mu sync.Mutex
	now := time.Now()
	clock := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	advance := func(d time.Duration) {
		mu.Lock()
		now = now.Add(d)
		mu.Unlock()
	}
	remote, err := NewRemoteSystemOne(systemOneConfigSchema(t, schema, deployment), WithDecisionBreakerClock(clock))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = remote.Close() })
	return remote, advance, clock
}

func TestSystemOneDecisionBreakerCodecCancelledProbe(t *testing.T) {
	var calls, status atomic.Int32
	var blockNext, sawBatch atomic.Bool
	status.Store(http.StatusServiceUnavailable)
	probeStarted := make(chan string, 2)
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		calls.Add(1)
		if strings.HasSuffix(r.URL.Path, "/batch") {
			sawBatch.Store(true)
		}
		if blockNext.CompareAndSwap(true, false) {
			probeStarted <- r.URL.Path
			select {
			case <-release:
			case <-r.Context().Done():
			}
			return
		}
		if code := int(status.Load()); code != http.StatusOK {
			http.Error(w, "test upstream failure", code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(routeAnswer))
	}))
	defer server.Close()
	defer close(release)

	remote, advance, _ := newClockedSystemOne(t, "vllm-sr/5.0", "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n")
	if d := remote.deployment("remote-d3"); d.native() {
		t.Fatal("vllm-sr/5.0 deployment unexpectedly used native path")
	}
	ask := func(ctx context.Context, state string) error {
		deadline, _ := ctx.Deadline()
		_, err := remote.Decide(WithDecisionFailover(ctx, deadline), "remote-d3", Request{
			State: state, Questions: []Question{routeQuestion},
		})
		return err
	}
	baseCtx, baseCancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer baseCancel()
	for i := range systemOneFailureThreshold {
		if err := ask(baseCtx, fmt.Sprintf("failing %d", i)); !errors.Is(err, ErrUnavailable) || errors.Is(err, ErrDecisionCircuitOpen) {
			t.Fatalf("failure %d: got %v, want upstream unavailable", i, err)
		}
	}
	advance(systemOneProbeCooldown)

	// Single-state codec probe cancelled before Answered.
	blockNext.Store(true)
	singleCtx, cancelSingle := context.WithTimeout(baseCtx, 5*time.Second)
	singleErr := make(chan error, 1)
	go func() { singleErr <- ask(singleCtx, "cancelled single probe") }()
	select {
	case <-probeStarted:
	case <-baseCtx.Done():
		t.Fatal("single codec probe never reached the server")
	}
	cancelSingle()
	if err := <-singleErr; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled single probe returned %v, want context.Canceled", err)
	}

	// Immediately follow with a fused multi-state batch codec probe cancelled before Answered.
	blockNext.Store(true)
	batchCtx, cancelBatch := context.WithTimeout(baseCtx, 5*time.Second)
	batchDone := make(chan []error, 1)
	go func() {
		_, errs := runStageIn(batchCtx, DefaultBundleWindow,
			asker{deployments: []string{"remote-d3"}, ask: func(ctx context.Context) error {
				return ask(ctx, "cancelled batch state 1")
			}},
			asker{deployments: []string{"remote-d3"}, ask: func(ctx context.Context) error {
				return ask(ctx, "cancelled batch state 2")
			}},
		)
		batchDone <- errs
	}()
	select {
	case path := <-probeStarted:
		if !strings.HasSuffix(path, "/batch") {
			t.Fatalf("expected multi-state codec probe on /batch, got %q", path)
		}
	case <-baseCtx.Done():
		t.Fatal("batch codec probe never reached the server")
	}
	cancelBatch()
	for i, err := range <-batchDone {
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled batch probe state %d returned %v, want context.Canceled", i, err)
		}
	}
	// Bundled callers return on carrier cancellation before target.send unwinds;
	// wait briefly for the background send goroutine to release the probe slot.
	breaker := &remote.deployment("remote-d3").breaker
	deadline := time.Now().Add(2 * time.Second)
	for {
		breaker.mu.Lock()
		probing := breaker.probing
		breaker.mu.Unlock()
		if !probing {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("cancelled batch codec probe left breaker stuck in probing state")
		}
		time.Sleep(5 * time.Millisecond)
	}

	// Without advancing the clock, the next failover call must be admitted as a
	// live recovery probe and close the circuit on HTTP 200.
	status.Store(http.StatusOK)
	if err := ask(baseCtx, "recovery probe"); err != nil {
		t.Fatalf("recovery probe after cancelled codec probes failed: %v", err)
	}
	if err := ask(baseCtx, "post-recovery traffic"); err != nil {
		t.Fatalf("post-recovery traffic failed: %v", err)
	}
	if !sawBatch.Load() {
		t.Fatal("multi-state codec probe did not exercise /batch")
	}
	if got, want := calls.Load(), int32(systemOneFailureThreshold+4); got != want {
		t.Fatalf("upstream POSTs = %d, want %d", got, want)
	}
}

func TestSystemOneDecisionBreakerCodecEmptyAndPlannedRejectProbe(t *testing.T) {
	for _, errs := range [][]error{nil, {}} {
		got := codecHealthOutcome(errs)
		if !errors.Is(got, context.Canceled) {
			t.Fatalf("codecHealthOutcome(%v) = %v, want context.Canceled", errs, got)
		}
		if CanFailOverDecision(got) {
			t.Fatalf("codecHealthOutcome(%v) = %v should not be retryable", errs, got)
		}
	}

	var calls, status atomic.Int32
	status.Store(http.StatusServiceUnavailable)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		calls.Add(1)
		if code := int(status.Load()); code != http.StatusOK {
			http.Error(w, "test upstream failure", code)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(routeAnswer))
	}))
	defer server.Close()

	remote, advance, _ := newClockedSystemOne(t, "vllm-sr/5.0", "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n")
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	deadline, _ := ctx.Deadline()
	ask := func(state string, question Question) error {
		_, err := remote.Decide(WithDecisionFailover(ctx, deadline), "remote-d3", Request{
			State: state, Questions: []Question{question},
		})
		return err
	}
	for i := range systemOneFailureThreshold {
		if err := ask(fmt.Sprintf("failing %d", i), routeQuestion); !errors.Is(err, ErrUnavailable) || errors.Is(err, ErrDecisionCircuitOpen) {
			t.Fatalf("failure %d: got %v, want upstream unavailable", i, err)
		}
	}
	advance(systemOneProbeCooldown)

	// Empty question type fails stateRequest during planning (planErrs -> ProblemRejected -> ErrRejected)
	// before any HTTP call; it must return ErrRejected and release the probe without extending cooldown.
	beforeReject := calls.Load()
	if err := ask("invalid question", Question{ID: "bad"}); !errors.Is(err, ErrRejected) || errors.Is(err, ErrDecisionCircuitOpen) {
		t.Fatalf("planned-reject probe returned %v, want ErrRejected", err)
	}
	if calls.Load() != beforeReject {
		t.Fatalf("planned-reject probe sent an upstream request: calls=%d want=%d", calls.Load(), beforeReject)
	}

	status.Store(http.StatusOK)
	if err := ask("immediate valid probe", routeQuestion); err != nil {
		t.Fatalf("valid probe after planned-reject probe failed (cooldown extended or probe stuck): %v", err)
	}
	if err := ask("normal traffic", routeQuestion); err != nil {
		t.Fatalf("normal traffic after recovery failed: %v", err)
	}
	if got, want := calls.Load(), int32(systemOneFailureThreshold+2); got != want {
		t.Fatalf("upstream POSTs = %d, want %d", got, want)
	}
}

func TestSystemOneDecisionBreakerProbeReleasedWithoutAnswered(t *testing.T) {
	remote, advance, now := newClockedSystemOne(t, "vllm-sr/5.0", "        endpoint: http://127.0.0.1:1/v1/systemone\n        model: vllm-sr/d3-ultra\n")
	d := remote.deployment("remote-d3")
	for range systemOneFailureThreshold {
		attempt, allowed := d.breaker.begin(now())
		if !allowed {
			t.Fatal("closed circuit refused attempt")
		}
		d.breaker.finish(attempt, now(), ErrUnavailable, false)
	}
	advance(systemOneProbeCooldown)

	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	deadline, _ := ctx.Deadline()
	task := &bundleTask{
		calls: []*bundleCall{{
			ctx:      ctx,
			done:     make(chan struct{}),
			decision: &decisionCall{failoverDeadline: deadline},
		}},
		decision: &fusedDecision{},
	}
	// Empty decision.states causes Exchange.Ask to return without calling Answered;
	// send's deferred guard must still release the half-open probe slot.
	d.send(ctx, task)

	probe, allowed := d.breaker.begin(now())
	if !allowed || !probe.probe {
		t.Fatal("probe slot remained stuck after send returned without Answered")
	}
	d.breaker.finish(probe, now(), context.Canceled, true)
}
