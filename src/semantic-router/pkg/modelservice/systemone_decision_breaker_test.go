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

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/connector"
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
	breaker := remote.deployment("remote-d3").breaker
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
	breaker := remote.deployment("remote-d3").breaker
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

// preDispatchTestContext passes initial request encoding and breaker admission,
// then presents <1ms remaining and expires when the deployment prepares its wire
// exchange, deterministically exercising pre-dispatch timeouts without scheduler races.
type preDispatchTestContext struct {
	context.Context
	mu          sync.Mutex
	ownDeadline time.Time
	latched     time.Time
	reads       int
	done        chan struct{}
	closed      bool
}

func newPreDispatchTestContext(parent context.Context) (*preDispatchTestContext, time.Time) {
	own := time.Now()
	return &preDispatchTestContext{
		Context:     parent,
		ownDeadline: own,
		done:        make(chan struct{}),
	}, own
}

func (c *preDispatchTestContext) Deadline() (time.Time, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.reads++
	if c.reads == 1 {
		return c.ownDeadline.Add(time.Second), true
	}
	if c.latched.IsZero() {
		c.latched = time.Now()
		if c.latched.Before(c.ownDeadline) {
			c.latched = c.ownDeadline
		}
		if !c.closed {
			c.closed = true
			close(c.done)
		}
	}
	return c.latched, true
}

func (c *preDispatchTestContext) Done() <-chan struct{} { return c.done }

func (c *preDispatchTestContext) Err() error {
	select {
	case <-c.done:
		return context.DeadlineExceeded
	default:
		return nil
	}
}

func TestSystemOneDecisionBreakerPreDispatchTimeouts(t *testing.T) {
	// A real wire timeout in a fused codec exchange must not be masked by a
	// sibling state's pre-dispatch deadline.
	preErr := preDispatchDeadline(context.DeadlineExceeded)
	if got := codecHealthOutcome([]error{preErr, context.DeadlineExceeded}); isPreDispatchDeadline(got) || !errors.Is(got, context.DeadlineExceeded) {
		t.Fatalf("codecHealthOutcome([preDispatch, wireTimeout]) = %v, want wire DeadlineExceeded", got)
	}
	if got := codecHealthOutcome([]error{preErr, ErrRejected}); !errors.Is(got, ErrRejected) {
		t.Fatalf("codecHealthOutcome([preDispatch, ErrRejected]) = %v, want ErrRejected", got)
	}

	for _, schema := range []string{"vllm-sr/4.0", "vllm-sr/5.0"} {
		t.Run(schema+"/closed", func(t *testing.T) {
			var calls, status atomic.Int32
			status.Store(http.StatusOK)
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

			remote, _, _ := newClockedSystemOne(t, schema, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n")
			baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			breaker := remote.deployment("remote-d3").breaker

			for i := range systemOneFailureThreshold + 1 {
				pctx, own := newPreDispatchTestContext(baseCtx)
				_, err := remote.Decide(WithDecisionFailover(pctx, own), "remote-d3", Request{
					State: fmt.Sprintf("pre-dispatch closed %d", i), Questions: []Question{routeQuestion},
				})
				if !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrDecisionCircuitOpen) {
					t.Fatalf("attempt %d: got %v, want pre-dispatch context.DeadlineExceeded", i, err)
				}
			}
			if got := calls.Load(); got != 0 {
				t.Fatalf("pre-dispatch timeouts sent %d POSTs, want 0", got)
			}
			breaker.mu.Lock()
			failures, retryAfter := breaker.failures, breaker.retryAfter
			breaker.mu.Unlock()
			if failures != 0 || !retryAfter.IsZero() {
				t.Fatalf("pre-dispatch timeouts altered closed breaker state: failures=%d retryAfter=%v", failures, retryAfter)
			}

			// Pre-dispatch timeouts must neither tip partial wire failures over the
			// threshold nor wipe them out.
			status.Store(http.StatusServiceUnavailable)
			deadline, _ := baseCtx.Deadline()
			for i := range systemOneFailureThreshold - 1 {
				_, err := remote.Decide(WithDecisionFailover(baseCtx, deadline), "remote-d3", Request{
					State: fmt.Sprintf("wire failure %d", i), Questions: []Question{routeQuestion},
				})
				if !errors.Is(err, ErrUnavailable) {
					t.Fatalf("wire failure %d: got %v, want ErrUnavailable", i, err)
				}
			}
			pctx, own := newPreDispatchTestContext(baseCtx)
			if _, err := remote.Decide(WithDecisionFailover(pctx, own), "remote-d3", Request{
				State: "pre-dispatch after partial failures", Questions: []Question{routeQuestion},
			}); !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrDecisionCircuitOpen) {
				t.Fatalf("got %v, want pre-dispatch context.DeadlineExceeded", err)
			}
			breaker.mu.Lock()
			failures, retryAfter = breaker.failures, breaker.retryAfter
			breaker.mu.Unlock()
			if failures != systemOneFailureThreshold-1 || !retryAfter.IsZero() {
				t.Fatalf("breaker state after partial wire failures + pre-dispatch timeout: failures=%d retryAfter=%v", failures, retryAfter)
			}

			status.Store(http.StatusOK)
			if _, err := remote.Decide(WithDecisionFailover(baseCtx, deadline), "remote-d3", Request{
				State: "healthy call", Questions: []Question{routeQuestion},
			}); err != nil {
				t.Fatalf("healthy call after pre-dispatch timeouts failed: %v", err)
			}
			if got, want := calls.Load(), int32(systemOneFailureThreshold); got != want {
				t.Fatalf("upstream POSTs = %d, want %d", got, want)
			}
		})

		t.Run(schema+"/half-open", func(t *testing.T) {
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

			remote, advance, _ := newClockedSystemOne(t, schema, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n")
			baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			deadline, _ := baseCtx.Deadline()
			ask := func(state string) error {
				_, err := remote.Decide(WithDecisionFailover(baseCtx, deadline), "remote-d3", Request{
					State: state, Questions: []Question{routeQuestion},
				})
				return err
			}
			for i := range systemOneFailureThreshold {
				if err := ask(fmt.Sprintf("failing %d", i)); !errors.Is(err, ErrUnavailable) || errors.Is(err, ErrDecisionCircuitOpen) {
					t.Fatalf("failure %d: got %v, want ErrUnavailable", i, err)
				}
			}
			advance(systemOneProbeCooldown)

			breaker := remote.deployment("remote-d3").breaker
			breaker.mu.Lock()
			epochBefore := breaker.epoch
			retryAfterBefore := breaker.retryAfter
			breaker.mu.Unlock()

			pctx, own := newPreDispatchTestContext(baseCtx)
			if _, err := remote.Decide(WithDecisionFailover(pctx, own), "remote-d3", Request{
				State: "unsent half-open probe", Questions: []Question{routeQuestion},
			}); !errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrDecisionCircuitOpen) {
				t.Fatalf("unsent half-open probe returned %v, want context.DeadlineExceeded", err)
			}
			if got, want := calls.Load(), int32(systemOneFailureThreshold); got != want {
				t.Fatalf("unsent half-open probe sent a POST: calls=%d, want %d", got, want)
			}
			breaker.mu.Lock()
			probing := breaker.probing
			epochAfter := breaker.epoch
			retryAfterAfter := breaker.retryAfter
			breaker.mu.Unlock()
			if probing {
				t.Fatal("unsent half-open probe did not release its probe slot")
			}
			if epochAfter != epochBefore+1 {
				t.Fatalf("half-open probe did not pass through breaker admission/release: epoch=%d, want %d", epochAfter, epochBefore+1)
			}
			if !retryAfterAfter.Equal(retryAfterBefore) {
				t.Fatalf("unsent half-open probe altered cooldown: got %v, want %v", retryAfterAfter, retryAfterBefore)
			}

			// Without advancing the clock, the very next request with budget must be
			// admitted as a recovery probe and close the circuit on HTTP 200.
			status.Store(http.StatusOK)
			if err := ask("immediate recovery probe"); err != nil {
				t.Fatalf("recovery probe after unsent probe failed: %v", err)
			}
			if err := ask("post-recovery traffic"); err != nil {
				t.Fatalf("post-recovery traffic failed: %v", err)
			}
			if got, want := calls.Load(), int32(systemOneFailureThreshold+2); got != want {
				t.Fatalf("upstream POSTs = %d, want %d", got, want)
			}
		})
	}
}

// deadlineOnTriggerContext starts live with a fixed deadline and transitions
// to context.DeadlineExceeded when trigger() fires (for example, inside the
// connector's credential authorizer before any HTTP POST is dispatched).
type deadlineOnTriggerContext struct {
	context.Context
	deadline time.Time
	done     chan struct{}
	trigger  func()
}

func newDeadlineOnTriggerContext(parent context.Context) (*deadlineOnTriggerContext, time.Time) {
	deadline := time.Now().Add(time.Second)
	done := make(chan struct{})
	return &deadlineOnTriggerContext{
		Context:  parent,
		deadline: deadline,
		done:     done,
		trigger:  sync.OnceFunc(func() { close(done) }),
	}, deadline
}

func (c *deadlineOnTriggerContext) Deadline() (time.Time, bool) { return c.deadline, true }
func (c *deadlineOnTriggerContext) Done() <-chan struct{}       { return c.done }

func (c *deadlineOnTriggerContext) Err() error {
	select {
	case <-c.done:
		return context.DeadlineExceeded
	default:
		return nil
	}
}

func TestSystemOneDecisionBreakerCredentialTimeoutAfterDeadline(t *testing.T) {
	for _, schema := range []string{"vllm-sr/4.0", "vllm-sr/5.0"} {
		t.Run(schema+"/closed", func(t *testing.T) {
			var calls, status, authAttempts atomic.Int32
			var failCredential atomic.Bool
			var activeTrigger atomic.Pointer[func()]
			status.Store(http.StatusOK)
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

			remote, _, _ := newClockedSystemOne(t, schema, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n")
			d := remote.deployment("remote-d3")
			_ = d.client.Close()
			client, clientErr := connector.New(server.URL+"/v1/systemone", func(_ context.Context, req *http.Request) error {
				n := authAttempts.Add(1)
				if failCredential.Load() {
					if fn := activeTrigger.Load(); fn != nil {
						(*fn)()
					}
					if n%2 == 0 {
						return context.DeadlineExceeded
					}
					return errors.New("credential read failed after deadline")
				}
				req.Header.Set("Authorization", "Bearer test-token")
				return nil
			}, connector.Options{
				AttemptTimeout:   time.Second,
				MaxRequestBytes:  systemOneRequestLimit,
				MaxResponseBytes: SystemOneResponseLimit,
				MaxErrorBytes:    SystemOneResponseLimit,
			})
			if clientErr != nil {
				t.Fatal(clientErr)
			}
			d.client = client

			baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			baseDeadline, _ := baseCtx.Deadline()
			failCredential.Store(true)
			for i := range systemOneFailureThreshold + 1 {
				dctx, own := newDeadlineOnTriggerContext(baseCtx)
				trigger := dctx.trigger
				activeTrigger.Store(&trigger)
				_, askErr := remote.Decide(WithDecisionFailover(dctx, own), "remote-d3", Request{
					State: fmt.Sprintf("credential timeout closed %d", i), Questions: []Question{routeQuestion},
				})
				if !errors.Is(askErr, context.DeadlineExceeded) || errors.Is(askErr, ErrDecisionCircuitOpen) {
					t.Fatalf("attempt %d: got %v, want pre-dispatch context.DeadlineExceeded", i, askErr)
				}
			}
			// Also cover an authorizer returning context.DeadlineExceeded (e.g. from
			// connector AttemptTimeout) while the outer caller context is still live.
			activeTrigger.Store(nil)
			authAttempts.Store(1) // next Add(1) == 2 (even -> returns context.DeadlineExceeded)
			if _, askErr := remote.Decide(WithDecisionFailover(baseCtx, baseDeadline), "remote-d3", Request{
				State: "credential attempt timeout with live caller ctx", Questions: []Question{routeQuestion},
			}); !errors.Is(askErr, context.DeadlineExceeded) || errors.Is(askErr, ErrDecisionCircuitOpen) {
				t.Fatalf("got %v, want pre-dispatch context.DeadlineExceeded", askErr)
			}
			if got := calls.Load(); got != 0 {
				t.Fatalf("credential failures sent %d POSTs, want 0", got)
			}
			d.breaker.mu.Lock()
			failures, retryAfter := d.breaker.failures, d.breaker.retryAfter
			d.breaker.mu.Unlock()
			if failures != 0 || !retryAfter.IsZero() {
				t.Fatalf("credential timeouts altered closed breaker state: failures=%d retryAfter=%v", failures, retryAfter)
			}

			failCredential.Store(false)
			if _, askErr := remote.Decide(WithDecisionFailover(baseCtx, baseDeadline), "remote-d3", Request{
				State: "healthy call after credential timeouts", Questions: []Question{routeQuestion},
			}); askErr != nil {
				t.Fatalf("healthy call after credential timeouts failed: %v", askErr)
			}
			if got := calls.Load(); got != 1 {
				t.Fatalf("upstream POSTs = %d, want 1", got)
			}
		})

		t.Run(schema+"/half-open", func(t *testing.T) {
			var calls, status atomic.Int32
			var failCredential atomic.Bool
			var activeTrigger atomic.Pointer[func()]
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

			remote, advance, _ := newClockedSystemOne(t, schema, "        endpoint: "+server.URL+"/v1/systemone\n        model: vllm-sr/d3-ultra\n")
			d := remote.deployment("remote-d3")
			_ = d.client.Close()
			client, clientErr := connector.New(server.URL+"/v1/systemone", func(_ context.Context, req *http.Request) error {
				if failCredential.Load() {
					if fn := activeTrigger.Load(); fn != nil {
						(*fn)()
					}
					return errors.New("credential read failed after deadline")
				}
				req.Header.Set("Authorization", "Bearer test-token")
				return nil
			}, connector.Options{
				AttemptTimeout:   time.Second,
				MaxRequestBytes:  systemOneRequestLimit,
				MaxResponseBytes: SystemOneResponseLimit,
				MaxErrorBytes:    SystemOneResponseLimit,
			})
			if clientErr != nil {
				t.Fatal(clientErr)
			}
			d.client = client

			baseCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			baseDeadline, _ := baseCtx.Deadline()
			ask := func(state string) error {
				_, askErr := remote.Decide(WithDecisionFailover(baseCtx, baseDeadline), "remote-d3", Request{
					State: state, Questions: []Question{routeQuestion},
				})
				return askErr
			}
			for i := range systemOneFailureThreshold {
				if askErr := ask(fmt.Sprintf("failing %d", i)); !errors.Is(askErr, ErrUnavailable) || errors.Is(askErr, ErrDecisionCircuitOpen) {
					t.Fatalf("failure %d: got %v, want ErrUnavailable", i, askErr)
				}
			}
			advance(systemOneProbeCooldown)

			d.breaker.mu.Lock()
			epochBefore := d.breaker.epoch
			retryAfterBefore := d.breaker.retryAfter
			d.breaker.mu.Unlock()

			failCredential.Store(true)
			dctx, own := newDeadlineOnTriggerContext(baseCtx)
			trigger := dctx.trigger
			activeTrigger.Store(&trigger)
			if _, probeErr := remote.Decide(WithDecisionFailover(dctx, own), "remote-d3", Request{
				State: "half-open credential timeout probe", Questions: []Question{routeQuestion},
			}); !errors.Is(probeErr, context.DeadlineExceeded) || errors.Is(probeErr, ErrDecisionCircuitOpen) {
				t.Fatalf("credential-timeout probe returned %v, want context.DeadlineExceeded", probeErr)
			}
			if got, want := calls.Load(), int32(systemOneFailureThreshold); got != want {
				t.Fatalf("credential-timeout probe sent a POST: calls=%d, want %d", got, want)
			}

			d.breaker.mu.Lock()
			probing := d.breaker.probing
			epochAfter := d.breaker.epoch
			retryAfterAfter := d.breaker.retryAfter
			d.breaker.mu.Unlock()
			if probing {
				t.Fatal("credential-timeout probe did not release its probe slot")
			}
			if epochAfter != epochBefore+1 {
				t.Fatalf("half-open probe did not pass through breaker admission/release: epoch=%d, want %d", epochAfter, epochBefore+1)
			}
			if !retryAfterAfter.Equal(retryAfterBefore) {
				t.Fatalf("credential-timeout probe altered cooldown: got %v, want %v", retryAfterAfter, retryAfterBefore)
			}

			// Without advancing the clock, restoring credentials and upstream health
			// must admit the very next call as a probe and close the circuit.
			failCredential.Store(false)
			activeTrigger.Store(nil)
			status.Store(http.StatusOK)
			if askErr := ask("immediate recovery probe"); askErr != nil {
				t.Fatalf("recovery probe after credential timeout failed: %v", askErr)
			}
			if askErr := ask("post-recovery traffic"); askErr != nil {
				t.Fatalf("post-recovery traffic failed: %v", askErr)
			}
			if got, want := calls.Load(), int32(systemOneFailureThreshold+2); got != want {
				t.Fatalf("upstream POSTs = %d, want %d", got, want)
			}
		})
	}
}

// The client of a configuration reload goes on with what the one before learned
// of a deployment's API, unless the deployment is another one now.
func TestAReloadedDeploymentGoesOnWithWhatIsKnownOfItsAPI(t *testing.T) {
	client := func(model string) *RemoteSystemOne {
		return newSystemOne(t, systemOneConfig(t, "        endpoint: http://127.0.0.1:9/v1/systemone\n        model: "+model+"\n"))
	}
	before := client("vllm-sr/d3-ultra")
	before.deployment("remote-d3").batchDisabled.Store(true)
	for model, same := range map[string]bool{"vllm-sr/d3-ultra": true, "vllm-sr/d3-mini": false} {
		after := client(model)
		after.InheritBreakers(before)
		if got := after.deployment("remote-d3").batchDisabled.Load(); got != same {
			t.Fatalf("%s knows that the API has no batches: %v, want %v", model, got, same)
		}
		if got := after.deployment("remote-d3").breaker == before.deployment("remote-d3").breaker; got != same {
			t.Fatalf("%s shares the circuit breaker: %v, want %v", model, got, same)
		}
	}
	before.InheritBreakers(nil)
}
