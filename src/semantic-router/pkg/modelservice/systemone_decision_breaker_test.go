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
