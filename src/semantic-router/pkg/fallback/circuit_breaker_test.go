package fallback

import (
	"testing"
	"time"
)

func TestBackendCircuitBreaker(t *testing.T) {
	cfg := CircuitBreakerConfig{
		ConsecutiveFailures: 3,
		CooldownPeriod:      10 * time.Second,
		HalfOpenProbes:      1,
	}
	cb := NewBackendCircuitBreaker(cfg)
	simulatedTime := time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC)
	cb.nowFunc = func() time.Time { return simulatedTime }

	backend := "primary-backend"

	t.Run("initially closed", func(t *testing.T) {
		if !cb.Allow(backend) {
			t.Errorf("expected initially closed circuit to allow requests")
		}
		if cb.GetState(backend) != StateClosed {
			t.Errorf("expected StateClosed, got %s", cb.GetState(backend))
		}
	})

	t.Run("opens after threshold failures", func(t *testing.T) {
		cb.RecordFailure(backend)
		cb.RecordFailure(backend)
		if !cb.Allow(backend) {
			t.Errorf("should allow before threshold reached")
		}
		if cb.GetState(backend) != StateClosed {
			t.Errorf("should still be StateClosed, got %s", cb.GetState(backend))
		}

		// 3rd failure reaches threshold
		cb.RecordFailure(backend)
		if cb.GetState(backend) != StateOpen {
			t.Errorf("expected StateOpen after 3 failures, got %s", cb.GetState(backend))
		}
		if cb.Allow(backend) {
			t.Errorf("expected open circuit to disallow requests")
		}
	})

	t.Run("transitions to half-open after cooldown and recovers on success", func(t *testing.T) {
		// Advance time by 5s (still within 10s cooldown)
		simulatedTime = simulatedTime.Add(5 * time.Second)
		if cb.Allow(backend) {
			t.Errorf("should disallow while within cooldown")
		}

		// Advance time past cooldown
		simulatedTime = simulatedTime.Add(6 * time.Second) // total +11s
		probeAllowed, probeToken := cb.AllowToken(backend)
		if !probeAllowed {
			t.Errorf("should allow probe request after cooldown")
		}
		if cb.GetState(backend) != StateHalfOpen {
			t.Errorf("expected StateHalfOpen, got %s", cb.GetState(backend))
		}

		// Second probe should be rejected because HalfOpenProbes is 1
		if cb.Allow(backend) {
			t.Errorf("should disallow concurrent probe beyond HalfOpenProbes")
		}

		// Successful probe closes circuit
		cb.RecordSuccessToken(backend, probeToken)
		if cb.GetState(backend) != StateClosed {
			t.Errorf("expected StateClosed after success, got %s", cb.GetState(backend))
		}
		if !cb.Allow(backend) {
			t.Errorf("should allow requests after returning to closed")
		}
	})

	t.Run("transitions to half-open and re-opens on probe failure", func(t *testing.T) {
		// Cause 3 failures again
		cb.RecordFailure(backend)
		cb.RecordFailure(backend)
		cb.RecordFailure(backend)
		if cb.GetState(backend) != StateOpen {
			t.Errorf("expected StateOpen, got %s", cb.GetState(backend))
		}

		// Advance past cooldown
		simulatedTime = simulatedTime.Add(15 * time.Second)
		if !cb.Allow(backend) {
			t.Errorf("should allow half-open probe")
		}

		// Failed probe re-opens circuit
		cb.RecordFailure(backend)
		if cb.GetState(backend) != StateOpen {
			t.Errorf("expected StateOpen after failed probe, got %s", cb.GetState(backend))
		}
		if cb.Allow(backend) {
			t.Errorf("should disallow after re-opening")
		}
	})

	t.Run("independent tracking across backends", func(t *testing.T) {
		otherBackend := "fallback-backend"
		if !cb.Allow(otherBackend) {
			t.Errorf("independent backend should be allowed even if first backend is open")
		}
		if cb.GetState(otherBackend) != StateClosed {
			t.Errorf("other backend should be closed, got %s", cb.GetState(otherBackend))
		}
	})

	t.Run("half-open allows fresh probe if previous probe dropped after cooldown", func(t *testing.T) {
		droppedBackend := "dropped-probe-backend"
		cb.RecordFailure(droppedBackend)
		cb.RecordFailure(droppedBackend)
		cb.RecordFailure(droppedBackend)
		if cb.GetState(droppedBackend) != StateOpen {
			t.Fatalf("expected StateOpen")
		}

		// Advance past cooldown to enter half-open
		simulatedTime = simulatedTime.Add(15 * time.Second)
		if !cb.Allow(droppedBackend) {
			t.Fatalf("should allow initial probe")
		}
		if cb.GetState(droppedBackend) != StateHalfOpen {
			t.Fatalf("expected StateHalfOpen")
		}

		// Subsequent probe should be blocked while probe in-flight
		if cb.Allow(droppedBackend) {
			t.Errorf("concurrent probe should be disallowed")
		}

		// Suppose probe hangs / drops and never calls RecordSuccess or RecordFailure.
		// Advance another cooldown period.
		simulatedTime = simulatedTime.Add(12 * time.Second)
		if !cb.Allow(droppedBackend) {
			t.Errorf("expected circuit breaker to allow fresh probe after cooldown rather than deadlocking")
		}
	})

	t.Run("reset clears all states", func(t *testing.T) {
		cb.Reset()
		if cb.GetState(backend) != StateClosed {
			t.Errorf("reset should restore StateClosed")
		}
		if !cb.Allow(backend) {
			t.Errorf("reset should allow requests")
		}
	})
}

// TestBackendCircuitBreakerLateSuccessDoesNotCloseOpenCircuit covers the race
// where an attempt admitted while the breaker was closed completes after other
// attempts opened it. Its success must not silently restore traffic; only a
// half-open probe may close an open breaker.
func TestBackendCircuitBreakerLateSuccessDoesNotCloseOpenCircuit(t *testing.T) {
	cfg := CircuitBreakerConfig{
		ConsecutiveFailures: 2,
		CooldownPeriod:      10 * time.Second,
		HalfOpenProbes:      1,
	}
	cb := NewBackendCircuitBreaker(cfg)
	now := time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC)
	cb.nowFunc = func() time.Time { return now }
	const backend = "late-success"

	// An attempt is admitted while the breaker is still closed.
	if !cb.Allow(backend) {
		t.Fatal("closed breaker must admit the attempt")
	}
	// Two other attempts fail and open the breaker.
	cb.RecordFailure(backend)
	cb.RecordFailure(backend)
	if cb.GetState(backend) != StateOpen {
		t.Fatalf("expected StateOpen, got %s", cb.GetState(backend))
	}

	// The earlier attempt completes successfully after the breaker opened.
	cb.RecordSuccess(backend)
	if cb.GetState(backend) != StateOpen {
		t.Fatalf("a late success must not close an open breaker, got %s", cb.GetState(backend))
	}
	if cb.Allow(backend) {
		t.Fatal("open breaker must still refuse traffic")
	}

	// A real half-open probe still recovers the backend.
	now = now.Add(11 * time.Second)
	probeAllowed, probeToken := cb.AllowToken(backend)
	if !probeAllowed {
		t.Fatal("cooldown must admit a probe")
	}
	if cb.GetState(backend) != StateHalfOpen {
		t.Fatalf("expected StateHalfOpen, got %s", cb.GetState(backend))
	}
	cb.RecordSuccessToken(backend, probeToken)
	if cb.GetState(backend) != StateClosed {
		t.Fatalf("a probe success must close the breaker, got %s", cb.GetState(backend))
	}
}

// TestBackendCircuitBreakerLateSuccessKeepsPendingProbeOpen covers the follow-up
// on issue #8245: an attempt admitted while the breaker was closed can complete
// after a half-open probe has been admitted but while it is still pending. That
// late success must not close the breaker; only the pending probe's success may.
func TestBackendCircuitBreakerLateSuccessKeepsPendingProbeOpen(t *testing.T) {
	cfg := CircuitBreakerConfig{
		ConsecutiveFailures: 2,
		CooldownPeriod:      10 * time.Second,
		HalfOpenProbes:      1,
	}
	cb := NewBackendCircuitBreaker(cfg)
	now := time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC)
	cb.nowFunc = func() time.Time { return now }
	const backend = "pending-probe"

	// The old attempt is admitted while the breaker is closed.
	if !cb.Allow(backend) {
		t.Fatal("closed breaker must admit the attempt")
	}
	cb.RecordFailure(backend)
	cb.RecordFailure(backend)
	if cb.GetState(backend) != StateOpen {
		t.Fatalf("expected StateOpen, got %s", cb.GetState(backend))
	}

	// Cooldown ends and a half-open probe is admitted.
	now = now.Add(11 * time.Second)
	probeAllowed, probeToken := cb.AllowToken(backend)
	if !probeAllowed {
		t.Fatal("cooldown must admit a probe")
	}
	if cb.GetState(backend) != StateHalfOpen {
		t.Fatalf("expected StateHalfOpen, got %s", cb.GetState(backend))
	}

	// The old attempt succeeds while the probe is still pending. It carries no
	// probe token, so the breaker must stay half-open.
	cb.RecordSuccessToken(backend, 0)
	if cb.GetState(backend) != StateHalfOpen {
		t.Fatalf("a late success must not close a pending probe, got %s", cb.GetState(backend))
	}
	if cb.Allow(backend) {
		t.Fatal("the pending probe must still hold the only half-open slot")
	}

	// The probe's own success closes the breaker.
	cb.RecordSuccessToken(backend, probeToken)
	if cb.GetState(backend) != StateClosed {
		t.Fatalf("the pending probe's success must close the breaker, got %s", cb.GetState(backend))
	}
}

// TestBackendCircuitBreakerLateSuccessAfterCooldownKeepsOpenCircuit covers the
// primary-request path: an attempt admitted before the breaker opened can
// complete after the cool-down. Its start time predates the failure, so it is
// not a recovery probe and must not close the breaker.
func TestBackendCircuitBreakerLateSuccessAfterCooldownKeepsOpenCircuit(t *testing.T) {
	cfg := CircuitBreakerConfig{
		ConsecutiveFailures: 2,
		CooldownPeriod:      10 * time.Second,
		HalfOpenProbes:      1,
	}
	cb := NewBackendCircuitBreaker(cfg)
	now := time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC)
	cb.nowFunc = func() time.Time { return now }
	const backend = "late-primary"

	oldStart := now
	cb.RecordFailure(backend)
	cb.RecordFailure(backend)
	if cb.GetState(backend) != StateOpen {
		t.Fatalf("expected StateOpen, got %s", cb.GetState(backend))
	}

	// The old request completes after the cool-down.
	now = now.Add(11 * time.Second)
	cb.RecordSuccessAt(backend, oldStart)
	if cb.GetState(backend) != StateOpen {
		t.Fatalf("a late success from before the failure must not close the breaker, got %s", cb.GetState(backend))
	}
}

// TestBackendCircuitBreakerPrimarySuccessAfterCooldownClosesOpenCircuit keeps
// the primary recovery path working: a request that starts after the breaker
// opened and after the cool-down is the recovery probe.
func TestBackendCircuitBreakerPrimarySuccessAfterCooldownClosesOpenCircuit(t *testing.T) {
	cfg := CircuitBreakerConfig{
		ConsecutiveFailures: 2,
		CooldownPeriod:      10 * time.Second,
		HalfOpenProbes:      1,
	}
	cb := NewBackendCircuitBreaker(cfg)
	now := time.Date(2026, 9, 16, 12, 0, 0, 0, time.UTC)
	cb.nowFunc = func() time.Time { return now }
	const backend = "primary-recovers"

	cb.RecordFailure(backend)
	cb.RecordFailure(backend)
	if cb.GetState(backend) != StateOpen {
		t.Fatalf("expected StateOpen, got %s", cb.GetState(backend))
	}

	now = now.Add(11 * time.Second)
	cb.RecordSuccessAt(backend, now)
	if cb.GetState(backend) != StateClosed {
		t.Fatalf("a request that started after the cool-down must close the breaker, got %s", cb.GetState(backend))
	}
}

// TestBackendCircuitBreakerReleasedProbeGoesToTheNextCaller covers an attempt
// admitted as the half-open probe that never reaches the backend: once its token
// is released, the next caller is the probe at once, or a request that starts
// then closes the breaker, as before the probe was admitted.
func TestBackendCircuitBreakerReleasedProbeGoesToTheNextCaller(t *testing.T) {
	const backend = "released-probe"
	now := time.Date(2026, 12, 30, 12, 0, 0, 0, time.UTC)
	ready := func(probes int) *BackendCircuitBreaker {
		cb := NewBackendCircuitBreaker(CircuitBreakerConfig{ConsecutiveFailures: 1, CooldownPeriod: 10 * time.Second, HalfOpenProbes: probes})
		cb.nowFunc = func() time.Time { return now }
		cb.RecordFailure(backend)
		now = now.Add(10 * time.Second)
		return cb
	}
	probe := func(cb *BackendCircuitBreaker, want bool) uint64 {
		t.Helper()
		allowed, token := cb.AllowToken(backend)
		if allowed != want {
			t.Fatalf("allowed = %v, want %v", allowed, want)
		}
		return token
	}
	state := func(cb *BackendCircuitBreaker, want CircuitState) {
		t.Helper()
		if got := cb.GetState(backend); got != want {
			t.Fatalf("state = %s, want %s", got, want)
		}
	}

	cb := ready(1)
	unused := probe(cb, true)
	probe(cb, false)
	cb.ReleaseToken(backend, unused)
	next := probe(cb, true)
	// The released token is worth nothing by now: it neither frees nor settles
	// the probe that took its place.
	cb.ReleaseToken(backend, unused)
	probe(cb, false)
	cb.RecordSuccessToken(backend, unused)
	state(cb, StateHalfOpen)
	cb.RecordSuccessToken(backend, next)
	state(cb, StateClosed)

	cb = ready(1)
	cb.ReleaseToken(backend, probe(cb, true))
	cb.RecordSuccessAt(backend, now)
	state(cb, StateClosed)

	cb = ready(2)
	first, second := probe(cb, true), probe(cb, true)
	cb.ReleaseToken(backend, second)
	state(cb, StateHalfOpen)
	probe(cb, true)
	probe(cb, false)
	cb.RecordSuccessToken(backend, first)
	state(cb, StateClosed)

	cb.ReleaseToken("never-called", 1)
}
