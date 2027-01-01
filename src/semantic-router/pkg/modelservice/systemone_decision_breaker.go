package modelservice

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"
)

// Match the ordinary backend breaker's defaults without sharing its state or
// its policy for replacing probes that have not yet returned.
const (
	systemOneFailureThreshold = 3
	systemOneProbeCooldown    = 30 * time.Second
)

// ErrDecisionCircuitOpen means an attempt was skipped, not sent. It is still
// unavailable if the failover chain has no eligible answerer.
var ErrDecisionCircuitOpen = fmt.Errorf("%w: decision deployment circuit open", ErrUnavailable)

// RemoteSystemOneOption configures the remote signal client.
type RemoteSystemOneOption func(*RemoteSystemOne)

// WithDecisionBreakerClock supplies the clock for circuit cooldowns.
func WithDecisionBreakerClock(now func() time.Time) RemoteSystemOneOption {
	return func(remote *RemoteSystemOne) { remote.breakerNow = now }
}

type decisionFailoverKey struct{}

// WithDecisionFailover marks an attempt on the custom-signal failover path.
// ownDeadline is the attempt's deadline before any earlier caller cap.
func WithDecisionFailover(attempt context.Context, ownDeadline time.Time) context.Context {
	return context.WithValue(attempt, decisionFailoverKey{}, ownDeadline)
}

type preDispatchDeadlineError struct{ err error }

func (e preDispatchDeadlineError) Error() string { return e.err.Error() }
func (e preDispatchDeadlineError) Unwrap() error { return e.err }

func preDispatchDeadline(err error) error {
	if err == nil {
		return nil
	}
	return preDispatchDeadlineError{err: err}
}

func isPreDispatchDeadline(err error) bool {
	var target preDispatchDeadlineError
	return errors.As(err, &target)
}

// callerEndedExchange uses the deadline that actually governed the wire
// exchange. A fused exchange gets the latest caller's deadline, so an early
// caller's expiry cannot hide another caller's full deployment timeout.
// Deadlines that expire before a wire request is dispatched are also excluded.
func callerEndedExchange(ctx context.Context, task *bundleTask, err error) bool {
	if isPreDispatchDeadline(err) || errors.Is(ctx.Err(), context.Canceled) || errors.Is(err, context.Canceled) {
		return true
	}
	if !errors.Is(err, context.DeadlineExceeded) || !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return false
	}
	deadline, _ := ctx.Deadline()
	for _, call := range task.calls {
		if effective, ok := call.ctx.Deadline(); ok && effective.Equal(deadline) &&
			!deadline.Before(call.decision.failoverDeadline) {
			return false
		}
	}
	return true
}

// State belongs to one remote deployment. A zero cooldown deadline means
// closed. The epoch prevents late results from old attempts changing a
// later circuit state, including while a recovery probe is in flight.
type systemOneDecisionBreaker struct {
	mu         sync.Mutex
	epoch      uint64
	failures   int
	observed   bool
	retryAfter time.Time
	probing    bool
}

type systemOneBreakerAttempt struct {
	epoch uint64
	probe bool
}

func (b *systemOneDecisionBreaker) begin(now time.Time) (systemOneBreakerAttempt, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.observed = true
	if b.probing || now.Before(b.retryAfter) {
		return systemOneBreakerAttempt{}, false
	}
	probe := !b.retryAfter.IsZero()
	b.probing = probe
	return systemOneBreakerAttempt{epoch: b.epoch, probe: probe}, true
}

// state reports the circuit phase without admitting a probe. A deployment that
// has never reached admission has no state yet. A cooldown that has elapsed
// stays "open" until a request claims the half-open slot; "half_open" means
// that probe is in flight.
func (b *systemOneDecisionBreaker) state() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	switch {
	case !b.observed:
		return ""
	case b.probing:
		return "half_open"
	case !b.retryAfter.IsZero():
		return "open"
	default:
		return "closed"
	}
}

func (b *systemOneDecisionBreaker) finish(attempt systemOneBreakerAttempt, now time.Time, err error, ignored bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if attempt.epoch != b.epoch {
		return
	}
	if attempt.probe {
		b.probing = false
		b.epoch++
		if ignored || (err != nil && !CanFailOverDecision(err)) {
			return // let the next request probe without extending cooldown
		}
		if err != nil {
			b.retryAfter = now.Add(systemOneProbeCooldown)
		} else {
			b.retryAfter = time.Time{}
			b.failures = 0
		}
		return
	}
	if ignored {
		return
	}
	if err == nil {
		b.failures = 0
	} else if CanFailOverDecision(err) {
		b.failures++
		if b.failures == systemOneFailureThreshold {
			b.retryAfter = now.Add(systemOneProbeCooldown)
			b.epoch++
		}
	}
}
