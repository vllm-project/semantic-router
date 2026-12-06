package modelservice

import (
	"context"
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

type decisionFailoverKey struct{}

// WithDecisionFailover marks an attempt on the custom-signal failover path.
// The chain context distinguishes a deployment timeout from caller expiry.
func WithDecisionFailover(attempt, chain context.Context) context.Context {
	return context.WithValue(attempt, decisionFailoverKey{}, chain)
}

// State belongs to one remote deployment. A zero cooldown deadline means
// closed. The epoch prevents late results from old attempts changing a
// later circuit state, including while a recovery probe is in flight.
type systemOneDecisionBreaker struct {
	mu         sync.Mutex
	epoch      uint64
	failures   int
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
	if b.probing || now.Before(b.retryAfter) {
		return systemOneBreakerAttempt{}, false
	}
	probe := !b.retryAfter.IsZero()
	b.probing = probe
	return systemOneBreakerAttempt{epoch: b.epoch, probe: probe}, true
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
		if ignored {
			return // allow another request to probe after caller cancellation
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
