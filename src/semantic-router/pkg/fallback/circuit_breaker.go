package fallback

import (
	"sync"
	"time"
)

// CircuitState represents the current state of a backend circuit breaker.
type CircuitState string

const (
	StateClosed   CircuitState = "closed"
	StateOpen     CircuitState = "open"
	StateHalfOpen CircuitState = "half_open"
)

// BackendCircuitBreaker tracks failure rates and implements backoff per backend target.
type BackendCircuitBreaker struct {
	mu       sync.RWMutex
	cfg      CircuitBreakerConfig
	backends map[string]*backendBreakerState
	nowFunc  func() time.Time
}

type backendBreakerState struct {
	state               CircuitState
	consecutiveFailures int
	lastFailure         time.Time
	lastProbeAt         time.Time
	halfOpenProbes      int
	// nextToken identifies an admitted attempt; probeTokens holds the attempts
	// admitted while half-open. A success may close the breaker only when its
	// token is still in probeTokens.
	nextToken   uint64
	probeTokens map[uint64]struct{}
}

// NewBackendCircuitBreaker creates a circuit breaker with the given configuration.
func NewBackendCircuitBreaker(cfg CircuitBreakerConfig) *BackendCircuitBreaker {
	return &BackendCircuitBreaker{
		cfg:      cfg,
		backends: make(map[string]*backendBreakerState),
		nowFunc:  time.Now,
	}
}

// Config returns a copy of the circuit breaker configuration.
func (cb *BackendCircuitBreaker) Config() CircuitBreakerConfig {
	if cb == nil {
		return CircuitBreakerConfig{}
	}
	cb.mu.RLock()
	defer cb.mu.RUnlock()
	return cb.cfg
}

// Allow reports whether an attempt is permitted against the specified backend.
// It discards the admission token; callers that record the outcome must use
// AllowToken and RecordSuccessToken so a late success cannot close a half-open
// breaker that is still waiting for its probe.
func (cb *BackendCircuitBreaker) Allow(backend string) bool {
	allowed, _ := cb.AllowToken(backend)
	return allowed
}

// AllowToken reports whether an attempt is permitted and returns a token that
// identifies the admitted attempt. The token is non-zero for a half-open probe;
// RecordSuccessToken closes the breaker only for such a token.
func (cb *BackendCircuitBreaker) AllowToken(backend string) (bool, uint64) {
	if backend == "" {
		return true, 0
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	state, exists := cb.backends[backend]
	if !exists {
		return true, 0
	}

	now := cb.nowFunc()
	switch state.state {
	case StateClosed:
		return true, 0
	case StateOpen:
		if now.Sub(state.lastFailure) >= cb.cfg.CooldownPeriod {
			state.state = StateHalfOpen
			state.probeTokens = nil
			return true, state.admitProbeLocked(now)
		}
		return false, 0
	case StateHalfOpen:
		// If cooldown has elapsed since the last probe without a recorded outcome,
		// allow a fresh probe to prevent permanent deadlock if a probe hangs or drops.
		if now.Sub(state.lastProbeAt) >= cb.cfg.CooldownPeriod {
			state.probeTokens = nil
			return true, state.admitProbeLocked(now)
		}
		if state.halfOpenProbes < cb.cfg.HalfOpenProbes {
			return true, state.admitProbeLocked(now)
		}
		return false, 0
	default:
		return true, 0
	}
}

// admitProbeLocked registers a half-open probe and returns its token.
func (s *backendBreakerState) admitProbeLocked(now time.Time) uint64 {
	if s.probeTokens == nil {
		s.probeTokens = make(map[uint64]struct{})
	}
	s.nextToken++
	s.probeTokens[s.nextToken] = struct{}{}
	s.halfOpenProbes = len(s.probeTokens)
	s.lastProbeAt = now
	return s.nextToken
}

// RecordSuccess records a success that carries no admission token or request
// start time. It resets a closed breaker but cannot close an open or half-open
// one: it cannot prove that the success belongs to a probe rather than to an
// attempt admitted before the breaker opened.
func (cb *BackendCircuitBreaker) RecordSuccess(backend string) {
	cb.RecordSuccessAt(backend, time.Time{})
}

// RecordSuccessAt records a success for a request that started at startedAt.
// An open breaker closes only when the request began after the breaker opened
// and after its cool-down; a late success from an attempt admitted while the
// breaker was closed began earlier and is ignored.
func (cb *BackendCircuitBreaker) RecordSuccessAt(backend string, startedAt time.Time) {
	cb.recordSuccess(backend, 0, startedAt)
}

// RecordSuccessToken records a success for an attempt admitted by AllowToken.
// A half-open breaker closes only when the token belongs to one of its current
// probes, so a late success cannot close a breaker whose probe is still
// pending.
func (cb *BackendCircuitBreaker) RecordSuccessToken(backend string, token uint64) {
	cb.recordSuccess(backend, token, time.Time{})
}

func (cb *BackendCircuitBreaker) recordSuccess(backend string, token uint64, startedAt time.Time) {
	if backend == "" {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	state, exists := cb.backends[backend]
	if !exists {
		return
	}
	switch state.state {
	case StateOpen:
		// A token cannot be outstanding while the breaker is open. Without one,
		// only a request that started after the breaker opened and after the
		// cool-down is a recovery probe.
		if token != 0 || startedAt.IsZero() ||
			startedAt.Sub(state.lastFailure) < cb.cfg.CooldownPeriod {
			return
		}
	case StateHalfOpen:
		if token == 0 {
			return
		}
		if _, ok := state.probeTokens[token]; !ok {
			return
		}
	}
	state.consecutiveFailures = 0
	state.state = StateClosed
	state.halfOpenProbes = 0
	state.lastProbeAt = time.Time{}
	state.probeTokens = nil
}

// RecordFailure increments failure counters and opens the circuit breaker when thresholds are met.
func (cb *BackendCircuitBreaker) RecordFailure(backend string) {
	if backend == "" {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	state, exists := cb.backends[backend]
	if !exists {
		state = &backendBreakerState{state: StateClosed}
		cb.backends[backend] = state
	}

	state.consecutiveFailures++
	state.lastFailure = cb.nowFunc()
	state.lastProbeAt = time.Time{}

	if state.consecutiveFailures >= cb.cfg.ConsecutiveFailures {
		state.state = StateOpen
		state.halfOpenProbes = 0
		state.probeTokens = nil
	}
}

// GetState returns the current circuit state for a backend (defaults to StateClosed).
func (cb *BackendCircuitBreaker) GetState(backend string) CircuitState {
	cb.mu.RLock()
	defer cb.mu.RUnlock()

	if state, ok := cb.backends[backend]; ok {
		return state.state
	}
	return StateClosed
}

// Reset clears all tracked backend states.
func (cb *BackendCircuitBreaker) Reset() {
	cb.mu.Lock()
	defer cb.mu.Unlock()
	cb.backends = make(map[string]*backendBreakerState)
}
