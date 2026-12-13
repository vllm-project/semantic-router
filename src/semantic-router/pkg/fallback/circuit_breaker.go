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

// maxSessionBackoffs bounds the sessions backed off on their own at once.
const maxSessionBackoffs = 4096

// BackendCircuitBreaker tracks failure rates and implements backoff per backend target.
type BackendCircuitBreaker struct {
	mu       sync.RWMutex
	cfg      CircuitBreakerConfig
	backends map[string]*backendBreakerState
	sessions map[sessionBackoffKey]*sessionBackoff
	nowFunc  func() time.Time
}

type backendBreakerState struct {
	state               CircuitState
	consecutiveFailures int
	lastFailure         time.Time
	lastProbeAt         time.Time
	halfOpenProbes      int
	// sources are the sessions behind the current streak, kept up to
	// MinDistinctSessions; anonymous counts its failures without a session.
	sources   map[string]struct{}
	anonymous int
}

type sessionBackoffKey struct{ backend, session string }

type sessionBackoff struct {
	consecutiveFailures int
	lastFailure         time.Time
}

// NewBackendCircuitBreaker creates a circuit breaker with the given configuration.
func NewBackendCircuitBreaker(cfg CircuitBreakerConfig) *BackendCircuitBreaker {
	return &BackendCircuitBreaker{
		cfg:      cfg,
		backends: make(map[string]*backendBreakerState),
		sessions: make(map[sessionBackoffKey]*sessionBackoff),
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

// sessionScoped reports whether failures are told apart by session.
func (cb *BackendCircuitBreaker) sessionScoped() bool {
	return cb.cfg.MinDistinctSessions > 1
}

// Allow reports whether an attempt is permitted against the specified backend.
func (cb *BackendCircuitBreaker) Allow(backend string) bool {
	return cb.AllowSession(backend, "")
}

// AllowSession reports whether session may try backend: the backend's breaker
// lets it through, and the session isn't backed off from it on its own.
func (cb *BackendCircuitBreaker) AllowSession(backend, session string) bool {
	if backend == "" {
		return true
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	now := cb.nowFunc()
	if session != "" && cb.sessionScoped() {
		if backoff, ok := cb.sessions[sessionBackoffKey{backend, session}]; ok &&
			backoff.consecutiveFailures >= cb.cfg.ConsecutiveFailures && now.Sub(backoff.lastFailure) < cb.cfg.CooldownPeriod {
			return false
		}
	}

	state, exists := cb.backends[backend]
	if !exists {
		return true
	}

	switch state.state {
	case StateClosed:
		return true
	case StateOpen:
		if now.Sub(state.lastFailure) >= cb.cfg.CooldownPeriod {
			state.state = StateHalfOpen
			state.halfOpenProbes = 1
			state.lastProbeAt = now
			return true
		}
		return false
	case StateHalfOpen:
		// If cooldown has elapsed since the last probe without a recorded outcome,
		// allow a fresh probe to prevent permanent deadlock if a probe hangs or drops.
		if now.Sub(state.lastProbeAt) >= cb.cfg.CooldownPeriod {
			state.halfOpenProbes = 1
			state.lastProbeAt = now
			return true
		}
		if state.halfOpenProbes < cb.cfg.HalfOpenProbes {
			state.halfOpenProbes++
			state.lastProbeAt = now
			return true
		}
		return false
	default:
		return true
	}
}

// RecordSuccess clears consecutive failure counters and restores a backend to closed state.
func (cb *BackendCircuitBreaker) RecordSuccess(backend string) {
	cb.RecordSessionSuccess(backend, "")
}

// RecordSessionSuccess restores backend to closed and ends session's own
// backoff from it.
func (cb *BackendCircuitBreaker) RecordSessionSuccess(backend, session string) {
	if backend == "" {
		return
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	if session != "" {
		delete(cb.sessions, sessionBackoffKey{backend, session})
	}
	state, exists := cb.backends[backend]
	if !exists {
		return
	}
	state.consecutiveFailures = 0
	state.sources, state.anonymous = nil, 0
	state.state = StateClosed
	state.halfOpenProbes = 0
	state.lastProbeAt = time.Time{}
}

// RecordFailure increments failure counters and opens the circuit breaker when thresholds are met.
func (cb *BackendCircuitBreaker) RecordFailure(backend string) {
	cb.RecordSessionFailure(backend, "")
}

// RecordSessionFailure counts a failure session had on backend. The backend's
// breaker opens after ConsecutiveFailures in a row from at least
// MinDistinctSessions sessions; a session that reaches ConsecutiveFailures
// sooner is backed off from the backend by itself.
func (cb *BackendCircuitBreaker) RecordSessionFailure(backend, session string) {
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

	now := cb.nowFunc()
	state.consecutiveFailures++
	state.lastFailure = now
	state.lastProbeAt = time.Time{}
	if session == "" {
		state.anonymous++
	} else if len(state.sources) < cb.cfg.MinDistinctSessions {
		if state.sources == nil {
			state.sources = make(map[string]struct{})
		}
		state.sources[session] = struct{}{}
	}

	if state.consecutiveFailures >= cb.cfg.ConsecutiveFailures &&
		(!cb.sessionScoped() || len(state.sources)+state.anonymous >= cb.cfg.MinDistinctSessions) {
		state.state = StateOpen
		state.halfOpenProbes = 0
	}
	if session != "" && cb.sessionScoped() {
		cb.recordSessionBackoff(sessionBackoffKey{backend, session}, now)
	}
}

func (cb *BackendCircuitBreaker) recordSessionBackoff(key sessionBackoffKey, now time.Time) {
	backoff, ok := cb.sessions[key]
	if !ok {
		if len(cb.sessions) >= maxSessionBackoffs {
			cb.evictSessionBackoff(now)
		}
		backoff = &sessionBackoff{}
		cb.sessions[key] = backoff
	}
	backoff.consecutiveFailures++
	backoff.lastFailure = now
}

// evictSessionBackoff drops every expired backoff, or the oldest one when
// none has expired.
func (cb *BackendCircuitBreaker) evictSessionBackoff(now time.Time) {
	var oldest sessionBackoffKey
	var oldestAt time.Time
	for key, backoff := range cb.sessions {
		if now.Sub(backoff.lastFailure) >= cb.cfg.CooldownPeriod {
			delete(cb.sessions, key)
			continue
		}
		if oldestAt.IsZero() || backoff.lastFailure.Before(oldestAt) {
			oldest, oldestAt = key, backoff.lastFailure
		}
	}
	if len(cb.sessions) >= maxSessionBackoffs {
		delete(cb.sessions, oldest)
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
	cb.sessions = make(map[sessionBackoffKey]*sessionBackoff)
}
