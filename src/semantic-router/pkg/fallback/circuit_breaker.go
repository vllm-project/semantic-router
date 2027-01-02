package fallback

import (
	"math"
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
	// nextToken identifies an admitted attempt; probeTokens holds the attempts
	// admitted while half-open. A success may close the breaker only when its
	// token is still in probeTokens.
	nextToken   uint64
	probeTokens map[uint64]struct{}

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
// It discards the admission token; callers that record the outcome must use
// AllowToken and RecordSuccessToken so a late success cannot close a half-open
// breaker that is still waiting for its probe.
func (cb *BackendCircuitBreaker) Allow(backend string) bool {
	return cb.AllowSession(backend, "")
}

// AllowSession reports whether session may try backend: the backend's breaker
// lets it through, and the session isn't backed off from it on its own.
func (cb *BackendCircuitBreaker) AllowSession(backend, session string) bool {
	allowed, _ := cb.allow(backend, session)
	return allowed
}

// AllowToken reports whether an attempt is permitted and returns a token that
// identifies the admitted attempt. The token is non-zero for a half-open probe;
// RecordSuccessToken closes the breaker only for such a token.
func (cb *BackendCircuitBreaker) AllowToken(backend string) (bool, uint64) {
	return cb.allow(backend, "")
}

// AllowSessionToken reports whether session may try backend and returns the
// admission token of the attempt, so its outcome can be told apart from a late
// success admitted before the breaker opened.
func (cb *BackendCircuitBreaker) AllowSessionToken(backend, session string) (bool, uint64) {
	return cb.allow(backend, session)
}

func (cb *BackendCircuitBreaker) allow(backend, session string) (bool, uint64) {
	if backend == "" {
		return true, 0
	}
	cb.mu.Lock()
	defer cb.mu.Unlock()

	now := cb.nowFunc()
	if session != "" && cb.sessionScoped() {
		if backoff, ok := cb.sessions[sessionBackoffKey{backend, session}]; ok &&
			backoff.consecutiveFailures >= cb.cfg.ConsecutiveFailures && now.Sub(backoff.lastFailure) < cb.cfg.CooldownPeriod {
			return false, 0
		}
	}

	state, exists := cb.backends[backend]
	if !exists {
		return true, 0
	}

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

// ReleaseToken takes back the half-open probe that token admitted when its
// attempt never reached backend, so the next caller may be the probe instead of
// waiting for this one's outcome. Without another probe the breaker is open
// again, its cool-down over.
func (cb *BackendCircuitBreaker) ReleaseToken(backend string, token uint64) {
	cb.mu.Lock()
	defer cb.mu.Unlock()

	state, exists := cb.backends[backend]
	if !exists {
		return
	}
	if _, pending := state.probeTokens[token]; !pending {
		return
	}
	delete(state.probeTokens, token)
	state.halfOpenProbes = len(state.probeTokens)
	if state.halfOpenProbes == 0 {
		state.state = StateOpen
	}
}

// RecordSuccess records a success that carries no admission token or request
// start time. It resets a closed breaker but cannot close an open or half-open
// one: it cannot prove that the success belongs to a probe rather than to an
// attempt admitted before the breaker opened.
func (cb *BackendCircuitBreaker) RecordSuccess(backend string) {
	cb.RecordSessionSuccess(backend, "")
}

// RecordSessionSuccess records a success for session and ends its own backoff
// from backend. It carries no admission token or request start time, so it
// cannot close an open or half-open breaker.
func (cb *BackendCircuitBreaker) RecordSessionSuccess(backend, session string) {
	cb.recordSuccess(backend, session, 0, time.Time{})
}

// RecordSuccessAt records a success for a request that started at startedAt.
// An open breaker closes only when the request began after the breaker opened
// and after its cool-down; a late success from an attempt admitted while the
// breaker was closed began earlier and is ignored.
func (cb *BackendCircuitBreaker) RecordSuccessAt(backend string, startedAt time.Time) {
	cb.recordSuccess(backend, "", 0, startedAt)
}

// RecordSuccessToken records a success for an attempt admitted by AllowToken.
// A half-open breaker closes only when the token belongs to one of its current
// probes, so a late success cannot close a breaker whose probe is still
// pending.
func (cb *BackendCircuitBreaker) RecordSuccessToken(backend string, token uint64) {
	cb.recordSuccess(backend, "", token, time.Time{})
}

// RecordSessionSuccessToken records a success for an attempt admitted by
// AllowSessionToken and ends session's own backoff from backend.
func (cb *BackendCircuitBreaker) RecordSessionSuccessToken(backend, session string, token uint64) {
	cb.recordSuccess(backend, session, token, time.Time{})
}

// RecordSessionSuccessAt records a success for session on a request that
// started at startedAt. It ends session's own backoff and closes an open
// breaker only when the request began after it opened and after the cool-down.
func (cb *BackendCircuitBreaker) RecordSessionSuccessAt(backend, session string, startedAt time.Time) {
	cb.recordSuccess(backend, session, 0, startedAt)
}

// countedToken is the token of an answer the breaker counted before, whose
// success changes nothing again.
const countedToken = math.MaxUint64

func (cb *BackendCircuitBreaker) recordSuccess(backend, session string, token uint64, startedAt time.Time) {
	if backend == "" || token == countedToken {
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
	state.sources, state.anonymous = nil, 0
	state.state = StateClosed
	state.halfOpenProbes = 0
	state.lastProbeAt = time.Time{}
	state.probeTokens = nil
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
		state.probeTokens = nil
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
