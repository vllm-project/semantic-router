package fallback

import (
	"fmt"
	"testing"
	"time"
)

func sessionScopedBreaker() (*BackendCircuitBreaker, *time.Time) {
	cb := NewBackendCircuitBreaker(CircuitBreakerConfig{
		ConsecutiveFailures: 3,
		CooldownPeriod:      30 * time.Second,
		HalfOpenProbes:      1,
		MinDistinctSessions: 2,
	})
	now := time.Date(2026, 12, 12, 12, 0, 0, 0, time.UTC)
	cb.nowFunc = func() time.Time { return now }
	return cb, &now
}

// One session retrying a request its backend can't serve backs off by itself;
// the backend stays open to every other session.
func TestOneSessionsFailuresBackItOffAlone(t *testing.T) {
	cb, now := sessionScopedBreaker()
	for range 5 {
		cb.RecordSessionFailure("anthropic", "retrying")
	}
	if cb.GetState("anthropic") != StateClosed {
		t.Fatalf("one session's failures opened the shared breaker: %s", cb.GetState("anthropic"))
	}
	if cb.AllowSession("anthropic", "retrying") {
		t.Fatal("the failing session was not backed off")
	}
	if !cb.AllowSession("anthropic", "other") || !cb.Allow("anthropic") {
		t.Fatal("another session was refused a backend only one session failed on")
	}

	*now = now.Add(30 * time.Second)
	if !cb.AllowSession("anthropic", "retrying") {
		t.Fatal("the session's backoff outlasted the cool-down")
	}
}

func TestFailuresFromTwoSessionsOpenTheBreaker(t *testing.T) {
	cb, _ := sessionScopedBreaker()
	cb.RecordSessionFailure("anthropic", "a")
	cb.RecordSessionFailure("anthropic", "a")
	cb.RecordSessionFailure("anthropic", "b")
	if cb.GetState("anthropic") != StateOpen {
		t.Fatalf("a streak from two sessions left the breaker %s", cb.GetState("anthropic"))
	}
	if cb.AllowSession("anthropic", "c") {
		t.Fatal("an open breaker let a third session through")
	}
}

// A request without a session is a source of its own.
func TestFailuresWithoutASessionCountAsDistinct(t *testing.T) {
	cb, _ := sessionScopedBreaker()
	cb.RecordSessionFailure("anthropic", "a")
	cb.RecordSessionFailure("anthropic", "a")
	cb.RecordSessionFailure("anthropic", "")
	if cb.GetState("anthropic") != StateOpen {
		t.Fatalf("a session and an anonymous request left the breaker %s", cb.GetState("anthropic"))
	}
}

func TestSessionSuccessEndsItsBackoff(t *testing.T) {
	cb, _ := sessionScopedBreaker()
	for range 3 {
		cb.RecordSessionFailure("anthropic", "a")
	}
	cb.RecordSessionSuccess("anthropic", "a")
	if !cb.AllowSession("anthropic", "a") {
		t.Fatal("a success did not end the session's backoff")
	}
	cb.RecordSessionFailure("anthropic", "b")
	cb.RecordSessionFailure("anthropic", "b")
	if cb.GetState("anthropic") != StateClosed {
		t.Fatal("a success did not clear the backend's streak")
	}
}

func TestSessionBackoffsStayBounded(t *testing.T) {
	cb, _ := sessionScopedBreaker()
	for i := range maxSessionBackoffs + 10 {
		cb.RecordSessionFailure(fmt.Sprintf("backend-%d", i), "s")
	}
	if len(cb.sessions) > maxSessionBackoffs {
		t.Fatalf("%d session backoffs kept, bound %d", len(cb.sessions), maxSessionBackoffs)
	}
}

// By default one session repeating a request every candidate refuses backs off
// that session alone, so it cannot take the backend away from the others.
func TestTheDefaultBreakerBacksOffOneSessionAlone(t *testing.T) {
	cb := NewBackendCircuitBreaker(FallbackPolicy{}.WithDefaults().CircuitBreaker)
	for range 3 {
		cb.RecordSessionFailure("anthropic", "one")
	}
	if cb.GetState("anthropic") != StateClosed || !cb.AllowSession("anthropic", "other") {
		t.Fatal("one session's failures opened the default breaker for every session")
	}
	if cb.AllowSession("anthropic", "one") {
		t.Fatal("the default breaker did not back off the failing session")
	}
}

// min_distinct_sessions 1 keeps one breaker shared by every failure.
func TestOneDistinctSessionKeepsTheBreakerShared(t *testing.T) {
	cb := NewBackendCircuitBreaker(FallbackPolicy{CircuitBreaker: CircuitBreakerConfig{MinDistinctSessions: 1}}.WithDefaults().CircuitBreaker)
	for range 3 {
		cb.RecordSessionFailure("anthropic", "one")
	}
	if cb.GetState("anthropic") != StateOpen || cb.AllowSession("anthropic", "other") {
		t.Fatal("min_distinct_sessions 1 no longer opens the breaker on one session's failures")
	}
}
