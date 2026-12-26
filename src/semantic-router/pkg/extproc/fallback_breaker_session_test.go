package extproc

import (
	"context"
	"errors"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// One session id sent by two authenticated users is two sessions to the
// circuit breaker: neither user's outcomes touch the other's backoff, and both
// users' failures together open the breaker.
func TestTheCircuitBreakerKeepsUsersWithOneSessionIDApart(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.CircuitBreaker = fallback.CircuitBreakerConfig{
		ConsecutiveFailures: 2, MinDistinctSessions: 2, CooldownPeriod: time.Hour, HalfOpenProbes: 1,
	}
	router, _ := setupFallbackTestRouter(t, policy)
	breaker := router.FallbackOrchestrator.CircuitBreaker()
	request := func(user string) *RequestContext {
		ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
		ctx.SessionID = "one-id"
		ctx.Headers = map[string]string{headers.AuthzUserID: user}
		return ctx
	}
	// send fails user's request on its routed model, and reports whether the
	// candidate, which would answer with status, was tried.
	send := func(user string, status int) (tried bool) {
		router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
			tried = true
			if status != http.StatusOK {
				return nil, status, errors.New("unavailable")
			}
			return []byte(`{"id":"1","object":"chat.completion","created":1,"model":"model-fallback-1","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`), status, nil
		}
		ctx := request(user)
		ctx.UpstreamStatusCode = http.StatusServiceUnavailable
		router.maybeExecuteFallback([]byte("unavailable"), true, ctx)
		require.Equal(t, "one-id", ctx.FallbackRecord.SessionID, "the record keeps the client's session id")
		return tried
	}
	primaryAllows := func(user string) bool {
		return breaker.AllowSession("backend-primary", breakerSessionKey(request(user)))
	}

	for _, status := range []int{503, 200, 503, 503} {
		require.True(t, send("alice", status), "alice's candidate was skipped before it failed her twice in a row")
	}
	require.False(t, send("alice", 200), "alice's candidate was tried after it failed her twice in a row")
	require.Equal(t, fallback.StateClosed, breaker.GetState("backend-primary"), "one user's session opened the breaker")

	router.recordPrimarySuccess(request("bob"))
	require.False(t, primaryAllows("alice"), "bob's success ended alice's backoff")
	router.recordPrimarySuccess(request("alice"))
	require.True(t, primaryAllows("alice"), "alice's own success didn't end her backoff")

	require.True(t, send("bob", 200), "alice's failures took bob's candidate")
	send("alice", 200)
	require.Equal(t, fallback.StateOpen, breaker.GetState("backend-primary"), "two users' failures counted as one session's")
}
