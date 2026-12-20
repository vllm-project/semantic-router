package extproc

import (
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func publishSharedMemoStore(t *testing.T) *miniredis.Miniredis {
	t.Helper()
	server := miniredis.RunT(t)
	store, err := sessiontelemetry.NewRedisRouterSessionStateStoreWithClient(redis.NewClient(&redis.Options{Addr: server.Addr()}),
		sessiontelemetry.RedisRouterSessionStoreConfig{Timeout: time.Second})
	require.NoError(t, err)
	sessiontelemetry.SetRouterSessionStateStore(store)
	t.Cleanup(func() { sessiontelemetry.SetRouterSessionStateStore(nil) })
	return server
}

// With a shared state store, what one Router remembers of a session's replies
// is there for the Router that serves the session's next request: the
// provider id behind a short tool-call id, the model that signed reasoning, a
// held turn's failover and a prompt_cache_key's model.
func TestAnotherRouterReadsTheSessionMemos(t *testing.T) {
	publishSharedMemoStore(t)
	now := time.Now()
	for _, name := range []string{"tool-call-ids", "reasoning-signers", "held-failovers", "prompt-cache-models"} {
		t.Run(name, func(t *testing.T) {
			key := sessionMemoKey{scope: "session-a", id: "call_short"}
			first := newSessionMemo(name, sessionMemoLimit, sessionMemoBytes)
			first.put(key, "call_long_with_provider_state", "model-a", time.Minute, now)

			// Another Router: nothing of the session in its own memory.
			other := newSessionMemo(name, sessionMemoLimit, sessionMemoBytes)
			entry, ok := other.get(key, time.Minute, now)
			require.True(t, ok)
			require.Equal(t, "call_long_with_provider_state", entry.value)
			require.Equal(t, "model-a", entry.model)
			// It keeps the entry in its own memory too.
			local, ok := other.getLocal(key, time.Minute, now)
			require.True(t, ok)
			require.Equal(t, "call_long_with_provider_state", local.value)

			// A drop on either Router forgets it on both.
			other.drop(key)
			third := newSessionMemo(name, sessionMemoLimit, sessionMemoBytes)
			_, ok = third.get(key, time.Minute, now)
			require.False(t, ok)
		})
	}
}

// Memos with the same key in different memos, or in different sessions, are
// kept apart.
func TestSessionMemosAreKeptApartByNameAndSession(t *testing.T) {
	publishSharedMemoStore(t)
	now := time.Now()
	newSessionMemo("tool-call-ids", 16, sessionMemoBytes).put(sessionMemoKey{scope: "a", id: "x"}, "from-a", "", time.Minute, now)
	_, ok := newSessionMemo("reasoning-signers", 16, sessionMemoBytes).get(sessionMemoKey{scope: "a", id: "x"}, time.Minute, now)
	require.False(t, ok)
	_, ok = newSessionMemo("tool-call-ids", 16, sessionMemoBytes).get(sessionMemoKey{scope: "b", id: "x"}, time.Minute, now)
	require.False(t, ok)
}
