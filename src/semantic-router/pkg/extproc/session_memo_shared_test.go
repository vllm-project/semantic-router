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

// A memo whose entry changes as its session goes on reads the later of a
// Router's own copy and the shared store's. The store's wins a tie and
// replaces an earlier copy here, so reading never keeps a stale copy alive;
// a copy here that is later than the store's, as when a write to the store
// failed, is read and kept. Without a shared store a Router reads its own.
func TestAChangingMemoReadsItsLatestCopy(t *testing.T) {
	publishSharedMemoStore(t)
	// Values order by their first two characters.
	later := func(value, than string) bool { return value[:2] > than[:2] }
	key := sessionMemoKey{scope: "session-a", id: "memory"}
	now := time.Now()
	a := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	a.put(key, "v1", "", time.Minute, now)
	b.put(key, "v2", "", time.Minute, now)

	at := now.Add(50 * time.Second)
	entry, ok := a.getLatest(key, time.Minute, at, later)
	require.True(t, ok)
	require.Equal(t, "v2", entry.value)
	local, ok := a.peekLocal(key, at)
	require.True(t, ok)
	require.Equal(t, "v2", local.value, "B's later copy replaced A's")
	require.Equal(t, at.Add(time.Minute), local.expires)

	at = at.Add(time.Second)
	a.putLocal(key, "v3", "", time.Minute, now)
	entry, ok = a.getLatest(key, time.Minute, at, later)
	require.True(t, ok)
	require.Equal(t, "v3", entry.value, "A's own copy is later than the store's")
	local, _ = a.peekLocal(key, at)
	require.Equal(t, at.Add(time.Minute), local.expires, "and is kept")

	b.put(key, "v3 from b", "", time.Minute, now)
	entry, ok = a.getLatest(key, time.Minute, at, later)
	require.True(t, ok)
	require.Equal(t, "v3 from b", entry.value, "a tie goes to the store's copy")

	sessiontelemetry.SetRouterSessionStateStore(nil)
	entry, ok = b.getLatest(key, time.Minute, at, later)
	require.True(t, ok)
	require.Equal(t, "v3 from b", entry.value)
	_, ok = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes).getLatest(key, time.Minute, at, later)
	require.False(t, ok)
}
