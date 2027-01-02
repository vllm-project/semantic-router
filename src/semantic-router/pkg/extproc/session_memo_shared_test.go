package extproc

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func publishSharedMemoStore(t *testing.T, hooks ...redis.Hook) *miniredis.Miniredis {
	t.Helper()
	server := miniredis.RunT(t)
	client := redis.NewClient(&redis.Options{Addr: server.Addr()})
	for _, hook := range hooks {
		client.AddHook(hook)
	}
	store, err := sessiontelemetry.NewRedisRouterSessionStateStoreWithClient(client, sessiontelemetry.RedisRouterSessionStoreConfig{Timeout: time.Second})
	require.NoError(t, err)
	sessiontelemetry.SetRouterSessionStateStore(store)
	t.Cleanup(func() { sessiontelemetry.SetRouterSessionStateStore(nil) })
	return server
}

// A loop goes on when the shared store goes down, and does not wait for it at
// every call a turn makes.
func TestALoopDoesNotWaitForAStoreThatIsDown(t *testing.T) {
	for _, tc := range loopMoves {
		t.Run(tc.name, func(t *testing.T) {
			server := miniredis.RunT(t)
			store, err := sessiontelemetry.NewRedisRouterSessionStateStore(sessiontelemetry.RedisRouterSessionStoreConfig{Address: server.Addr()})
			require.NoError(t, err)
			sessiontelemetry.SetRouterSessionStateStore(store)
			t.Cleanup(func() { sessiontelemetry.SetRouterSessionStateStore(nil) })
			agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to))
			agent.secondLoop(t, tc.from)
			server.Close()
			logs, started := observeRouterEvents(t), time.Now()
			for range 5 {
				requireHeld(t, agent.toolTurn(t, "package b"), tc.from)
			}
			require.Less(t, time.Since(started), time.Second, "five turns waited for the store")
			require.Equal(t, 1, logs.FilterMessage("session_state_store_rests").Len())
			failed := logs.Filter(func(entry observer.LoggedEntry) bool { return strings.HasSuffix(entry.Message, "_failed") })
			require.LessOrEqual(t, failed.Len(), 3, "the calls that the store was spared are not told one by one")
		})
	}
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

// A memo whose entry another Router may change or drop reads the store's
// entry whenever a store answers: a change on one Router is read on another,
// and a drop on one forgets the other's copy too, so no Router acts on a note
// the session is done with. Without a store's answer a Router reads its own.
func TestAMemoAnotherRouterChangesReadsTheStoresEntry(t *testing.T) {
	publishSharedMemoStore(t)
	key := sessionMemoKey{scope: "session-a", id: heldFailoverID}
	now := time.Now()
	a := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	a.put(key, "noted on a", "model-a", time.Minute, now)

	b.put(key, "moved on b", "model-b", time.Minute, now)
	entry, ok := a.getStored(key, time.Minute, now)
	require.True(t, ok)
	require.Equal(t, "moved on b", entry.value)
	require.Equal(t, "model-b", entry.model)

	b.drop(key)
	_, ok = a.getStored(key, time.Minute, now)
	require.False(t, ok, "B's drop is A's too")
	_, ok = a.peekLocal(key, now)
	require.False(t, ok, "A no longer keeps a copy")

	a.putLocal(key, "only on a", "model-a", time.Minute, now)
	sessiontelemetry.SetRouterSessionStateStore(nil)
	entry, ok = a.getStored(key, time.Minute, now)
	require.True(t, ok)
	require.Equal(t, "only on a", entry.value)
}

// A held turn's failover note goes at the next instruction on whichever
// Router serves it: the Router that noted it no longer reads it.
func TestAFailoverNoteDroppedOnAnotherRouterIsGone(t *testing.T) {
	publishSharedMemoStore(t)
	saved := routerHeldFailovers
	t.Cleanup(func() { routerHeldFailovers = saved })
	key, ttl, now := heldFailoverKey("owner-a"), time.Minute, time.Now()
	a := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)

	routerHeldFailovers = a
	a.put(key, `{"user":"u","decision_turn":3,"held":{"model":"top"},"served":"fallback"}`, "top", ttl, now)
	routerHeldFailovers = b
	noted, ok := readHeldFailover(key, ttl, now)
	require.True(t, ok)
	require.Equal(t, "fallback", noted.Served)
	b.drop(key)

	routerHeldFailovers = a
	_, ok = readHeldFailover(key, ttl, now)
	require.False(t, ok, "the note B dropped is gone on A")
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

// A session served by one Router for longer than a memo's ttl keeps the shared
// store's copy as well as that Router's own, so the Router that serves it next
// still knows what the first remembered. Reasoning another model signed would
// otherwise be left out of a request by one Router and sent by the next, and
// each change of Router would have the provider write the conversation again.
func TestARouterThatReadsItsOwnMemoKeepsTheSharedCopy(t *testing.T) {
	server := publishSharedMemoStore(t)
	const ttl = 30 * time.Minute
	key, now := sessionMemoKey{scope: "session-a", id: "signature"}, time.Now()
	a := newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)
	a.put(key, "", "model-a", ttl, now)
	require.Len(t, server.Keys(), 1)
	shared := server.Keys()[0]

	for range 12 { // two hours on Router A, a request every ten minutes
		server.FastForward(10 * time.Minute)
		now = now.Add(10 * time.Minute)
		_, ok := a.get(key, ttl, now)
		require.True(t, ok)
		require.Eventually(t, func() bool { return server.TTL(shared) > 10*time.Minute }, time.Second, time.Millisecond,
			"the store's copy outlives the time to the session's next request")
	}

	entry, ok := newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes).get(key, ttl, now)
	require.True(t, ok, "Router B knows the entry")
	require.Equal(t, "model-a", entry.model)
}

// Keeping the shared copy alive writes it back when the store lost it, and
// never puts a Router's earlier value over the one another Router stored.
func TestKeepingTheSharedCopyLeavesALaterValue(t *testing.T) {
	server := publishSharedMemoStore(t)
	const ttl = 30 * time.Minute
	key, now := sessionMemoKey{scope: "session-a", id: "start"}, time.Now()
	a := newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)
	a.put(key, "earlier", "", ttl, now)
	b.put(key, "later", "", ttl, now)
	shared := server.Keys()[0]

	server.FastForward(20 * time.Minute)
	now = now.Add(20 * time.Minute)
	_, ok := a.get(key, ttl, now)
	require.True(t, ok)
	require.Eventually(t, func() bool { return server.TTL(shared) == ttl }, time.Second, time.Millisecond)
	entry, ok := newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes).get(key, ttl, now)
	require.True(t, ok)
	require.Equal(t, "later", entry.value)

	server.FlushAll()
	_, ok = a.get(key, ttl, now.Add(20*time.Minute))
	require.True(t, ok)
	require.Eventually(t, func() bool { return server.Exists(shared) }, time.Second, time.Millisecond)
}

// renewalStore is a shared store that counts the renewals it is asked for and
// fails every write while it is down. While it is silent it takes a write, but
// its answer is lost.
type renewalStore struct {
	sessiontelemetry.RouterSessionStateStore
	sessiontelemetry.RouterSessionMemoStore
	down, silent atomic.Bool
	asked        atomic.Int64
	beforeKeep   func()
}

func (store *renewalStore) KeepMemo(name, key string, value []byte, since time.Time, ttl time.Duration) error {
	store.asked.Add(1)
	if store.down.Load() {
		return errors.New("the store is down")
	}
	if store.beforeKeep != nil {
		store.beforeKeep()
	}
	return store.RouterSessionMemoStore.(interface {
		KeepMemo(name, key string, value []byte, since time.Time, ttl time.Duration) error
	}).KeepMemo(name, key, value, since, ttl)
}

func (store *renewalStore) PutMemo(name, key string, value []byte, ttl time.Duration) error {
	if store.down.Load() {
		return errors.New("the store is down")
	}
	err := store.RouterSessionMemoStore.PutMemo(name, key, value, ttl)
	if store.silent.Load() {
		return errors.New("no answer in time")
	}
	return err
}

func publishRenewalStore(t *testing.T) (*miniredis.Miniredis, *renewalStore) {
	t.Helper()
	server := miniredis.RunT(t)
	redisStore, err := sessiontelemetry.NewRedisRouterSessionStateStoreWithClient(redis.NewClient(&redis.Options{Addr: server.Addr()}),
		sessiontelemetry.RedisRouterSessionStoreConfig{Timeout: time.Second})
	require.NoError(t, err)
	store := &renewalStore{RouterSessionStateStore: redisStore, RouterSessionMemoStore: redisStore.(sessiontelemetry.RouterSessionMemoStore)}
	sessiontelemetry.SetRouterSessionStateStore(store)
	t.Cleanup(func() { sessiontelemetry.SetRouterSessionStateStore(nil) })
	return server, store
}

// A renewal the shared store failed is not one it took: the Router asks again
// on a later read, while the store's copy still lives, so an outage shorter
// than that costs the next Router nothing. It does not ask at every read, and
// a value another Router stored since stays.
func TestARenewalTheStoreFailedIsAskedForAgain(t *testing.T) {
	const ttl = 30 * time.Minute
	for name, test := range map[string]struct {
		down   bool   // the store, when Router A's first renewal reaches it
		stored string // by Router B after that
		asked  int64  // renewals in all
		want   string // what the next Router reads
	}{
		"a healthy store":                   {asked: 1, want: "from a"},
		"a store that was down once":        {down: true, asked: 2, want: "from a"},
		"a later value from another Router": {down: true, stored: "from b", asked: 2, want: "from b"},
	} {
		t.Run(name, func(t *testing.T) {
			server, store := publishRenewalStore(t)
			key, now := sessionMemoKey{scope: "session-a", id: "start"}, time.Now()
			a := newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)
			a.put(key, "from a", "", ttl, now)
			readOnA := func(after time.Duration) {
				server.FastForward(after)
				now = now.Add(after)
				_, ok := a.get(key, ttl, now)
				require.True(t, ok)
				require.Eventually(t, func() bool {
					a.mu.Lock()
					defer a.mu.Unlock()
					return !a.keeping
				}, time.Second, time.Millisecond)
			}

			store.down.Store(test.down)
			readOnA(16 * time.Minute)
			readOnA(time.Minute)
			require.EqualValues(t, 1, store.asked.Load(), "not at every read")

			store.down.Store(false)
			if test.stored != "" {
				newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes).put(key, test.stored, "", ttl, now)
			}
			readOnA(12 * time.Minute)
			require.Equal(t, test.asked, store.asked.Load())

			// Two minutes later the first copy would have run out.
			server.FastForward(2 * time.Minute)
			entry, ok := newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes).get(key, ttl, now.Add(2*time.Minute))
			require.True(t, ok, "the next Router knows the entry")
			require.Equal(t, test.want, entry.value)
		})
	}
}

// An entry whose first write the shared store failed reaches it on a later
// read, well before half its ttl has passed, so the next Router knows it.
func TestAWriteTheStoreFailedIsMadeUpFor(t *testing.T) {
	server, store := publishRenewalStore(t)
	const ttl = sessionMemoMinTTL
	key, now := sessionMemoKey{scope: "session-a", id: "call_short"}, time.Now()
	a := newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)
	store.down.Store(true)
	a.put(key, "provider id", "model-a", ttl, now)
	require.Empty(t, server.Keys())

	store.down.Store(false)
	now = now.Add(sessionMemoRewrite)
	_, ok := a.get(key, ttl, now)
	require.True(t, ok)
	require.Eventually(t, func() bool { return len(server.Keys()) == 1 }, time.Second, time.Millisecond)
	entry, ok := newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes).get(key, ttl, now)
	require.True(t, ok, "the next Router knows the entry")
	require.Equal(t, "provider id", entry.value)
}

// A note that is read from the store, such as a failover's, is not taken for
// dropped when the store failed to take it: the Router that wrote it still
// has it and writes it again.
func TestANoteTheStoreFailedToTakeIsNotDropped(t *testing.T) {
	server, store := publishRenewalStore(t)
	saved := routerHeldFailovers
	t.Cleanup(func() { routerHeldFailovers = saved })
	key, ttl, now := heldFailoverKey("owner-a"), 30*time.Minute, time.Now()
	a := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	routerHeldFailovers = a
	store.down.Store(true)
	a.put(key, `{"user":"u","decision_turn":3,"held":{"model":"top"},"served":"fallback"}`, "top", ttl, now)
	store.down.Store(false)

	noted, ok := readHeldFailover(key, ttl, now)
	require.True(t, ok, "the store's miss says nothing about a write it failed")
	require.Equal(t, "fallback", noted.Served)
	require.Len(t, server.Keys(), 1, "and the store has it now")

	// From here on the store's answer counts again.
	newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes).drop(key)
	_, ok = readHeldFailover(key, ttl, now)
	require.False(t, ok, "another Router dropped the note")
}

// Between a Router's miss and its second write, another Router may store a
// later note. That one stays, and the first Router reads it too.
func TestANoteTheStoreFailedToTakeLeavesALaterOne(t *testing.T) {
	_, store := publishRenewalStore(t)
	key, ttl, now := heldFailoverKey("owner-a"), 30*time.Minute, time.Now()
	a := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	store.down.Store(true)
	a.put(key, "from a", "", ttl, now)
	store.down.Store(false)
	store.beforeKeep = func() { b.put(key, "from b", "", ttl, now) }

	entry, ok := a.getStored(key, ttl, now)
	require.True(t, ok)
	require.Equal(t, "from b", entry.value)
	entry, ok = b.getStored(key, ttl, now)
	require.True(t, ok)
	require.Equal(t, "from b", entry.value)
}

// A store that does not answer a write may have taken it, and another Router
// may have read and dropped the note since. Then it stays dropped, however late
// the second write reaches the store.
func TestANoteWhoseWriteTheStoreDoesNotAnswerStaysDropped(t *testing.T) {
	server, store := publishRenewalStore(t)
	key, ttl, start := heldFailoverKey("owner-a"), 30*time.Minute, time.Now()
	at := func(passed time.Duration) time.Time {
		now := start.Add(passed)
		server.SetTime(now)
		return now
	}
	a := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	store.silent.Store(true)
	a.put(key, "from a", "", ttl, at(0))
	store.silent.Store(false)

	b := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	c := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	for _, memo := range []*sessionMemo{b, c} {
		entry, ok := memo.getStored(key, ttl, at(10*time.Millisecond))
		require.True(t, ok)
		require.Equal(t, "from a", entry.value)
	}
	b.drop(key)

	now := at(100 * time.Millisecond)
	store.beforeKeep = func() { at(120 * time.Millisecond) }
	copied, ok := c.peekLocal(key, now)
	require.True(t, ok)
	require.False(t, c.keep(copied, ttl))
	for name, memo := range map[string]*sessionMemo{"a": a, "b": b, "c": c} {
		_, ok = memo.getStored(key, ttl, now)
		require.False(t, ok, "Router %s has the dropped note", name)
	}
}

// A session's notes share one key. A drop ends the notes from before it, on
// every Router, and none that comes after it.
func TestADropEndsOnlyEarlierNotes(t *testing.T) {
	_, store := publishRenewalStore(t)
	key, ttl, now := heldFailoverKey("owner-a"), 30*time.Minute, time.Now()
	later := func() time.Time {
		now = now.Add(time.Minute)
		return now
	}
	a := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
	store.down.Store(true)
	a.put(key, "first", "", ttl, later())
	store.down.Store(false)
	b.put(key, "second", "", ttl, later())
	later()
	b.drop(key)
	_, ok := a.getStored(key, ttl, later())
	require.False(t, ok, "the first note is older than the dropped one")

	store.down.Store(true)
	a.put(key, "third", "", ttl, later())
	store.down.Store(false)
	for _, memo := range []*sessionMemo{a, b} {
		entry, ok := memo.getStored(key, ttl, later())
		require.True(t, ok, "the third note came after the drop")
		require.Equal(t, "third", entry.value)
	}
}

// A client's history holds keys the shared store knows nothing of, and each
// is asked for once: what the Router remembers of a reply it remembered before
// the client had it. The newest reply is the exception, since the Router that
// served it may still be writing.
func TestAMissInAClientsHistoryIsAskedForOnce(t *testing.T) {
	server := publishSharedMemoStore(t)
	const ttl = 30 * time.Minute
	old, newest, now := sessionMemoKey{scope: "s", id: "old"}, sessionMemoKey{scope: "s", id: "newest"}, time.Now()
	a := newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)

	_, ok := b.getHeld(old, false, ttl, now)
	require.False(t, ok)
	asked := server.CommandCount()
	for range 20 { // the session goes on for hours
		now = now.Add(20 * time.Minute)
		_, ok = b.getHeld(old, false, ttl, now)
		require.False(t, ok)
	}
	require.Equal(t, asked, server.CommandCount(), "the store is not asked again")

	_, ok = b.getHeld(newest, true, ttl, now)
	require.False(t, ok)
	a.put(newest, "provider id", "model-a", ttl, now)
	entry, ok := b.getHeld(newest, true, ttl, now)
	require.True(t, ok, "the other Router's entry arrived since")
	require.Equal(t, "provider id", entry.value)

	b.put(old, "known after all", "model-b", ttl, now)
	entry, ok = b.getHeld(old, false, ttl, now)
	require.True(t, ok, "an entry replaces the miss")
	require.Equal(t, "known after all", entry.value)
}

// A store that fails to answer says nothing about a key, so the key is asked
// for again.
func TestAStoreThatDoesNotAnswerIsAskedAgain(t *testing.T) {
	server := publishSharedMemoStore(t)
	const ttl = 30 * time.Minute
	key, now := sessionMemoKey{scope: "s", id: "held"}, time.Now()
	newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes).put(key, "provider id", "model-a", ttl, now)

	other := newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)
	server.SetError("LOADING")
	_, ok := other.getHeld(key, false, ttl, now)
	require.False(t, ok)
	server.SetError("")
	entry, ok := other.getHeld(key, false, ttl, now)
	require.True(t, ok)
	require.Equal(t, "provider id", entry.value)
}

type afterReadHook struct {
	once sync.Once
	fn   func()
}

func (h *afterReadHook) DialHook(next redis.DialHook) redis.DialHook { return next }

func (h *afterReadHook) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func (h *afterReadHook) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, cmd redis.Cmder) error {
		err := next(ctx, cmd)
		if cmd.Name() == "get" || cmd.Name() == "getex" {
			h.once.Do(h.fn)
		}
		return err
	}
}

// Caching a miss after a live reply was recorded leaves that reply intact,
// including reasoning-signer entries whose value is empty and entries racing
// an in-flight getHeld lookup, while an expired entry is replaced cleanly.
func TestCachingAMissLeavesALiveEntryIntact(t *testing.T) {
	const ttl = 30 * time.Minute
	now := time.Now()
	toolKey := sessionMemoKey{scope: "s", id: "call_1"}
	signerKey := sessionMemoKey{scope: "s", id: "sig_1"}
	midLookupKey := sessionMemoKey{scope: "s", id: "call_mid"}

	memo := newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)
	hook := &afterReadHook{fn: func() {
		memo.put(midLookupKey, "arrived mid-lookup", "model-c", ttl, now)
	}}
	server := publishSharedMemoStore(t, hook)

	memo.put(toolKey, "known after all", "model-b", ttl, now)
	memo.putAbsent(toolKey, ttl, now)
	memo.putAbsent(toolKey, ttl, now.Add(ttl)) // exact expiry boundary is still live
	entry, ok := memo.getHeld(toolKey, false, ttl, now)
	require.True(t, ok, "a late miss must not hide a live reply")
	require.Equal(t, "known after all", entry.value)
	require.Equal(t, "model-b", entry.model)

	memo.put(signerKey, "", "model-signer", ttl, now)
	memo.putAbsent(signerKey, ttl, now)
	entry, ok = memo.getHeld(signerKey, false, ttl, now)
	require.True(t, ok, "a late miss must not hide a live entry with an empty value")
	require.Equal(t, "model-signer", entry.model)

	// Simulate a live reply recorded while getHeld's shared-store miss is in flight.
	_, ok = memo.getHeld(midLookupKey, false, ttl, now)
	require.False(t, ok)
	entry, ok = memo.getHeld(midLookupKey, false, ttl, now)
	require.True(t, ok, "getHeld caching its miss must not hide a reply recorded mid-lookup")
	require.Equal(t, "arrived mid-lookup", entry.value)
	require.Equal(t, "model-c", entry.model)

	// Once expired, caching a miss replaces the stale entry and reclaims its bytes.
	expiredAt := now.Add(ttl + time.Second)
	memo.putAbsent(toolKey, ttl, expiredAt)
	_, ok = memo.getHeld(toolKey, false, ttl, expiredAt)
	require.False(t, ok)
	asked := server.CommandCount()
	_, ok = memo.getHeld(toolKey, false, ttl, expiredAt.Add(time.Minute))
	require.False(t, ok)
	require.Equal(t, asked, server.CommandCount(), "the replaced expired entry caches the miss")

	memo.mu.Lock()
	gotBytes := memo.bytes
	memo.mu.Unlock()
	require.Equal(t, len(toolKey.scope)+len(toolKey.id), gotBytes)
}

// Concurrent miss caching never exposes an empty non-absent placeholder to
// readers, and never marks a concurrently written live reply as absent.
func TestConcurrentMissCachingNeverExposesAnEmptyHit(t *testing.T) {
	const ttl = 30 * time.Minute
	now := time.Now()
	key := sessionMemoKey{scope: "s", id: "unknown"}
	memo := newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)

	var emptyHits atomic.Int64
	var readers, writers sync.WaitGroup
	start := make(chan struct{})
	stop := make(chan struct{})

	for range 4 {
		readers.Add(1)
		go func() {
			defer readers.Done()
			<-start
			for {
				select {
				case <-stop:
					return
				default:
					if _, ok := memo.get(key, ttl, now); ok {
						emptyHits.Add(1)
					}
					if local, ok := memo.peekLocal(key, now); ok && !local.absent {
						emptyHits.Add(1)
					}
				}
			}
		}()
	}
	for range 2 {
		writers.Add(1)
		go func() {
			defer writers.Done()
			<-start
			for range 2000 {
				memo.putAbsent(key, ttl, now)
			}
		}()
	}
	close(start)
	writers.Wait()
	close(stop)
	readers.Wait()
	require.Zero(t, emptyHits.Load(), "readers must never observe an empty placeholder hit")

	// A concurrent put wins over concurrent putAbsent calls and stays live.
	publishSharedMemoStore(t)
	liveKey := sessionMemoKey{scope: "s", id: "raced"}
	var raceWG sync.WaitGroup
	raceStop := make(chan struct{})
	for range 2 {
		raceWG.Add(1)
		go func() {
			defer raceWG.Done()
			for {
				select {
				case <-raceStop:
					return
				default:
					memo.putAbsent(liveKey, ttl, now)
				}
			}
		}()
	}
	defer func() {
		close(raceStop)
		raceWG.Wait()
	}()
	memo.put(liveKey, "provider-id", "model-a", ttl, now)
	for range 500 {
		entry, ok := memo.get(liveKey, ttl, now)
		require.True(t, ok, "a concurrent putAbsent must not hide a live reply")
		require.Equal(t, "provider-id", entry.value)
		require.Equal(t, "model-a", entry.model)
	}
}
