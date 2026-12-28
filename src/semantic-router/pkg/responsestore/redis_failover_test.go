package responsestore

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/alicebob/miniredis/v2/server"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func failoverStore(t *testing.T, budget time.Duration) (*RedisStore, *miniredis.Miniredis) {
	t.Helper()
	previous := failoverBudget
	failoverBudget = budget
	t.Cleanup(func() { failoverBudget = previous })
	server := miniredis.RunT(t)
	client := redis.NewClient(&redis.Options{Addr: server.Addr(), MaxRetries: -1, ContextTimeoutEnabled: true})
	t.Cleanup(func() { _ = client.Close() })
	return &RedisStore{client: client, keyPrefix: "sr:", ttl: time.Minute, enabled: true}, server
}

// clearAfter lifts the injected error after d, as a promoted replica starts
// taking writes.
func clearAfter(server *miniredis.Miniredis, d time.Duration) {
	go func() {
		time.Sleep(d)
		server.SetError("")
	}()
}

// While no node takes writes, the store waits for the new primary instead of
// failing the request: a create, a read and a watched update all succeed.
func TestRedisStoreRidesOverAFailover(t *testing.T) {
	store, server := failoverStore(t, 5*time.Second)
	ctx := context.Background()

	server.SetError("READONLY You can't write against a read only replica.")
	clearAfter(server, 300*time.Millisecond)
	require.NoError(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_1", Status: "in_progress"}))

	// A new primary with min-replicas-to-write refuses writes until a replica attaches.
	server.SetError("NOREPLICAS Not enough good replicas to write.")
	clearAfter(server, 300*time.Millisecond)
	require.NoError(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_2", Status: "in_progress"}))

	server.SetError("LOADING Valkey is loading the dataset in memory")
	clearAfter(server, 300*time.Millisecond)
	got, err := store.GetResponse(ctx, "resp_1")
	require.NoError(t, err)
	require.Equal(t, "resp_1", got.ID)

	server.SetError("MASTERDOWN Link with MASTER is down")
	clearAfter(server, 300*time.Millisecond)
	require.NoError(t, store.UpdateResponse(ctx, &responseapi.StoredResponse{ID: "resp_1", Status: "completed"}))
	got, err = store.GetResponse(ctx, "resp_1")
	require.NoError(t, err)
	require.Equal(t, "completed", got.Status)
}

// Errors a failover doesn't explain return at once, and the wait stops at its
// budget or with the request.
func TestRedisStoreDoesNotWaitForWhatAFailoverCannotFix(t *testing.T) {
	store, server := failoverStore(t, 400*time.Millisecond)
	ctx := context.Background()

	_, err := store.GetResponse(ctx, "resp_missing")
	require.ErrorIs(t, err, ErrNotFound)

	server.SetError("ERR unknown command")
	start := time.Now()
	require.Error(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_2"}))
	require.Less(t, time.Since(start), 100*time.Millisecond, "a permanent error was retried")

	server.SetError("READONLY You can't write against a read only replica.")
	start = time.Now()
	require.Error(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_2"}))
	require.Less(t, time.Since(start), 2*time.Second, "the wait ran past its budget")

	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	start = time.Now()
	_, err = store.GetResponse(cancelled, "resp_2")
	require.Error(t, err)
	require.Less(t, time.Since(start), 100*time.Millisecond, "a cancelled request kept waiting")
}

func TestRedisStoreBoundsInFlightRead(t *testing.T) {
	for _, tc := range []struct {
		name        string
		budget      time.Duration
		callerLimit time.Duration
	}{
		{"store budget", 100 * time.Millisecond, 0},
		{"earlier caller deadline", 5 * time.Second, 100 * time.Millisecond},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store, primary := failoverStore(t, tc.budget)
			ctx := context.Background()
			const id = "resp_slow"
			require.NoError(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: id}))
			release := make(chan struct{})
			defer close(release)
			var reading atomic.Bool
			primary.Server().SetPreHook(func(_ *server.Peer, cmd string, _ ...string) bool {
				if cmd == "GET" {
					reading.Store(true)
					select {
					case <-release:
					case <-time.After(time.Second):
					}
				}
				return false
			})
			if tc.callerLimit > 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, tc.callerLimit)
				defer cancel()
			}
			start := time.Now()
			_, err := store.GetResponse(ctx, id)
			require.Less(t, time.Since(start), 750*time.Millisecond)
			require.True(t, reading.Load())
			var timeout net.Error
			require.ErrorAs(t, err, &timeout)
			require.True(t, timeout.Timeout())
		})
	}
}

// redisReply is an error reply from the server, as go-redis reports one.
type redisReply string

func (e redisReply) Error() string { return string(e) }
func (redisReply) RedisError()     {}

func TestTransientRedisError(t *testing.T) {
	dial := &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("i/o timeout")}
	// Go's dial timeout also matches context.DeadlineExceeded.
	dialTimeout := &net.OpError{Op: "dial", Net: "tcp", Err: fmt.Errorf("i/o timeout: %w", context.DeadlineExceeded)}
	read := &net.OpError{Op: "read", Net: "tcp", Err: errors.New("connection reset by peer")}
	discovery := errors.New("redis: all sentinels specified in configuration are unreachable: EOF")
	for _, tc := range []struct {
		name       string
		err        error
		idempotent bool
		want       bool
	}{
		{"a dial never reached Redis", dial, false, true},
		{"a dial that timed out never reached Redis", dialTimeout, false, true},
		{"the caller's own deadline", context.DeadlineExceeded, true, false},
		{"wrapped discovery error on a read", fmt.Errorf("reading response: %w", discovery), true, true},
		{"write error only mentioning discovery", errors.New("unknown write outcome after " + discovery.Error()), false, false},
		{"a read may have been applied", read, false, false},
		{"an idempotent read retries a broken connection", read, true, true},
		{"EOF on an idempotent op", io.EOF, true, true},
		{"EOF on a create", io.EOF, false, false},
		{"a primary waiting for replicas never applied a create", redisReply("NOREPLICAS Not enough good replicas to write."), false, true},
		{"not found", redis.Nil, true, false},
		{"cancelled", context.Canceled, true, false},
	} {
		require.Equal(t, tc.want, transientRedisError(tc.err, tc.idempotent), tc.name)
	}
}

// A create whose first attempt landed but whose answer was lost in a failover
// succeeds when it is sent again, since a response ID is never reused; a create
// that finds its key on the first attempt is still a conflict.
func TestRedisStoreCreateSurvivesALostAnswer(t *testing.T) {
	store, primary := failoverStore(t, 5*time.Second)
	ctx := context.Background()
	key := store.buildKey(ResponseKeyPrefix + "resp_landed")
	var first atomic.Bool
	first.Store(true)
	primary.Server().SetPreHook(func(peer *server.Peer, cmd string, args ...string) bool {
		if strings.EqualFold(cmd, "SET") && len(args) > 0 && args[0] == key && first.CompareAndSwap(true, false) {
			_ = primary.Set(key, "{}")
			peer.WriteError("READONLY You can't write against a read only replica.")
			return true
		}
		return false
	})
	require.NoError(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_landed"}))
	require.ErrorIs(t, store.StoreResponse(ctx, &responseapi.StoredResponse{ID: "resp_landed"}), ErrAlreadyExists)
}

// go-redis reports a dial or Sentinel lookup that ran into its own timeout as a
// plain context.DeadlineExceeded. While rideFailover's budget remains, an
// idempotent op retries it; the caller's own deadline still stops it, and an op
// that is not idempotent doesn't retry an unknown outcome.
func TestRideFailoverRetriesAnInnerTimeout(t *testing.T) {
	dialTimeout := fmt.Errorf("redis: connection pool: failed to dial after 1 attempts: %w", context.DeadlineExceeded)
	failOnce := func(calls *int) func(context.Context) error {
		return func(context.Context) error {
			*calls++
			if *calls == 1 {
				return dialTimeout
			}
			return nil
		}
	}

	calls := 0
	require.NoError(t, rideFailover(context.Background(), failoverBudget, true, failOnce(&calls)))
	require.Equal(t, 2, calls)

	calls = 0
	require.ErrorIs(t, rideFailover(context.Background(), failoverBudget, false, failOnce(&calls)), context.DeadlineExceeded)
	require.Equal(t, 1, calls)

	expired, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancel()
	calls = 0
	require.Error(t, rideFailover(expired, failoverBudget, true, failOnce(&calls)))
	require.Equal(t, 0, calls)
}

// failover_budget sets how long an operation waits out a failover; unset, the
// default holds.
func TestRedisStoreFailoverBudget(t *testing.T) {
	require.Equal(t, failoverBudget, (&RedisStore{}).budget())
	require.Equal(t, 30*time.Second, (&RedisStore{config: RedisStoreConfig{FailoverBudget: 30}}).budget())
}
