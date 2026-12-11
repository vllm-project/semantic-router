package responsestore

import (
	"context"
	"errors"
	"io"
	"net"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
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
	client := redis.NewClient(&redis.Options{Addr: server.Addr(), MaxRetries: -1})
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

func TestTransientRedisError(t *testing.T) {
	dial := &net.OpError{Op: "dial", Net: "tcp", Err: errors.New("i/o timeout")}
	read := &net.OpError{Op: "read", Net: "tcp", Err: errors.New("connection reset by peer")}
	for _, tc := range []struct {
		name       string
		err        error
		idempotent bool
		want       bool
	}{
		{"a dial never reached Redis", dial, false, true},
		{"a read may have been applied", read, false, false},
		{"an idempotent read retries a broken connection", read, true, true},
		{"EOF on an idempotent op", io.EOF, true, true},
		{"EOF on a create", io.EOF, false, false},
		{"not found", redis.Nil, true, false},
		{"cancelled", context.Canceled, true, false},
	} {
		require.Equal(t, tc.want, transientRedisError(tc.err, tc.idempotent), tc.name)
	}
}
