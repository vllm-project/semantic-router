package sessiontelemetry

import (
	"context"
	"errors"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
)

// silentServer takes connections at an address and never answers on them.
func silentServer(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	t.Cleanup(func() { _ = listener.Close() })
	go func() {
		for {
			if _, err := listener.Accept(); err != nil {
				return
			}
		}
	}()
	return listener.Addr().String()
}

// A store that is down fails storeRestAfter calls, each after its timeout. The
// calls after them fail at once, so what a request waits for the store does not
// grow with the number of its calls.
func TestAStoreThatIsDownIsLeftAlone(t *testing.T) {
	stopped := miniredis.RunT(t)
	refusing := stopped.Addr()
	stopped.Close()
	for name, address := range map[string]string{"refuses": refusing, "is silent": silentServer(t)} {
		t.Run(name, func(t *testing.T) {
			const timeout = 100 * time.Millisecond
			store, err := NewRedisRouterSessionStateStore(RedisRouterSessionStoreConfig{Address: address, Timeout: timeout})
			require.NoError(t, err)
			t.Cleanup(func() { _ = store.Close() })
			started, asked := time.Now(), 0
			for range 30 {
				_, _, err := store.Load("session")
				require.Error(t, err)
				if !errors.Is(err, errStoreResting) {
					asked++
				}
			}
			require.Equal(t, storeRestAfter, asked)
			require.Less(t, time.Since(started), (storeRestAfter+3)*timeout)
		})
	}
}

// failing has the calls of a client fail without an answer while on is set, and
// counts all of them. With together, its reads fail once all of those are under
// way.
type failing struct {
	on       atomic.Bool
	calls    atomic.Int64
	together *sync.WaitGroup
}

func (f *failing) DialHook(next redis.DialHook) redis.DialHook { return next }

func (f *failing) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func (f *failing) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, command redis.Cmder) error {
		f.calls.Add(1)
		if f.together != nil && command.Name() == "get" {
			f.together.Done()
			f.together.Wait()
		}
		if f.on.Load() {
			return io.ErrUnexpectedEOF
		}
		return next(ctx, command)
	}
}

// restingClient is a client on server with a rest that asks twenty times a
// second. Its calls fail behind the rest while the failing it returns is on.
func restingClient(t *testing.T, server *miniredis.Miniredis) (*redis.Client, *storeRest, *failing) {
	t.Helper()
	client, down := redis.NewClient(&redis.Options{Addr: server.Addr()}), &failing{}
	rest := &storeRest{client: client, timeout: time.Second, every: 50 * time.Millisecond}
	client.AddHook(rest)
	client.AddHook(down)
	t.Cleanup(func() { _ = client.Close() })
	return client, rest, down
}

// A store that is back is used again soon, without a request that had to wait
// for it to find that out.
func TestAStoreThatIsBackIsUsedAgain(t *testing.T) {
	client, rest, down := restingClient(t, miniredis.RunT(t))
	ctx := context.Background()
	require.NoError(t, client.Set(ctx, "key", "value", 0).Err())
	down.on.Store(true)
	for range storeRestAfter {
		require.ErrorIs(t, client.Get(ctx, "key").Err(), io.ErrUnexpectedEOF)
	}
	require.ErrorIs(t, client.Get(ctx, "key").Err(), errStoreResting)
	_, err := client.Pipelined(ctx, func(pipe redis.Pipeliner) error { return pipe.Get(ctx, "key").Err() })
	require.ErrorIs(t, err, errStoreResting)
	time.Sleep(200 * time.Millisecond)
	require.ErrorIs(t, client.Get(ctx, "key").Err(), errStoreResting, "the store was used again while it was down")

	down.on.Store(false)
	require.Eventually(t, func() bool { return !rest.resting.Load() }, 5*time.Second, 5*time.Millisecond)
	down.on.Store(true)
	for range storeRestAfter - 1 {
		require.ErrorIs(t, client.Get(ctx, "key").Err(), io.ErrUnexpectedEOF, "fewer calls than before began another rest")
	}
	down.on.Store(false)
	require.Equal(t, "value", client.Get(ctx, "key").Val())
}

// Many requests at once find the store down. One call at a time asks whether it
// is back, not one for each of them.
func TestARestAsksWithOneCallAtATime(t *testing.T) {
	client, _, down := restingClient(t, miniredis.RunT(t))
	down.on.Store(true)
	down.together = &sync.WaitGroup{}
	down.together.Add(30)
	var requests sync.WaitGroup
	for range 30 {
		requests.Go(func() { _ = client.Get(context.Background(), "key").Err() })
	}
	requests.Wait()
	asked := down.calls.Load()
	time.Sleep(500 * time.Millisecond)
	require.LessOrEqual(t, down.calls.Load()-asked, int64(12))
}

// Calls that fail now and then, among others that are answered, rest nothing.
// That the store has no such key, or refuses the command, is an answer.
func TestAStoreThatAnswersNeverRests(t *testing.T) {
	server := miniredis.RunT(t)
	client, _, down := restingClient(t, server)
	ctx := context.Background()
	for name, reply := range map[string]string{"no such key": "", "a refusal": "LOADING Redis is loading the dataset in memory"} {
		t.Run(name, func(t *testing.T) {
			server.SetError(reply)
			defer server.SetError("")
			for range 3 {
				down.on.Store(true)
				for range storeRestAfter - 1 {
					require.ErrorIs(t, client.Get(ctx, "key").Err(), io.ErrUnexpectedEOF)
				}
				down.on.Store(false)
				for range storeRestAfter {
					err := client.Get(ctx, "key").Err()
					require.Error(t, err)
					require.True(t, storeAnswered(err), err)
				}
			}
		})
	}
}

// Nothing asks for a store that was closed while it rested, as a configuration
// reload does.
func TestARestEndsWithItsStore(t *testing.T) {
	client, _, down := restingClient(t, miniredis.RunT(t))
	down.on.Store(true)
	for range storeRestAfter {
		require.Error(t, client.Ping(context.Background()).Err())
	}
	down.on.Store(false)
	require.NoError(t, client.Close())
	time.Sleep(200 * time.Millisecond)
	asked := down.calls.Load()
	time.Sleep(200 * time.Millisecond)
	require.Equal(t, asked, down.calls.Load())
}
