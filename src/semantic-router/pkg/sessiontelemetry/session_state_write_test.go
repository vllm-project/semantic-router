package sessiontelemetry

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
)

// roundTrips counts what a Router sends to the store and waits for. Before
// each it calls meanwhile, when set, for what happens at that moment.
type roundTrips struct {
	made      int
	meanwhile func()
}

func (r *roundTrips) DialHook(next redis.DialHook) redis.DialHook { return next }

func (r *roundTrips) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, command redis.Cmder) error {
		r.trip()
		return next(ctx, command)
	}
}

func (r *roundTrips) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return func(ctx context.Context, commands []redis.Cmder) error {
		r.trip()
		return next(ctx, commands)
	}
}

func (r *roundTrips) trip() {
	r.made++
	if r.meanwhile != nil {
		r.meanwhile()
	}
}

func (r *roundTrips) during(step func()) int {
	before := r.made
	step()
	return r.made - before
}

// stateStoreOf is a Router's own client of the store on server. Its first write
// opens the connection and gives the store the script.
func stateStoreOf(t *testing.T, server *miniredis.Miniredis) (*redisRouterSessionStore, *roundTrips) {
	t.Helper()
	trips := &roundTrips{}
	client := redis.NewClient(&redis.Options{Addr: server.Addr()})
	client.AddHook(trips)
	store, err := NewRedisRouterSessionStateStoreWithClient(client, RedisRouterSessionStoreConfig{Timeout: time.Second})
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })
	require.NoError(t, store.(*redisRouterSessionStore).Merge(RouterSessionSnapshot{SessionID: "another", LastSeen: time.Now()}, time.Hour))
	return store.(*redisRouterSessionStore), trips
}

// A Router writes a session's state in one round trip, whether it is new or it
// read it or wrote it last. When another Router has written since, or this one
// no longer knows the state, it takes one more, and what the other wrote stays.
func TestAWriteOfASessionsStateIsOneRoundTrip(t *testing.T) {
	server := miniredis.RunT(t)
	here, trips := stateStoreOf(t, server)
	elsewhere, _ := stateStoreOf(t, server)
	now := time.Now().Add(-time.Minute)
	turn := 0
	next := func(outcomes ...string) RouterSessionSnapshot {
		turn++
		state := RouterSessionSnapshot{SessionID: "session", CurrentModel: fmt.Sprintf("model-%d", turn), TurnCount: turn, LastSeen: now.Add(time.Duration(turn) * time.Second), OutcomeWindowSize: 16}
		for _, outcome := range outcomes {
			state.RecentOutcomes = append(state.RecentOutcomes, mergeTestOutcome(outcome, now))
		}
		return state
	}
	write := func(state RouterSessionSnapshot) int {
		return trips.during(func() { require.NoError(t, here.Merge(state, time.Hour)) })
	}
	holds := func(outcomes ...string) {
		t.Helper()
		stored, found, err := elsewhere.Load("session")
		require.NoError(t, err)
		require.True(t, found)
		require.Equal(t, turn, stored.TurnCount)
		assertSessionOutcomes(t, stored, outcomes...)
	}

	require.Equal(t, 1, write(next("a")), "a new session")
	require.Equal(t, 1, write(next("b")), "after its own write")
	holds("a", "b")
	require.Equal(t, time.Hour, server.TTL(here.keyPrefix+"session"))

	require.NoError(t, elsewhere.Merge(next("c"), time.Hour))
	require.Equal(t, 2, write(next("d")), "after another Router's write")
	holds("a", "b", "c", "d")
	require.NoError(t, elsewhere.Merge(next("e"), time.Hour))
	_, _, err := here.Load("session")
	require.NoError(t, err)
	require.Equal(t, 1, write(next("f")), "after reading it")
	holds("a", "b", "c", "d", "e", "f")

	server.Del(here.keyPrefix + "session")
	require.Equal(t, 2, write(next("g")), "after the store lost it")
	holds("g")
	server.Del(here.keyPrefix + "session")
	_, found, err := here.Load("session")
	require.NoError(t, err)
	require.False(t, found)
	require.Equal(t, 1, write(next("h")), "after seeing that it is lost")
	holds("h")
	here.seen = seenStates{}
	require.Equal(t, 2, write(next("i")), "after this Router forgot it")
	holds("h", "i")
}

// A write that others keep overtaking is tried four times. It then fails, and
// takes nothing away from what they wrote.
func TestAWriteThatOthersKeepOvertakingLosesNothing(t *testing.T) {
	for overtaken, fails := range map[int]bool{3: false, 4: true} {
		server := miniredis.RunT(t)
		here, trips := stateStoreOf(t, server)
		elsewhere, _ := stateStoreOf(t, server)
		now, want := time.Now().Add(-time.Minute), []string{}
		state := func(outcome string) RouterSessionSnapshot {
			return RouterSessionSnapshot{SessionID: "session", LastSeen: now, OutcomeWindowSize: 16, RecentOutcomes: []TurnOutcome{mergeTestOutcome(outcome, now)}}
		}
		trips.meanwhile = func() {
			if len(want) < overtaken {
				want = append(want, fmt.Sprintf("other-%d", len(want)))
				require.NoError(t, elsewhere.Merge(state(want[len(want)-1]), time.Hour))
			}
		}
		err := here.Merge(state("own"), time.Hour)
		require.Equal(t, fails, err != nil)
		if !fails {
			want = append(want, "own")
		}
		stored, found, err := elsewhere.Load("session")
		require.NoError(t, err)
		require.True(t, found)
		assertSessionOutcomes(t, stored, want...)
	}
}

// A state that is no session's of ours is neither overwritten nor remembered.
func TestAStateThatCannotBeReadIsLeftAlone(t *testing.T) {
	server := miniredis.RunT(t)
	here, _ := stateStoreOf(t, server)
	key := here.keyPrefix + "session"
	require.NoError(t, server.Set(key, `{"SessionID":"session"}`))
	_, found, err := here.Load("session")
	require.NoError(t, err)
	require.False(t, found)
	require.Error(t, here.Merge(RouterSessionSnapshot{SessionID: "session", LastSeen: time.Now()}, time.Hour))
	server.CheckGet(t, key, `{"SessionID":"session"}`)
	server.Del(key)
	require.NoError(t, here.Merge(RouterSessionSnapshot{SessionID: "session", LastSeen: time.Now()}, time.Hour))
}

func TestARouterRemembersALimitedNumberOfStates(t *testing.T) {
	var seen seenStates
	last := 5 * seenStatesKept / 2
	for i := range last {
		seen.put(fmt.Sprint(i), "state")
		require.LessOrEqual(t, len(seen.recent)+len(seen.older), 2*seenStatesKept)
	}
	for i := last - seenStatesKept; i < last; i++ {
		require.Equal(t, "state", seen.get(fmt.Sprint(i)))
	}
	require.Empty(t, seen.get("0"))
}
