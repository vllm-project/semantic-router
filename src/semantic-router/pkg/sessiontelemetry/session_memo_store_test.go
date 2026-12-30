package sessiontelemetry

import (
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
)

// The Redis state store keeps session memos with a sliding TTL, under hashed
// key names that never carry a client's ids.
func TestTheRedisStateStoreKeepsSessionMemos(t *testing.T) {
	server := miniredis.RunT(t)
	store, err := NewRedisRouterSessionStateStoreWithClient(redis.NewClient(&redis.Options{Addr: server.Addr()}),
		RedisRouterSessionStoreConfig{Timeout: time.Second, KeyPrefix: "stg:session:"})
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })
	memos, remembered := store.(RouterSessionMemoStore), time.Now()

	require.NoError(t, memos.PutMemo("tool-call-ids", "scope\x00call_short", []byte(`{"v":"call_long"}`), time.Minute))
	keys := server.Keys()
	require.Len(t, keys, 1)
	require.True(t, strings.HasPrefix(keys[0], "stg:session:memo:tool-call-ids:"), keys[0])
	require.NotContains(t, keys[0], "call_short")

	server.FastForward(50 * time.Second)
	value, found, err := memos.GetMemo("tool-call-ids", "scope\x00call_short", time.Minute)
	require.NoError(t, err)
	require.True(t, found)
	require.JSONEq(t, `{"v":"call_long"}`, string(value))
	// The read kept it for another minute.
	server.FastForward(50 * time.Second)
	_, found, err = memos.GetMemo("tool-call-ids", "scope\x00call_short", time.Minute)
	require.NoError(t, err)
	require.True(t, found)

	require.NoError(t, memos.DropMemo("tool-call-ids", "scope\x00call_short", remembered))
	_, found, err = memos.GetMemo("tool-call-ids", "scope\x00call_short", time.Minute)
	require.NoError(t, err)
	require.False(t, found)

	// A Router that still has the memo does not bring it back. A new memo
	// takes the place, and the mark of a dropped one runs out like a memo.
	keeper := store.(interface {
		KeepMemo(name, key string, value []byte, since time.Time, ttl time.Duration) error
	})
	require.NoError(t, keeper.KeepMemo("tool-call-ids", "scope\x00call_short", value, remembered, time.Minute))
	_, found, err = memos.GetMemo("tool-call-ids", "scope\x00call_short", time.Minute)
	require.NoError(t, err)
	require.False(t, found)
	require.NoError(t, memos.PutMemo("tool-call-ids", "scope\x00call_short", value, time.Minute))
	_, found, err = memos.GetMemo("tool-call-ids", "scope\x00call_short", time.Minute)
	require.NoError(t, err)
	require.True(t, found)
	require.NoError(t, memos.DropMemo("tool-call-ids", "scope\x00call_short", remembered))
	server.FastForward(time.Minute)
	require.Empty(t, server.Keys())
}

// Without a published shared store a memo reads as absent and writes nothing.
func TestSessionMemosWithoutASharedStore(t *testing.T) {
	SetRouterSessionStateStore(nil)
	PutSessionMemo("tool-call-ids", "k", []byte("v"), time.Minute)
	_, found := GetSessionMemo("tool-call-ids", "k", time.Minute)
	require.False(t, found)
}
