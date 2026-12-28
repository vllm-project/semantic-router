package sessiontelemetry

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"strconv"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// RouterSessionMemoStore keeps what a Router remembers of the replies it
// handed a session's client (session memos): small named values a later
// request of the session needs, such as the provider id behind a short
// tool-call id. A shared state store that implements it lets every Router
// read what another Router remembered.
type RouterSessionMemoStore interface {
	PutMemo(name, key string, value []byte, ttl time.Duration) error
	// GetMemo returns the value and keeps it for another ttl.
	GetMemo(name, key string, ttl time.Duration) ([]byte, bool, error)
	// DropMemo forgets the value that a Router remembered at since, and with it
	// any that was remembered earlier.
	DropMemo(name, key string, since time.Time) error
}

// PutSessionMemo writes a memo to the shared state store, when one is
// published and keeps memos. failed is true when that store returned an
// error, which is logged too: the Router's own memory still has the memo.
func PutSessionMemo(name, key string, value []byte, ttl time.Duration) (failed bool) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return false
	}
	defer release()
	if err := store.PutMemo(name, key, value, ttl); err != nil {
		logging.ComponentWarnEvent("router", "session_memo_write_failed", map[string]interface{}{"memo": name, "error": err.Error()})
		return true
	}
	return false
}

// KeepSessionMemo has the shared state store keep a memo for another ttl. It
// writes value, which a Router remembered at since, when the store has none,
// but not when a Router dropped that memo or a later one. It never replaces
// the value another Router wrote. A store without it is left as it is. failed
// is true when the store returned an error, so its copy still runs out when it
// did before; without a store that keeps memos there is no copy to lose.
func KeepSessionMemo(name, key string, value []byte, since time.Time, ttl time.Duration) (failed bool) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return false
	}
	defer release()
	keeper, ok := store.(interface {
		KeepMemo(name, key string, value []byte, since time.Time, ttl time.Duration) error
	})
	if !ok {
		return false
	}
	if err := keeper.KeepMemo(name, key, value, since, ttl); err != nil {
		logging.ComponentWarnEvent("router", "session_memo_keep_failed", map[string]interface{}{"memo": name, "error": err.Error()})
		return true
	}
	return false
}

// ReplaceSessionMemo updates an outstanding dispatch only while it is still
// current. Stores without atomic replacement keep the original observation.
func ReplaceSessionMemo(name, key string, expected, value []byte, ttl time.Duration) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return
	}
	defer release()
	replacer, ok := store.(interface {
		ReplaceMemo(name, key string, expected, value []byte, ttl time.Duration) error
	})
	if !ok {
		return
	}
	if err := replacer.ReplaceMemo(name, key, expected, value, ttl); err != nil {
		logging.ComponentWarnEvent("router", "session_memo_replace_failed", map[string]interface{}{"memo": name, "error": err.Error()})
	}
}

// GetSessionMemo reads a memo from the shared state store; a miss, an error or
// no shared store all read as absent.
func GetSessionMemo(name, key string, ttl time.Duration) ([]byte, bool) {
	value, found, _ := LookupSessionMemo(name, key, ttl)
	return value, found
}

// LookupSessionMemo reads a memo from the shared state store as
// GetSessionMemo does, and says whether a store answered: answered is false
// without a published store that keeps memos, or when the read failed, so
// found is false either way.
func LookupSessionMemo(name, key string, ttl time.Duration) (value []byte, found, answered bool) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return nil, false, false
	}
	defer release()
	value, found, err := store.GetMemo(name, key, ttl)
	if err != nil {
		logging.ComponentWarnEvent("router", "session_memo_read_failed", map[string]interface{}{"memo": name, "error": err.Error()})
		return nil, false, false
	}
	return value, found, true
}

// DropSessionMemo forgets a memo, which a Router remembered at since, in the
// shared state store.
func DropSessionMemo(name, key string, since time.Time) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return
	}
	defer release()
	if err := store.DropMemo(name, key, since); err != nil {
		logging.ComponentWarnEvent("router", "session_memo_drop_failed", map[string]interface{}{"memo": name, "error": err.Error()})
	}
}

func acquireMemoStore() (RouterSessionMemoStore, func(), bool) {
	store, release, acquired := acquireCurrentRouterSessionStateStore()
	if !acquired {
		return nil, nil, false
	}
	memos, ok := store.(RouterSessionMemoStore)
	if !ok {
		release()
		return nil, nil, false
	}
	return memos, release, true
}

// memoKey hashes the memo's key, so a key never puts a client's raw ids in
// Redis key names.
func (s *redisRouterSessionStore) memoKey(name, key string) string {
	sum := sha256.Sum256([]byte(key))
	return s.keyPrefix + "memo:" + name + ":" + hex.EncodeToString(sum[:16])
}

func (s *redisRouterSessionStore) PutMemo(name, key string, value []byte, ttl time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	return s.client.Set(ctx, s.memoKey(name, key), value, ttl).Err()
}

// A dropped memo leaves droppedMemo and the time when it was remembered, in
// Unix microseconds, in its place. That time does not depend on when a write or
// a drop reaches the store. No memo starts that way: they are JSON.
const droppedMemo = "dropped:"

var keepMemo = redis.NewScript(`
local value = redis.call("GET", KEYS[1])
if value and string.sub(value, 1, #ARGV[1]) == ARGV[1] and tonumber(string.sub(value, #ARGV[1] + 1)) < tonumber(ARGV[3]) then
	value = false
end
if value then
	redis.call("PEXPIRE", KEYS[1], ARGV[4])
else
	redis.call("SET", KEYS[1], ARGV[2], "PX", ARGV[4])
end
return 0
`)

func (s *redisRouterSessionStore) KeepMemo(name, key string, value []byte, since time.Time, ttl time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	return keepMemo.Run(ctx, s.client, []string{s.memoKey(name, key)}, droppedMemo, value, since.UnixMicro(), ttl.Milliseconds()).Err()
}

var replaceMemo = redis.NewScript(`
if redis.call("GET", KEYS[1]) ~= ARGV[1] then return 0 end
return redis.call("SET", KEYS[1], ARGV[2], "PX", ARGV[3])
`)

func (s *redisRouterSessionStore) ReplaceMemo(name, key string, expected, value []byte, ttl time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	return replaceMemo.Run(ctx, s.client, []string{s.memoKey(name, key)}, expected, value, ttl.Milliseconds()).Err()
}

func (s *redisRouterSessionStore) GetMemo(name, key string, ttl time.Duration) ([]byte, bool, error) {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	value, err := s.client.GetEx(ctx, s.memoKey(name, key), ttl).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	return value, !bytes.HasPrefix(value, []byte(droppedMemo)), nil
}

// DropMemo leaves a mark in the memo's place, which reads as a miss, for as
// long as the memo would have lived. A Router that still has this memo or an
// earlier one does not write it again (KeepMemo).
func (s *redisRouterSessionStore) DropMemo(name, key string, since time.Time) error {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	mark := droppedMemo + strconv.FormatInt(since.UnixMicro(), 10)
	err := s.client.SetArgs(ctx, s.memoKey(name, key), mark, redis.SetArgs{Mode: "XX", KeepTTL: true}).Err()
	if errors.Is(err, redis.Nil) { // the store has nothing to drop
		return nil
	}
	return err
}
