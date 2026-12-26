package sessiontelemetry

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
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
	DropMemo(name, key string) error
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
// writes value when the store has none and never replaces the value another
// Router wrote. A store without it is left as it is. failed is true when the
// store returned an error, so its copy still runs out when it did before;
// without a store that keeps memos there is no copy to lose.
func KeepSessionMemo(name, key string, value []byte, ttl time.Duration) (failed bool) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return false
	}
	defer release()
	keeper, ok := store.(interface {
		KeepMemo(name, key string, value []byte, ttl time.Duration) error
	})
	if !ok {
		return false
	}
	if err := keeper.KeepMemo(name, key, value, ttl); err != nil {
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

// DropSessionMemo forgets a memo in the shared state store.
func DropSessionMemo(name, key string) {
	store, release, ok := acquireMemoStore()
	if !ok {
		return
	}
	defer release()
	if err := store.DropMemo(name, key); err != nil {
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

func (s *redisRouterSessionStore) KeepMemo(name, key string, value []byte, ttl time.Duration) error {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	pipe, memo := s.client.Pipeline(), s.memoKey(name, key)
	pipe.SetNX(ctx, memo, value, ttl)
	pipe.PExpire(ctx, memo, ttl)
	_, err := pipe.Exec(ctx)
	return err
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
	return value, len(value) > 0, nil
}

// DropMemo leaves an empty value in the memo's place, which reads as a miss,
// for as long as the memo would have lived. A Router that writes the memo
// again because its own write failed (KeepMemo) then finds it dropped.
func (s *redisRouterSessionStore) DropMemo(name, key string) error {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	return s.client.SetXX(ctx, s.memoKey(name, key), "", redis.KeepTTL).Err()
}
