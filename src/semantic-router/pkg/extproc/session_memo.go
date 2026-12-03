package extproc

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// A session memo is what the Router remembers of the replies it handed a
// session's client, so that the client's later requests reach each provider as
// that provider needs them: the provider ids behind short tool-call ids, and
// the model that signed each block of reasoning. It is process memory, as
// Router session state is without a shared state store.
const (
	// sessionMemoLimit and sessionMemoBytes bound one memo across all
	// sessions, by count and by size; the least recently used entries go
	// first.
	sessionMemoLimit = 1 << 16
	sessionMemoBytes = 64 << 20
	// sessionMemoTTLWithoutIdleTimeout keeps the entries of sessions that
	// never idle out, as protection with idle_timeout_seconds: 0 holds them.
	sessionMemoTTLWithoutIdleTimeout = 24 * time.Hour
)

type sessionMemoKey struct {
	scope string // the session, as sessionMemoScope gives it
	id    string // what the client holds
}

type sessionMemoEntry struct {
	key     sessionMemoKey
	value   string // what the Router keeps for it
	model   string // the model whose reply carried it
	expires time.Time
}

func (entry *sessionMemoEntry) size() int {
	return len(entry.key.scope) + len(entry.key.id) + len(entry.value) + len(entry.model)
}

// sessionMemo keeps its entries per session for as long as the session stays
// in use.
type sessionMemo struct {
	mu      sync.Mutex
	entries map[sessionMemoKey]*list.Element
	order   *list.List // front: most recently used
	limit   int
	budget  int // bytes
	bytes   int
}

func newSessionMemo(limit, budget int) *sessionMemo {
	return &sessionMemo{entries: make(map[sessionMemoKey]*list.Element), order: list.New(), limit: limit, budget: budget}
}

func (memo *sessionMemo) put(key sessionMemoKey, value, model string, ttl time.Duration, now time.Time) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	if element, ok := memo.entries[key]; ok {
		entry := element.Value.(*sessionMemoEntry)
		memo.bytes -= entry.size()
		entry.value, entry.model, entry.expires = value, model, now.Add(ttl)
		memo.bytes += entry.size()
		memo.order.MoveToFront(element)
	} else {
		entry := &sessionMemoEntry{key: key, value: value, model: model, expires: now.Add(ttl)}
		memo.entries[key] = memo.order.PushFront(entry)
		memo.bytes += entry.size()
	}
	for memo.order.Len() > memo.limit || memo.bytes > memo.budget {
		memo.remove(memo.order.Back())
	}
	for oldest := memo.order.Back(); oldest != nil && oldest.Value.(*sessionMemoEntry).expires.Before(now); oldest = memo.order.Back() {
		memo.remove(oldest)
	}
}

// get returns the entry for key and keeps it for another ttl: a session that
// keeps using an entry keeps it.
func (memo *sessionMemo) get(key sessionMemoKey, ttl time.Duration, now time.Time) (sessionMemoEntry, bool) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	element, ok := memo.entries[key]
	if !ok {
		return sessionMemoEntry{}, false
	}
	entry := element.Value.(*sessionMemoEntry)
	if entry.expires.Before(now) {
		memo.remove(element)
		return sessionMemoEntry{}, false
	}
	entry.expires = now.Add(ttl)
	memo.order.MoveToFront(element)
	return *entry, true
}

// drop forgets the entry for key.
func (memo *sessionMemo) drop(key sessionMemoKey) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	if element, ok := memo.entries[key]; ok {
		memo.remove(element)
	}
}

func (memo *sessionMemo) remove(element *list.Element) {
	entry := element.Value.(*sessionMemoEntry)
	delete(memo.entries, entry.key)
	memo.bytes -= entry.size()
	memo.order.Remove(element)
}

// sessionMemoScope names the session a request belongs to, beside the user it
// is authenticated as. A request without a session that repeats across
// requests has none, so the Router remembers nothing for it.
func sessionMemoScope(ctx *RequestContext) string {
	if ctx == nil || ctx.SessionID == "" || ctx.SessionProvenance == SessionProvenanceRequestID {
		return ""
	}
	sum := sha256.Sum256([]byte(extractUserID(ctx) + "\x00" + ctx.SessionID))
	return hex.EncodeToString(sum[:16])
}

// sessionMemoTTL is how long a session keeps an entry unused: protection's
// idle timeout, the time a session's state lives.
func (r *OpenAIRouter) sessionMemoTTL() time.Duration {
	seconds := selection.DefaultSessionAwareConfig().IdleTimeoutSeconds
	if r != nil && r.Config != nil && r.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds != nil {
		seconds = *r.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds
	}
	if seconds <= 0 {
		return sessionMemoTTLWithoutIdleTimeout
	}
	return time.Duration(seconds) * time.Second
}
