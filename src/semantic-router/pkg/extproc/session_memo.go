package extproc

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A session memo is what the Router remembers of the replies it handed a
// session's client, so that the client's later requests reach each provider as
// that provider needs them: the provider ids behind short tool-call ids, and
// the model that signed each block of reasoning. It also keeps where the
// session's requests belong when their histories do not say it, such as the
// loop of each tool call (tool_loop_calls.go). It is process memory, and
// with a shared learning state store (Redis) every entry is written there
// too, so a request another Router serves reads what this one remembered.
const (
	// sessionMemoLimit and sessionMemoBytes bound one memo across all
	// sessions, by count and by size; the least recently used entries go
	// first.
	sessionMemoLimit = 1 << 16
	sessionMemoBytes = 64 << 20
	// sessionMemoMinTTL keeps an entry for a day after its last use at least.
	// A tool can run for hours, or wait overnight for a person to approve it,
	// and the loop it belongs to then needs what the Router remembers of the
	// call. A client also sends its history for as long as it keeps the
	// conversation, which people leave overnight.
	sessionMemoMinTTL = 24 * time.Hour
	// sessionMemoRewrite is how soon an entry the shared store failed to take
	// is written there again: until then no other Router knows it.
	sessionMemoRewrite = time.Minute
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
	// since is when a Router remembered the value: this one, or the one that
	// wrote it to the shared state store.
	since time.Time
	// shared is when the shared state store last took the entry's copy or
	// kept it for another ttl. A renewal counts from when it is queued, and
	// keepAgain takes that back when the store fails it.
	shared time.Time
	// absent marks a key the shared state store has nothing for. Only getHeld
	// leaves one.
	absent bool
	// unwritten marks an entry whose write the shared state store failed, so a
	// miss there says nothing about it.
	unwritten bool
}

func (entry *sessionMemoEntry) size() int {
	return len(entry.key.scope) + len(entry.key.id) + len(entry.value) + len(entry.model)
}

// sessionMemo keeps its entries per session for as long as the session stays
// in use.
type sessionMemo struct {
	name    string // the memo's name in the shared state store
	mu      sync.Mutex
	entries map[sessionMemoKey]*list.Element
	order   *list.List // front: most recently used
	limit   int
	budget  int // bytes
	bytes   int
	// due are the entries whose copy in the shared state store has to be kept
	// for another ttl, which one goroutine at a time does (keepShared).
	due     []sessionMemoRenewal
	keeping bool
}

// sessionMemoRenewal is an entry whose shared copy is kept for another ttl.
type sessionMemoRenewal struct {
	entry sessionMemoEntry
	ttl   time.Duration
	at    time.Time // when it was queued
}

func newSessionMemo(name string, limit, budget int) *sessionMemo {
	return &sessionMemo{name: name, entries: make(map[sessionMemoKey]*list.Element), order: list.New(), limit: limit, budget: budget}
}

// sharedSessionMemo is an entry as the shared state store keeps it.
type sharedSessionMemo struct {
	Value string `json:"v"`
	Model string `json:"m,omitempty"`
	// Since is when the Router that wrote it remembered it, in Unix
	// microseconds.
	Since int64 `json:"t,omitempty"`
}

func (key sessionMemoKey) shared() string {
	return key.scope + "\x00" + key.id
}

// put remembers value for key, here and in the shared state store. When the
// store fails the write, a later read of the entry has it written again.
func (memo *sessionMemo) put(key sessionMemoKey, value, model string, ttl time.Duration, now time.Time) {
	memo.putLocal(key, value, model, ttl, now)
	encoded, err := json.Marshal(sharedSessionMemo{Value: value, Model: model, Since: now.UnixMicro()})
	if err == nil && sessiontelemetry.PutSessionMemo(memo.name, key.shared(), encoded, ttl) {
		memo.keepAgain(sessionMemoRenewal{entry: sessionMemoEntry{key: key, unwritten: true}, ttl: ttl, at: now})
	}
}

func (memo *sessionMemo) putLocal(key sessionMemoKey, value, model string, ttl time.Duration, now time.Time) {
	memo.putLocalIfCurrent(key, "", value, model, ttl, now)
}

// A nonempty expected value ties an update to the entry it was issued for.
func (memo *sessionMemo) putLocalIfCurrent(key sessionMemoKey, expected, value, model string, ttl time.Duration, now time.Time) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	if element, ok := memo.entries[key]; ok {
		entry := element.Value.(*sessionMemoEntry)
		if expected != "" && (entry.value != expected || entry.expires.Before(now)) {
			return
		}
		memo.bytes -= entry.size()
		entry.value, entry.model, entry.absent, entry.unwritten = value, model, false, false
		entry.expires, entry.since, entry.shared = now.Add(ttl), now, now
		memo.bytes += entry.size()
		memo.order.MoveToFront(element)
	} else if expected != "" {
		return
	} else {
		entry := &sessionMemoEntry{key: key, value: value, model: model, expires: now.Add(ttl), since: now, shared: now}
		memo.entries[key] = memo.order.PushFront(entry)
		memo.bytes += entry.size()
	}
	memo.evictLocked(now)
}

func (memo *sessionMemo) evictLocked(now time.Time) {
	for memo.order.Len() > memo.limit || memo.bytes > memo.budget {
		memo.remove(memo.order.Back())
	}
	for oldest := memo.order.Back(); oldest != nil && oldest.Value.(*sessionMemoEntry).expires.Before(now); oldest = memo.order.Back() {
		memo.remove(oldest)
	}
}

// get returns the entry for key and keeps it for another ttl, here and in the
// shared state store: a session that keeps using an entry keeps it, whichever
// Router serves it next. An entry another Router remembered comes from the
// shared state store and is kept here too. This Router's own entry, when it
// has one, comes first.
func (memo *sessionMemo) get(key sessionMemoKey, ttl time.Duration, now time.Time) (sessionMemoEntry, bool) {
	entry, found, _ := memo.lookup(key, ttl, now)
	return entry, found
}

// getHeld is get for a key in a client's history, such as a tool-call id. The
// Router remembered it, if it did, before the client had it, so a miss is
// final and is remembered as well. The history of a long tool loop holds a
// thousand keys the store knows nothing of, and each request projects the
// history for every candidate: asking for each key every time takes seconds.
// Only the newest reply's keys may still be on their way to the store, from
// the Router that served it, so their misses are asked for again.
func (memo *sessionMemo) getHeld(key sessionMemoKey, newest bool, ttl time.Duration, now time.Time) (sessionMemoEntry, bool) {
	entry, found, answered := memo.lookup(key, ttl, now)
	if !found && answered && !newest {
		memo.putAbsent(key, ttl, now)
	}
	return entry, found
}

// lookup reads the entry for key as get does. answered is false when neither
// this Router nor a shared state store could tell.
func (memo *sessionMemo) lookup(key sessionMemoKey, ttl time.Duration, now time.Time) (entry sessionMemoEntry, found, answered bool) {
	if local, ok := memo.getLocal(key, ttl, now); ok {
		if local.absent {
			return sessionMemoEntry{}, false, true
		}
		if now.Sub(local.shared) >= ttl/2 {
			memo.keepShared(local, ttl, now)
		}
		return local, true, true
	}
	encoded, found, answered := sessiontelemetry.LookupSessionMemo(memo.name, key.shared(), ttl)
	var shared sharedSessionMemo
	if !found || json.Unmarshal(encoded, &shared) != nil {
		return sessionMemoEntry{}, false, answered
	}
	return memo.putShared(key, shared, ttl, now), true, true
}

// putShared keeps an entry of the shared state store here too, and returns it.
func (memo *sessionMemo) putShared(key sessionMemoKey, shared sharedSessionMemo, ttl time.Duration, now time.Time) sessionMemoEntry {
	memo.putLocal(key, shared.Value, shared.Model, ttl, now)
	memo.mu.Lock()
	defer memo.mu.Unlock()
	if element, ok := memo.entries[key]; ok && shared.Since > 0 {
		element.Value.(*sessionMemoEntry).since = time.UnixMicro(shared.Since)
	}
	return sessionMemoEntry{key: key, value: shared.Value, model: shared.Model, expires: now.Add(ttl)}
}

// putAbsent remembers here that the shared state store has nothing for key,
// for as long as an entry is kept, without displacing a live entry.
func (memo *sessionMemo) putAbsent(key sessionMemoKey, ttl time.Duration, now time.Time) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	if element, ok := memo.entries[key]; ok {
		entry := element.Value.(*sessionMemoEntry)
		if !entry.absent && !entry.expires.Before(now) {
			return
		}
		memo.bytes -= entry.size()
		entry.value, entry.model, entry.absent, entry.unwritten = "", "", true, false
		entry.expires, entry.since, entry.shared = now.Add(ttl), now, now
		memo.bytes += entry.size()
		memo.order.MoveToFront(element)
	} else {
		entry := &sessionMemoEntry{key: key, expires: now.Add(ttl), since: now, shared: now, absent: true}
		memo.entries[key] = memo.order.PushFront(entry)
		memo.bytes += entry.size()
	}
	memo.evictLocked(now)
}

// keepShared has the shared state store keep its copy of entry for another
// ttl. Only a read of the store does so otherwise, and a Router that has an
// entry of its own reads that: without this the store's copy would run out
// while the session goes on, and the next Router to serve the session would
// know nothing of the entry. The store is written to behind the request, so a
// long history costs it nothing.
func (memo *sessionMemo) keepShared(entry sessionMemoEntry, ttl time.Duration, now time.Time) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	element, ok := memo.entries[entry.key]
	if !ok || now.Sub(element.Value.(*sessionMemoEntry).shared) < ttl/2 {
		return // dropped, or another request of the session was first
	}
	stored := element.Value.(*sessionMemoEntry)
	stored.shared, stored.unwritten = now, false
	memo.due = append(memo.due, sessionMemoRenewal{entry: entry, ttl: ttl, at: now})
	if !memo.keeping {
		memo.keeping = true
		go memo.keepDue()
	}
}

// keepDue keeps the shared copies that are due until none is left.
func (memo *sessionMemo) keepDue() {
	for {
		memo.mu.Lock()
		if len(memo.due) == 0 {
			memo.due, memo.keeping = nil, false
			memo.mu.Unlock()
			return
		}
		next := memo.due[0]
		memo.due = memo.due[1:]
		memo.mu.Unlock()
		if memo.keep(next.entry, next.ttl) {
			memo.keepAgain(next)
		}
	}
}

// keep has the shared state store keep its copy of entry for another ttl, or
// take the entry when it has none. failed is as KeepSessionMemo reports it.
func (memo *sessionMemo) keep(entry sessionMemoEntry, ttl time.Duration) (failed bool) {
	encoded, err := json.Marshal(sharedSessionMemo{Value: entry.value, Model: entry.model, Since: entry.since.UnixMicro()})
	return err == nil && sessiontelemetry.KeepSessionMemo(memo.name, entry.key.shared(), encoded, entry.since, ttl)
}

// keepAgain makes a write or renewal the shared state store failed due again:
// a renewal after an eighth of the ttl, since the store's copy has up to half a
// ttl left and so gets three more tries before it runs out, and a first write
// after sessionMemoRewrite. A store that stays down is not asked for every key
// of a long history at every request.
func (memo *sessionMemo) keepAgain(failed sessionMemoRenewal) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	element, ok := memo.entries[failed.entry.key]
	if !ok {
		return
	}
	// An entry written since then has a newer copy in the store.
	if entry := element.Value.(*sessionMemoEntry); entry.shared.Equal(failed.at) {
		again := failed.ttl / 8
		if failed.entry.unwritten {
			again = min(again, sessionMemoRewrite)
		}
		entry.shared = failed.at.Add(again - failed.ttl/2)
		entry.unwritten = failed.entry.unwritten
	}
}

// getLatest returns the later of this Router's entry for key and the shared
// state store's, for a memo whose value changes as its session goes on:
// another Router may have stored a later value since this one kept its copy.
// later reports whether a value is later than another, and the shared entry
// wins a tie. Only the entry returned is kept for another ttl: a later shared
// entry replaces this Router's copy, so reads never keep a stale copy alive.
func (memo *sessionMemo) getLatest(key sessionMemoKey, ttl time.Duration, now time.Time, later func(value, than string) bool) (sessionMemoEntry, bool) {
	local, hasLocal := memo.peekLocal(key, now)
	encoded, found := sessiontelemetry.GetSessionMemo(memo.name, key.shared(), ttl)
	var shared sharedSessionMemo
	found = found && json.Unmarshal(encoded, &shared) == nil
	if hasLocal && (!found || later(local.value, shared.Value)) {
		if entry, ok := memo.getLocal(key, ttl, now); ok {
			return entry, true
		}
	}
	if !found {
		return sessionMemoEntry{}, false
	}
	return memo.putShared(key, shared, ttl, now), true
}

// storedFirst has getLatest return the shared state store's entry when there
// is one, for a memo whose entry another Router may change. This Router's own
// stands in for an entry the store does not have or cannot give.
func storedFirst(string, string) bool { return false }

// getStored returns the entry for key as the shared state store holds it, for
// a memo whose entry another Router may change or drop: when a store answers,
// its entry is the memo's, and its miss forgets this Router's copy too. A copy
// whose write the store failed is first written again, unless another Router
// stored or dropped the entry since. Only without a store's answer does this
// Router read its own copy.
func (memo *sessionMemo) getStored(key sessionMemoKey, ttl time.Duration, now time.Time) (sessionMemoEntry, bool) {
	entry, found, _ := memo.readStored(key, ttl, now)
	return entry, found
}

// getStoredFor is getStored for a request that reads the entry more than once:
// it asks the store the first time, and then reads this Router's copy, which
// that read and the request's own writes keep up to date.
func (memo *sessionMemo) getStoredFor(ctx *RequestContext, key sessionMemoKey, ttl time.Duration, now time.Time) (sessionMemoEntry, bool) {
	read := memo.name + "\x00" + key.shared()
	if ctx.memosRead[read] {
		return memo.getLocal(key, ttl, now)
	}
	entry, found, answered := memo.readStored(key, ttl, now)
	if answered {
		if ctx.memosRead == nil {
			ctx.memosRead = make(map[string]bool)
		}
		ctx.memosRead[read] = true
	}
	return entry, found
}

func (memo *sessionMemo) readStored(key sessionMemoKey, ttl time.Duration, now time.Time) (entry sessionMemoEntry, found, answered bool) {
	encoded, found, answered := sessiontelemetry.LookupSessionMemo(memo.name, key.shared(), ttl)
	if answered && !found {
		if local, ok := memo.peekLocal(key, now); ok && local.unwritten {
			if answered = !memo.keep(local, ttl); answered {
				encoded, found, answered = sessiontelemetry.LookupSessionMemo(memo.name, key.shared(), ttl)
			}
		}
	}
	if !answered {
		entry, found = memo.getLocal(key, ttl, now)
		return entry, found, false
	}
	var shared sharedSessionMemo
	if !found || json.Unmarshal(encoded, &shared) != nil {
		memo.dropLocal(key)
		return sessionMemoEntry{}, false, true
	}
	return memo.putShared(key, shared, ttl, now), true, true
}

func (memo *sessionMemo) getLocal(key sessionMemoKey, ttl time.Duration, now time.Time) (sessionMemoEntry, bool) {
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

// peekLocal returns this Router's entry for key as it is, without keeping it
// any longer.
func (memo *sessionMemo) peekLocal(key sessionMemoKey, now time.Time) (sessionMemoEntry, bool) {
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
	return *entry, true
}

// drop forgets the entry for key, here and in the shared state store.
func (memo *sessionMemo) drop(key sessionMemoKey) {
	since, ok := memo.dropLocal(key)
	if !ok {
		since = time.Now()
	}
	sessiontelemetry.DropSessionMemo(memo.name, key.shared(), since)
}

// dropLocal forgets this Router's entry for key, and returns when it was
// remembered.
func (memo *sessionMemo) dropLocal(key sessionMemoKey) (since time.Time, ok bool) {
	memo.mu.Lock()
	defer memo.mu.Unlock()
	element, ok := memo.entries[key]
	if !ok {
		return time.Time{}, false
	}
	memo.remove(element)
	return element.Value.(*sessionMemoEntry).since, true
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
	return memoScopeOf(ctx, ctx.SessionID)
}

func memoScopeOf(ctx *RequestContext, sessionID string) string {
	sum := sha256.Sum256([]byte(extractUserID(ctx) + "\x00" + sessionID))
	return hex.EncodeToString(sum[:16])
}

// sessionMemoScopes are the scopes a reply's entries are remembered in: its
// session's and, when a Responses client names no session and the response is
// stored, that of the chain it begins. Such a client may go on by sending its
// conversation again or by the response's id.
func sessionMemoScopes(ctx *RequestContext) []string {
	scope := sessionMemoScope(ctx)
	if scope == "" {
		return nil
	}
	if state := ctx.ResponseObjectState; state != nil && state.ShouldStore && ctx.SessionProvenance == SessionProvenanceMessageHash {
		return []string{scope, memoScopeOf(ctx, state.SessionTrackingID)}
	}
	return []string{scope}
}

// newestReply is the index of the first message of the newest reply in a
// history: the assistant messages before whatever the client sent last, such
// as the results of the reply's tool calls.
func newestReply(messages []llmprotocol.Message) int {
	index := len(messages)
	for index > 0 && messages[index-1].Role != llmprotocol.RoleAssistant {
		index--
	}
	for index > 0 && messages[index-1].Role == llmprotocol.RoleAssistant {
		index--
	}
	return index
}

// sessionMemoTTL is how long a session keeps an entry unused: a day, as its
// protection state lives, or protection's idle timeout when that is longer.
// The idle timeout says when a session's next instruction weighs its model
// anew, not when its loops are over.
func (r *OpenAIRouter) sessionMemoTTL() time.Duration {
	if r == nil || r.Config == nil || r.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds == nil {
		return sessionMemoMinTTL
	}
	return max(sessionMemoMinTTL, time.Duration(*r.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds)*time.Second)
}
