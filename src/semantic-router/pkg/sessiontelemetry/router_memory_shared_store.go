package sessiontelemetry

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/redis/go-redis/v9"
)

// RouterSessionStateStore is an optional shared backing store for protection state.
type RouterSessionStateStore interface {
	Load(sessionID string) (RouterSessionSnapshot, bool, error)
	Save(snapshot RouterSessionSnapshot, ttl time.Duration) error
	Close() error
}

// RedisRouterSessionStoreConfig configures shared session protection state.
type RedisRouterSessionStoreConfig struct {
	Address   string
	Password  string
	Database  int
	Timeout   time.Duration
	TTL       time.Duration
	KeyPrefix string
}

type redisRouterSessionStore struct {
	client    redis.UniversalClient
	timeout   time.Duration
	ttl       time.Duration
	keyPrefix string
	seen      seenStates
}

// Version 2 binds persisted snapshots to RoutingSessionKey's escaped identity
// components. Unversioned snapshots used ambiguous raw IDs and cannot be reused.
const redisRouterSessionEncodingVersion = 2

type redisRouterSessionEnvelope struct {
	Version  int                   `json:"version"`
	Snapshot RouterSessionSnapshot `json:"snapshot"`
}

// RouterSessionStateStoreSlot owns one store generation and leases individual
// Load/Save operations. Retirement prevents new leases, waits for in-flight
// operations, and closes the store exactly once.
type RouterSessionStateStoreSlot struct {
	store      RouterSessionStateStore
	mu         sync.Mutex
	operations sync.WaitGroup
	retired    bool
	retiredCh  chan struct{}
	closeOnce  sync.Once
	closeErr   error
}

var (
	routerSessionStoreMu sync.RWMutex
	routerSessionStore   *RouterSessionStateStoreSlot
)

// NewRedisRouterSessionStateStore creates a bounded-time Redis state store.
func NewRedisRouterSessionStateStore(
	config RedisRouterSessionStoreConfig,
) (RouterSessionStateStore, error) {
	if config.Address == "" {
		return nil, fmt.Errorf("redis router session store address is required")
	}
	timeout := config.storeTimeout()
	return NewRedisRouterSessionStateStoreWithClient(redis.NewClient(&redis.Options{
		Addr:         config.Address,
		Password:     config.Password,
		DB:           config.Database,
		DialTimeout:  timeout,
		ReadTimeout:  timeout,
		WriteTimeout: timeout,
	}), config)
}

// storeTimeout is how long one call to the store may take.
func (config RedisRouterSessionStoreConfig) storeTimeout() time.Duration {
	if config.Timeout <= 0 {
		return 50 * time.Millisecond
	}
	return config.Timeout
}

// NewRedisRouterSessionStateStoreWithClient creates the state store on a
// client the caller built, such as one of global.stores.redis, which may
// follow a Sentinel primary. config's connection fields are not used; the
// store owns client and closes it.
func NewRedisRouterSessionStateStoreWithClient(
	client redis.UniversalClient,
	config RedisRouterSessionStoreConfig,
) (RouterSessionStateStore, error) {
	if client == nil {
		return nil, fmt.Errorf("redis router session store client is required")
	}
	timeout := config.storeTimeout()
	prefix := config.KeyPrefix
	if prefix == "" {
		prefix = "vsr:router-session:v1:"
	}
	client.AddHook(&storeRest{client: client, timeout: timeout, every: storeRestFor})
	return &redisRouterSessionStore{client: client, timeout: timeout, ttl: config.TTL, keyPrefix: prefix}, nil
}

// NewRouterSessionStateStoreSlot creates an unpublished, generation-owned
// store slot. A nil store has no slot.
func NewRouterSessionStateStoreSlot(store RouterSessionStateStore) *RouterSessionStateStoreSlot {
	if store == nil {
		return nil
	}
	return &RouterSessionStateStoreSlot{
		store:     store,
		retiredCh: make(chan struct{}),
	}
}

func (s *RouterSessionStateStoreSlot) acquire() (RouterSessionStateStore, func(), bool) {
	if s == nil {
		return nil, nil, false
	}
	s.mu.Lock()
	if s.retired {
		s.mu.Unlock()
		return nil, nil, false
	}
	s.operations.Add(1)
	store := s.store
	s.mu.Unlock()
	return store, s.operations.Done, true
}

// RetireAndClose prevents new operation leases, waits for existing operations,
// and closes the owned store exactly once.
func (s *RouterSessionStateStoreSlot) RetireAndClose() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	if !s.retired {
		s.retired = true
		close(s.retiredCh)
	}
	s.mu.Unlock()
	s.operations.Wait()
	s.closeOnce.Do(func() {
		s.closeErr = s.store.Close()
	})
	return s.closeErr
}

// SetRouterSessionStateStore swaps the optional shared store and closes the
// previous one. It is intended for standalone callers and tests. Router
// generations use PublishRouterSessionStateStore so retirement, rather than
// publication, owns resource cleanup.
func SetRouterSessionStateStore(store RouterSessionStateStore) {
	next := NewRouterSessionStateStoreSlot(store)
	routerSessionStoreMu.Lock()
	previous := routerSessionStore
	if previous != nil && previous.store == store {
		routerSessionStoreMu.Unlock()
		return
	}
	routerSessionStore = next
	routerSessionStoreMu.Unlock()
	if previous != nil {
		_ = previous.RetireAndClose()
	}
}

// PublishRouterSessionStateStore makes a generation-owned store current
// without closing the previous generation's store. The retiring router closes
// its store after all of its leases have drained.
func PublishRouterSessionStateStore(store *RouterSessionStateStoreSlot) {
	routerSessionStoreMu.Lock()
	routerSessionStore = store
	routerSessionStoreMu.Unlock()
}

// UnpublishRouterSessionStateStore clears store only when it is still current.
// This prevents a retiring generation from clearing a newer generation's
// published store.
func UnpublishRouterSessionStateStore(store *RouterSessionStateStoreSlot) {
	if store == nil {
		return
	}
	routerSessionStoreMu.Lock()
	if routerSessionStore == store {
		routerSessionStore = nil
	}
	routerSessionStoreMu.Unlock()
}

func acquireCurrentRouterSessionStateStore() (RouterSessionStateStore, func(), bool) {
	routerSessionStoreMu.RLock()
	store := routerSessionStore
	if store == nil {
		routerSessionStoreMu.RUnlock()
		return nil, nil, false
	}
	stateStore, release, acquired := store.acquire()
	routerSessionStoreMu.RUnlock()
	return stateStore, release, acquired
}

func persistRouterSessionState(sessionID string) {
	if sessionID == "" {
		return
	}
	store, release, acquired := acquireCurrentRouterSessionStateStore()
	if !acquired {
		return
	}
	defer release()
	// Write what this Router just recorded. Reading the session as others see it
	// here would drop that for a later turn another Router has stored.
	snapshot, ok, _ := routerSessionSnapshot(sessionID, time.Now(), true, false)
	if !ok {
		return
	}
	saveRouterSessionSnapshot(store, snapshot)
}

// Reconcile the live cache independently of the store's write contract.
// Atomic stores receive the original contribution. Plain stores need the
// entire reconciled snapshot, even if the entry was evicted during Load.
func persistFirstDecision(store RouterSessionStateStore, entry *routerSessionState, decision RouterSessionSnapshot) {
	now := time.Now()
	shared, found, _ := loadRouterSessionFromStore(store, decision.SessionID, now, false)
	_, atomicMerge := store.(RouterSessionStateMerger)
	s := globalRouterSessionMemory
	s.mu.Lock()
	current := s.sessions[decision.SessionID]
	live := decision
	if current == entry {
		if found {
			live, _ = s.hydrateLocked(shared, now)
		} else if !atomicMerge {
			live = current.snapshotLocked(max(0, now.Sub(current.lastSeen)))
		}
	}
	s.mu.Unlock()

	if !atomicMerge {
		switch {
		case current == entry:
			decision = live
		case current != nil:
			return // A replacement entry owns the whole-snapshot write.
		case found:
			decision = mergeRouterSessionSnapshots(shared, decision)
		}
	}
	saveRouterSessionSnapshot(store, decision)
}

func saveRouterSessionSnapshot(store RouterSessionStateStore, snapshot RouterSessionSnapshot) {
	// A store that can merge keeps concurrent writers' facts; the plain Save
	// path is the fallback for stores without that capability.
	if merger, ok := store.(RouterSessionStateMerger); ok {
		if err := merger.Merge(snapshot, routerMemoryTTL); err != nil {
			warnStoreFailed("session_state_merge_failed", err, map[string]interface{}{"session_id": snapshot.SessionID})
		}
		return
	}
	_ = store.Save(snapshot, routerMemoryTTL)
}

func loadSharedRouterSessionSnapshotMode(sessionID string, now time.Time, hydrate bool) (snapshot RouterSessionSnapshot, found, answered bool) {
	store, release, acquired := acquireCurrentRouterSessionStateStore()
	if !acquired {
		return RouterSessionSnapshot{}, false, false
	}
	defer release()
	return loadRouterSessionFromStore(store, sessionID, now, hydrate)
}

// loadRouterSessionFromStore reads a session from store. answered is false when
// the store failed the read, which says nothing about the session.
func loadRouterSessionFromStore(store RouterSessionStateStore, sessionID string, now time.Time, hydrate bool) (snapshot RouterSessionSnapshot, found, answered bool) {
	snapshot, found, err := store.Load(sessionID)
	if err != nil || !found {
		return RouterSessionSnapshot{}, false, err == nil
	}
	if snapshot.SessionID != sessionID {
		return RouterSessionSnapshot{}, false, true
	}
	if now.IsZero() {
		now = time.Now()
	}
	idleFor := now.Sub(snapshot.LastSeen)
	if idleFor < 0 {
		idleFor = 0
	}
	if idleFor > routerMemoryTTL {
		return RouterSessionSnapshot{}, false, true
	}
	snapshot.IdleFor = idleFor
	snapshot.CurrentCandidate = cloneSessionCandidate(snapshot.CurrentCandidate)
	snapshot.ModelTurns = cloneIntMap(snapshot.ModelTurns)
	snapshot.LastPolicy = clonePolicyMap(snapshot.LastPolicy)
	snapshot.RecentOutcomes = cloneTurnOutcomes(snapshot.RecentOutcomes)
	snapshot.SwitchTimestamps = cloneInt64Slice(snapshot.SwitchTimestamps)
	snapshot.LastCacheReceipt = cloneCacheReceipt(snapshot.LastCacheReceipt)
	if hydrate {
		snapshot, _ = hydrateRouterSessionSnapshot(snapshot, now)
	}
	return snapshot, true, true
}

// newerSharedRouterSessionSnapshot is the shared store's snapshot of the
// session when another Router recorded a turn after this one last did, so a
// session whose requests reach several Routers holds the step its last turn
// was served with. An answer that settles late adds usage without a later turn
// or time, so higher token totals count as newer too, and so does the later
// cache receipt that RecordCacheRead leaves. With mutate the snapshot
// goes into this Router's entry, and the result also holds what this Router
// recorded alone, such as a turn during the read or the outcome window of its
// policy.
func newerSharedRouterSessionSnapshot(local RouterSessionSnapshot, now time.Time, mutate bool) (shared RouterSessionSnapshot, newer, answered bool) {
	shared, found, answered := loadSharedRouterSessionSnapshotMode(local.SessionID, now, false)
	later := shared.TurnCount > local.TurnCount || shared.LastSeen.After(local.LastSeen)
	moreUsage := shared.CumulativePromptTokens > local.CumulativePromptTokens || shared.CumulativeCompletionTokens > local.CumulativeCompletionTokens
	if !found || (!later && !moreUsage && !laterCacheReceipt(shared, local)) {
		return RouterSessionSnapshot{}, false, answered
	}
	switch {
	case mutate:
		s := globalRouterSessionMemory
		s.mu.Lock()
		shared, _ = s.hydrateLocked(shared, now)
		s.mu.Unlock()
	case !later:
		// This Router's turn can be the later one, so only the facts are added to it.
		shared = mergeRouterSessionSnapshots(shared, local)
		shared.IdleFor = local.IdleFor
	}
	return shared, true, true
}

// A cold read can finish after a local turn. Recheck under the lock and
// return the live state, plus the untrimmed local evidence for as-of reads.
func hydrateRouterSessionSnapshot(shared RouterSessionSnapshot, now time.Time) (RouterSessionSnapshot, []TurnOutcome) {
	s := globalRouterSessionMemory
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.hydrateLocked(shared, now)
}

// A dispatch outranks a usage-only model, which outranks an empty entry.
// Compare like owners by when the model was selected, keeping local ties.
// The shared format only supplies LastSeen as an estimate of selection time.
func hydrationOwner(shared, local RouterSessionSnapshot, modelAt time.Time) (RouterSessionSnapshot, time.Time) {
	rank := func(v RouterSessionSnapshot) int {
		switch {
		case v.CurrentModel == "":
			return 0
		case v.TurnCount == 0:
			return 1
		default:
			return 2
		}
	}
	sr, lr := rank(shared), rank(local)
	if sr > lr || (sr == lr && shared.LastSeen.After(modelAt)) {
		return shared, shared.LastSeen
	}
	return local, modelAt
}

func (s *routerSessionMemoryStore) hydrateLocked(shared RouterSessionSnapshot, now time.Time) (RouterSessionSnapshot, []TurnOutcome) {
	st := s.sessions[shared.SessionID]
	if st == nil || now.Sub(st.lastSeen) > routerMemoryTTL || shared.LastSeen.Sub(st.lastSeen) > routerMemoryTTL {
		s.replaceSessionLocked(shared, now, shared.LastSeen)
		return shared, nil
	}
	local := st.snapshotLocked(max(0, now.Sub(st.lastSeen)))
	if local.LastSeen.Sub(shared.LastSeen) > routerMemoryTTL {
		return local, local.RecentOutcomes
	}

	owner, modelAt := hydrationOwner(shared, local, st.modelAt)
	if local.OutcomeWindowSize > 0 {
		shared.OutcomeWindowSize = local.OutcomeWindowSize
		shared.OutcomeWindowTTLSeconds = local.OutcomeWindowTTLSeconds
	}
	lastSeen := laterTime(shared.LastSeen, local.LastSeen)
	merged := mergeRouterSessionFacts(shared, local, owner, laterTime(now, lastSeen))
	// Accounting belongs to usage, independently of the selected dispatch.
	merged.LastCacheAccountingSource = local.LastCacheAccountingSource
	if merged.LastCacheAccountingSource == "" || (shared.LastCacheAccountingSource != "" && shared.LastSeen.After(local.LastSeen)) {
		merged.LastCacheAccountingSource = shared.LastCacheAccountingSource
	}
	merged.LastSeen = lastSeen
	merged.IdleFor = max(0, now.Sub(lastSeen))
	merged.RecentOutcomes = trimTurnOutcomes(merged.RecentOutcomes, merged.OutcomeWindowSize)
	s.replaceSessionLocked(merged, now, modelAt)
	return merged, local.RecentOutcomes
}

// replaceSessionLocked sets the session's entry to the snapshot. Open
// reservations are local only, so no snapshot carries them: the entry's are
// kept. Callers must hold s.mu.
func (s *routerSessionMemoryStore) replaceSessionLocked(snapshot RouterSessionSnapshot, now, modelAt time.Time) {
	s.evictExpiredLocked(now)
	st := s.sessionLocked(snapshot.SessionID, now)
	modelTurns := cloneIntMap(snapshot.ModelTurns)
	if modelTurns == nil {
		modelTurns = make(map[string]int)
	}
	*st = routerSessionState{
		sessionID:                       snapshot.SessionID,
		userID:                          snapshot.UserID,
		currentModel:                    snapshot.CurrentModel,
		modelAt:                         modelAt,
		currentCandidate:                cloneSessionCandidate(snapshot.CurrentCandidate),
		lastSeen:                        snapshot.LastSeen,
		lastSwitchAt:                    snapshot.LastSwitchAt,
		switchTimestamps:                cloneInt64Slice(snapshot.SwitchTimestamps),
		outcomeWindowSize:               snapshot.OutcomeWindowSize,
		outcomeWindowTTL:                time.Duration(snapshot.OutcomeWindowTTLSeconds) * time.Second,
		turnCount:                       snapshot.TurnCount,
		switchCount:                     snapshot.SwitchCount,
		modelTurns:                      modelTurns,
		userTurnCount:                   snapshot.UserTurnCount,
		lastReleaseUserTurn:             snapshot.LastReleaseUserTurn,
		cumulativePrompt:                snapshot.CumulativePromptTokens,
		cumulativeCached:                snapshot.CumulativeCachedTokens,
		cumulativeCacheWrite:            snapshot.CumulativeCacheWriteTokens,
		cumulativeEstimatedCached:       snapshot.CumulativeEstimatedCachedTokens,
		cumulativeCompletion:            snapshot.CumulativeCompletionTokens,
		cumulativeCost:                  snapshot.CumulativeCost,
		cumulativeEstimatedCacheSavings: snapshot.CumulativeEstimatedCacheSavings,
		activeToolLoop:                  snapshot.ActiveToolLoop,
		lastDecisionName:                snapshot.LastDecisionName,
		lastDecisionReason:              snapshot.LastDecisionReason,
		lastCacheAccountingSource:       snapshot.LastCacheAccountingSource,
		lastPolicy:                      clonePolicyMap(snapshot.LastPolicy),
		decisionTurn:                    snapshot.DecisionTurn,
		recentOutcomes:                  cloneTurnOutcomes(snapshot.RecentOutcomes),
		lastCacheReceipt:                cloneCacheReceipt(snapshot.LastCacheReceipt),
		reservations:                    st.reservations,
		reservedTokens:                  st.reservedTokens,
	}
}

func (s *redisRouterSessionStore) Load(sessionID string) (RouterSessionSnapshot, bool, error) {
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	key := s.keyPrefix + sessionID
	payload, err := s.client.Get(ctx, key).Bytes()
	if errors.Is(err, redis.Nil) {
		s.seen.put(key, "")
		return RouterSessionSnapshot{}, false, nil
	}
	if err != nil {
		return RouterSessionSnapshot{}, false, err
	}
	snapshot, found, err := decodeRedisRouterSessionSnapshot(payload, sessionID)
	if found {
		s.seen.put(key, string(payload))
	}
	return snapshot, found, err
}

func decodeRedisRouterSessionSnapshot(payload []byte, sessionID string) (RouterSessionSnapshot, bool, error) {
	var envelope struct {
		Version  int             `json:"version"`
		Snapshot json.RawMessage `json:"snapshot"`
	}
	if err := json.Unmarshal(payload, &envelope); err != nil {
		return RouterSessionSnapshot{}, false, err
	}
	if envelope.Version != redisRouterSessionEncodingVersion || len(envelope.Snapshot) == 0 {
		return RouterSessionSnapshot{}, false, nil
	}
	var snapshot RouterSessionSnapshot
	if err := json.Unmarshal(envelope.Snapshot, &snapshot); err != nil {
		return RouterSessionSnapshot{}, false, err
	}
	if sessionID == "" || snapshot.SessionID != sessionID {
		return RouterSessionSnapshot{}, false, nil
	}
	return snapshot, true, nil
}

// encodeRedisRouterSessionSnapshot is the write side of the store codec. Save
// and Merge must write the same envelope that Load accepts.
func encodeRedisRouterSessionSnapshot(snapshot RouterSessionSnapshot) ([]byte, error) {
	return json.Marshal(redisRouterSessionEnvelope{
		Version:  redisRouterSessionEncodingVersion,
		Snapshot: snapshot,
	})
}

func (s *redisRouterSessionStore) Save(snapshot RouterSessionSnapshot, ttl time.Duration) error {
	payload, err := encodeRedisRouterSessionSnapshot(snapshot)
	if err != nil {
		return err
	}
	ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
	defer cancel()
	if s.ttl > 0 {
		ttl = s.ttl
	}
	return s.client.Set(ctx, s.keyPrefix+snapshot.SessionID, payload, ttl).Err()
}

// redisMergeAttempts bounds the optimistic-concurrency retries.
const redisMergeAttempts = 4

// Merge folds the local snapshot into the stored one under a compare-and-swap,
// so two replicas that loaded the same session cannot overwrite each other. It
// starts from the state this Router last saw in the store, so it takes one call
// unless another Router has written since, and one more each time one has.
func (s *redisRouterSessionStore) Merge(local RouterSessionSnapshot, ttl time.Duration) error {
	if local.SessionID == "" {
		return nil
	}
	if s.ttl > 0 {
		ttl = s.ttl
	}
	key := s.keyPrefix + local.SessionID
	stored := s.seen.get(key)
	for range redisMergeAttempts {
		merged := local
		if stored != "" {
			var err error
			if merged, err = mergeStoredSnapshot([]byte(stored), local); err != nil {
				return err
			}
		}
		payload, err := encodeRedisRouterSessionSnapshot(merged)
		if err != nil {
			return err
		}
		ctx, cancel := context.WithTimeout(context.Background(), s.timeout)
		current, err := replaceState.Run(ctx, s.client, []string{key}, stored, payload, ttl.Milliseconds()).Text()
		cancel()
		if errors.Is(err, redis.Nil) {
			s.seen.put(key, string(payload))
			return nil
		}
		if err != nil {
			return err
		}
		stored = current
	}
	return errStateContended
}

var errStateContended = errors.New("other Routers kept changing the stored session state")

// replaceState writes a session's state where the store still holds the one it
// was merged with, "" for none, and otherwise returns the one it holds.
var replaceState = redis.NewScript(`
local stored = redis.call("GET", KEYS[1]) or ""
if stored ~= ARGV[1] then return stored end
redis.call("SET", KEYS[1], ARGV[2], "PX", ARGV[3])
return false
`)

// seenStatesKept is of how many sessions, at least, a Router remembers the
// stored state between a request's read and its writes. It keeps twice as many
// at most. A state that it no longer has costs the next write one call more.
const seenStatesKept = 1024

// seenStates are the states this Router last read from the store or wrote
// there, by key, as they are stored.
type seenStates struct {
	mu            sync.Mutex
	recent, older map[string]string
}

func (s *seenStates) get(key string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if state, ok := s.recent[key]; ok {
		return state
	}
	return s.older[key]
}

func (s *seenStates) put(key, state string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.recent == nil || len(s.recent) >= seenStatesKept {
		s.recent, s.older = make(map[string]string), s.recent
	}
	s.recent[key] = state
}

func (s *redisRouterSessionStore) Close() error {
	return s.client.Close()
}
