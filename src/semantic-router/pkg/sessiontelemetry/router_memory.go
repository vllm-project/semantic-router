package sessiontelemetry

import (
	"encoding/json"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelpricing"
)

const routerMemoryTTL = 24 * time.Hour

// maxRouterSessions caps the number of sessions tracked by the router-owned
// memory store so memory stays bounded under high session cardinality (session
// IDs are derived from message content, so distinct conversations create
// distinct entries). Mirrors last_model.go's maxLastModelSessions. It is a var
// (not a const) so tests can exercise the eviction path without inserting tens
// of thousands of entries.
var maxRouterSessions = 50_000

// RouterSessionSnapshot is the router-owned, model-independent memory for a
// session. It is intentionally about routing state, not prompt-visible user
// memory.
type RouterSessionSnapshot struct {
	SessionID string
	UserID    string

	CurrentModel     string
	CurrentCandidate *config.ModelRef `json:"current_candidate,omitempty"`
	LastSeen         time.Time
	IdleFor          time.Duration
	// LastSwitchAt is the time of the most recent model change; zero when the
	// session has never switched.
	LastSwitchAt time.Time `json:"last_switch_at,omitempty"`
	// SwitchTimestamps are the recent model-change times in unix millis,
	// pruned by the session's evidence-window TTL. The gate counts switches
	// inside its configured window from these.
	SwitchTimestamps        []int64 `json:"switch_timestamps,omitempty"`
	OutcomeWindowSize       int     `json:"outcome_window_size,omitempty"`
	OutcomeWindowTTLSeconds int     `json:"outcome_window_ttl_seconds,omitempty"`

	TurnCount   int
	SwitchCount int
	ModelTurns  map[string]int
	// UserTurnCount counts committed requests outside a tool loop, so it moves
	// with user input rather than with tool hops or client-side history edits.
	UserTurnCount       int `json:"user_turn_count,omitempty"`
	LastReleaseUserTurn int `json:"last_release_user_turn,omitempty"`

	CumulativePromptTokens          int64
	CumulativeCachedTokens          int64
	CumulativeCacheWriteTokens      int64
	CumulativeEstimatedCachedTokens int64
	CumulativeCompletionTokens      int64
	CumulativeCost                  float64
	CumulativeEstimatedCacheSavings float64

	ActiveToolLoop            bool
	LastDecisionName          string
	LastDecisionReason        string
	LastCacheAccountingSource string
	LastPolicy                map[string]interface{}
	// DecisionTurn is the user turn, counted from one, of the request that
	// set LastDecisionName; tool continuations count as the turn that started
	// them. Zero is unknown.
	DecisionTurn int `json:"decision_turn,omitempty"`

	RecentOutcomes []TurnOutcome `json:"recent_outcomes,omitempty"`

	// LastCacheReceipt is the latest response's usage, which prices the
	// prompt cache a model switch would throw away.
	LastCacheReceipt *modelpricing.Receipt `json:"last_cache_receipt,omitempty"`
}

// SessionDecisionParams records the pre-dispatch policy result for one session
// turn. Usage and response-side costs are attached later by RecordSessionUsage.
type SessionDecisionParams struct {
	SessionID         string
	UserID            string
	PreviousModel     string
	SelectedModel     string
	SelectedCandidate *config.ModelRef
	DecisionName      string
	TurnIndex         int
	// DecisionTurn is RouterSessionSnapshot.DecisionTurn for this request.
	DecisionTurn   int
	ActiveToolLoop bool
	UserTurn       bool
	Released       bool
	Policy         map[string]interface{}
	Timestamp      time.Time
}

// SessionUsageParams records response-side usage into router-owned session
// memory. Costs are in the pricing currency selected by the router config.
type SessionUsageParams struct {
	SessionID                   string
	Model                       string
	PromptTokens                int
	CachedPromptTokens          int
	CacheWriteTokens            int
	CacheWrite5mTokens          int
	CacheWrite1hTokens          int
	EstimatedCachedPromptTokens int
	CompletionTokens            int
	Cost                        float64
	EstimatedCacheSavings       float64
	CacheAccountingSource       string
	// CacheReported is true when the backend reported cache reads or writes.
	CacheReported bool
	// CacheReadsOnly is true when it reported cache reads but no cache-write
	// count (prefix caching): the prompt it served is then cached. The receipt
	// keeps it only once the backend has shown that it caches (see
	// showsCacheReads).
	CacheReadsOnly bool
	// Apart marks the usage of a request held under a key of its own in the
	// session, such as a side request's. It counts in the session's usage but
	// neither sets the session's model nor replaces its receipt.
	Apart     bool
	Timestamp time.Time
	// Reservation, when set, is the ReserveSessionTokens id this usage settles.
	// It is closed under the same lock that records the usage.
	Reservation uint64
}

type routerSessionState struct {
	sessionID string
	userID    string

	currentModel     string
	modelAt          time.Time // Local ownership time. Usage and reservations can advance lastSeen independently.
	currentCandidate *config.ModelRef
	lastSeen         time.Time
	lastSwitchAt     time.Time
	// switchTimestamps mirrors LastSwitchAt as a bounded series for the
	// oscillation guard's window-scoped count.
	switchTimestamps []int64

	turnCount   int
	switchCount int
	modelTurns  map[string]int

	userTurnCount       int
	lastReleaseUserTurn int

	cumulativePrompt                int64
	cumulativeCached                int64
	cumulativeCacheWrite            int64
	cumulativeEstimatedCached       int64
	cumulativeCompletion            int64
	cumulativeCost                  float64
	cumulativeEstimatedCacheSavings float64

	activeToolLoop            bool
	lastDecisionName          string
	lastDecisionReason        string
	lastCacheAccountingSource string
	lastPolicy                map[string]interface{}
	lastCacheReceipt          *modelpricing.Receipt
	decisionTurn              int

	recentOutcomes    []TurnOutcome
	outcomeWindowSize int
	outcomeWindowTTL  time.Duration

	// Open token reservations by id, and their sum. Local only: never in the
	// snapshot or the shared store.
	reservations   map[uint64]int64
	reservedTokens int64
}

type routerSessionMemoryStore struct {
	mu        sync.Mutex
	sessions  map[string]*routerSessionState
	nowFn     func() time.Time
	lastEvict time.Time
}

var globalRouterSessionMemory = &routerSessionMemoryStore{
	sessions: make(map[string]*routerSessionState),
	nowFn:    time.Now,
}

func cloneSessionCandidate(ref *config.ModelRef) *config.ModelRef {
	if ref == nil {
		return nil
	}
	copy := *ref
	if ref.UseReasoning != nil {
		enabled := *ref.UseReasoning
		copy.UseReasoning = &enabled
	}
	return &copy
}

// RecordSessionDecision updates router-owned session memory from the policy
// decision made before dispatching the request upstream.
func RecordSessionDecision(p SessionDecisionParams) {
	if p.SessionID == "" || p.SelectedModel == "" {
		return
	}
	RecordLastModel(p.SessionID, p.SelectedModel)

	s := globalRouterSessionMemory
	s.mu.Lock()

	now := p.Timestamp
	if now.IsZero() {
		now = s.nowFn()
	}
	s.evictExpiredLocked(now)
	st := s.sessionLocked(p.SessionID, now)
	firstDecision := st.turnCount == 0
	if p.UserID != "" {
		st.userID = p.UserID
	}
	previous := st.currentModel
	if previous == "" {
		previous = p.PreviousModel
	}
	if previous != "" && previous != p.SelectedModel {
		st.switchCount++
		st.lastSwitchAt = now
		_, windowTTL := st.windowPolicy()
		st.switchTimestamps = pruneSwitchTimestamps(append(st.switchTimestamps, now.UnixMilli()), windowTTL, now)
	}
	st.currentModel = p.SelectedModel
	st.modelAt = now
	st.currentCandidate = cloneSessionCandidate(p.SelectedCandidate)
	st.lastSeen = now
	if p.TurnIndex+1 > st.turnCount {
		st.turnCount = p.TurnIndex + 1
	} else {
		st.turnCount++
	}
	st.modelTurns[p.SelectedModel]++
	if p.UserTurn {
		st.userTurnCount++
		if p.Released {
			st.lastReleaseUserTurn = st.userTurnCount
		}
	}
	st.activeToolLoop = p.ActiveToolLoop
	st.lastDecisionName = p.DecisionName
	st.decisionTurn = p.DecisionTurn
	if p.Policy != nil {
		st.lastPolicy = clonePolicyMap(p.Policy)
		st.lastDecisionReason = policyDecisionReason(p.Policy)
	}

	if !firstDecision {
		s.mu.Unlock()
		persistRouterSessionState(p.SessionID)
		return
	}
	// Capture the first decision before eviction can remove it. Acquire
	// only the operation lease here; all shared I/O runs after unlocking.
	store, release, acquired := acquireCurrentRouterSessionStateStore()
	if !acquired {
		s.mu.Unlock()
		return
	}
	snapshot := st.snapshotLocked(0)
	s.mu.Unlock()
	defer release()
	persistFirstDecision(store, st, snapshot)
}

// RecordSessionUsage attaches response usage and cost to router-owned session
// memory. Flows without a dispatch decision (such as Looper) retain their last
// observed response model. Once RecordSessionDecision establishes ownership,
// responses must not change it: they can complete out of order.
func RecordSessionUsage(p SessionUsageParams) {
	if p.SessionID == "" {
		return
	}
	if p.Model == "" {
		ReleaseSessionTokens(p.SessionID, p.Reservation)
		return
	}
	// An answer often ends after another Router recorded the session's next turn.
	// Read that turn first, so this usage adds to its totals.
	_, _ = GetRouterSessionSnapshot(p.SessionID, p.Timestamp)
	s := globalRouterSessionMemory
	defer persistRouterSessionState(p.SessionID)
	var charge int64
	defer func() { settleShared(p.SessionID, p.Reservation, charge) }()
	s.mu.Lock()
	defer s.mu.Unlock()

	now := p.Timestamp
	if now.IsZero() {
		now = s.nowFn()
	}
	s.evictExpiredLocked(now)
	st := s.sessionLocked(p.SessionID, now)
	if st.turnCount == 0 && !p.Apart {
		st.currentModel = p.Model
		st.modelAt = now
	}
	// The turn another Router recorded can be later than this answer.
	st.lastSeen = laterTime(st.lastSeen, now)
	st.closeReservation(p.Reservation)
	usage := modelpricing.Normalize(modelpricing.Usage{
		PromptTokens:       p.PromptTokens,
		CachedInputTokens:  p.CachedPromptTokens,
		CacheWriteTokens:   p.CacheWriteTokens,
		CacheWrite5mTokens: p.CacheWrite5mTokens,
		CacheWrite1hTokens: p.CacheWrite1hTokens,
		CompletionTokens:   p.CompletionTokens,
	})
	charge = int64(usage.PromptTokens + usage.CompletionTokens)
	st.cumulativePrompt += int64(usage.PromptTokens)
	st.cumulativeCached += int64(usage.CachedInputTokens)
	st.cumulativeCacheWrite += int64(usage.CacheWriteTokens)
	st.cumulativeEstimatedCached += int64(clampCachedPromptTokens(p.PromptTokens, p.EstimatedCachedPromptTokens))
	st.cumulativeCompletion += int64(usage.CompletionTokens)
	st.cumulativeCost += p.Cost
	if p.EstimatedCacheSavings > 0 {
		st.cumulativeEstimatedCacheSavings += p.EstimatedCacheSavings
	}
	if p.CacheAccountingSource != "" {
		st.lastCacheAccountingSource = p.CacheAccountingSource
	}
	// Responses can complete out of order; the latest one describes the cache.
	if !p.Apart && (st.lastCacheReceipt == nil || !now.Before(st.lastCacheReceipt.At)) {
		st.lastCacheReceipt = &modelpricing.Receipt{
			Model: p.Model,
			Usage: modelpricing.Usage{
				PromptTokens:       p.PromptTokens,
				CachedInputTokens:  p.CachedPromptTokens,
				CacheWriteTokens:   p.CacheWriteTokens,
				CacheWrite5mTokens: p.CacheWrite5mTokens,
				CacheWrite1hTokens: p.CacheWrite1hTokens,
				CompletionTokens:   p.CompletionTokens,
			},
			CacheReported:  p.CacheReported,
			CacheReadsOnly: p.CacheReported && p.CacheReadsOnly && showsCacheReads(st.lastCacheReceipt, p),
			At:             now,
		}
	}
}

// showsCacheReads reports whether the backend serving p has shown that it
// caches: this response read from its cache, or the session's previous
// receipt on the same model did, or was itself reads-only. A backend that
// reports a read count with caching off (always 0) never qualifies, so its
// receipts are not taken to have cached the prompt.
func showsCacheReads(previous *modelpricing.Receipt, p SessionUsageParams) bool {
	if p.CachedPromptTokens > 0 {
		return true
	}
	return previous != nil && previous.Model == p.Model &&
		(previous.CacheReadsOnly || previous.Usage.CachedInputTokens > 0)
}

func cloneCacheReceipt(receipt *modelpricing.Receipt) *modelpricing.Receipt {
	if receipt == nil {
		return nil
	}
	clone := *receipt
	return &clone
}

// RecordCacheRead dates the session's cache from a read of its prompt that no
// answer reports, such as one the Router made to keep the prompt cached. The
// receipt's usage stays, since the read left the same prompt in the cache. A
// receipt from after since is a later prompt's, which was not read. It reports
// whether the receipt is the read prompt's.
func RecordCacheRead(sessionID, model string, since, at time.Time) bool {
	// Another Router may have recorded the later prompt.
	_, _ = GetRouterSessionSnapshot(sessionID, at)
	s := globalRouterSessionMemory
	s.mu.Lock()
	st := s.sessions[sessionID]
	if st == nil || st.lastCacheReceipt == nil || st.lastCacheReceipt.Model != model || st.lastCacheReceipt.At.After(since) {
		s.mu.Unlock()
		return false
	}
	receipt := *st.lastCacheReceipt
	receipt.At = at
	st.lastCacheReceipt = &receipt
	s.mu.Unlock()
	persistRouterSessionState(sessionID)
	return true
}

// GetRouterSessionSnapshot returns a clone of the router-owned session memory.
func GetRouterSessionSnapshot(sessionID string, now time.Time) (RouterSessionSnapshot, bool) {
	snapshot, found, _ := routerSessionSnapshot(sessionID, now, true, true)
	return snapshot, found
}

// SessionReader reads the sessions of one request. It asks the shared store for
// a session once, for what another Router recorded since this one did, and
// reads this Router's memory after that, where the request's own writes are
// too. So what a request routes by does not change under it, and a request
// that looks at its session a dozen times makes one call. A store that did not
// answer is asked again.
type SessionReader struct {
	asked map[string]bool
}

// Snapshot is GetRouterSessionSnapshot for the reader's request.
func (r *SessionReader) Snapshot(sessionID string, now time.Time) (RouterSessionSnapshot, bool) {
	snapshot, found, answered := routerSessionSnapshot(sessionID, now, true, !r.asked[sessionID])
	if answered {
		if r.asked == nil {
			r.asked = make(map[string]bool)
		}
		r.asked[sessionID] = true
	}
	return snapshot, found
}

// PeekRouterSessionSnapshot reads the same routing state without expiring local
// entries or hydrating shared storage into the live session cache.
func PeekRouterSessionSnapshot(sessionID string, now time.Time) (RouterSessionSnapshot, bool) {
	snapshot, found, _ := routerSessionSnapshot(sessionID, now, false, true)
	return snapshot, found
}

// routerSessionSnapshot reads the session as this Router holds it or, with
// shared, as another Router recorded it since. answered reports that the shared
// store was asked and answered.
func routerSessionSnapshot(sessionID string, now time.Time, mutate, shared bool) (snapshot RouterSessionSnapshot, found, answered bool) {
	if sessionID == "" {
		return RouterSessionSnapshot{}, false, false
	}
	s := globalRouterSessionMemory
	s.mu.Lock()
	st := s.sessions[sessionID]
	if st == nil {
		s.mu.Unlock()
		if !shared {
			return RouterSessionSnapshot{}, false, false
		}
		return loadSharedRouterSessionSnapshotMode(sessionID, now, mutate)
	}
	if now.IsZero() {
		now = s.nowFn()
	}
	idleFor := now.Sub(st.lastSeen)
	if idleFor < 0 {
		idleFor = 0
	}
	if idleFor > routerMemoryTTL {
		if mutate {
			delete(s.sessions, sessionID)
		}
		s.mu.Unlock()
		return RouterSessionSnapshot{}, false, false
	}
	snapshot = st.snapshotLocked(idleFor)
	s.mu.Unlock()
	if shared {
		var newer RouterSessionSnapshot
		if newer, found, answered = newerSharedRouterSessionSnapshot(snapshot, now, mutate); found {
			return newer, true, answered
		}
	}
	return snapshot, true, answered
}

// LocalDecisionTurn is the DecisionTurn of the session as this Router last knew
// it, without asking the shared store. It reports false for a session this
// Router remembers nothing of.
func LocalDecisionTurn(sessionID string, now time.Time) (int, bool) {
	s := globalRouterSessionMemory
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.sessions[sessionID]
	if st == nil || now.Sub(st.lastSeen) > routerMemoryTTL {
		return 0, false
	}
	return st.decisionTurn, true
}

// snapshotLocked clones the live state without consulting shared storage.
func (st *routerSessionState) snapshotLocked(idleFor time.Duration) RouterSessionSnapshot {
	return RouterSessionSnapshot{
		SessionID:                       st.sessionID,
		UserID:                          st.userID,
		CurrentModel:                    st.currentModel,
		CurrentCandidate:                cloneSessionCandidate(st.currentCandidate),
		LastSeen:                        st.lastSeen,
		LastSwitchAt:                    st.lastSwitchAt,
		SwitchTimestamps:                cloneInt64Slice(st.switchTimestamps),
		OutcomeWindowSize:               st.outcomeWindowSize,
		OutcomeWindowTTLSeconds:         int(st.outcomeWindowTTL / time.Second),
		IdleFor:                         idleFor,
		TurnCount:                       st.turnCount,
		SwitchCount:                     st.switchCount,
		ModelTurns:                      cloneIntMap(st.modelTurns),
		UserTurnCount:                   st.userTurnCount,
		LastReleaseUserTurn:             st.lastReleaseUserTurn,
		CumulativePromptTokens:          st.cumulativePrompt,
		CumulativeCachedTokens:          st.cumulativeCached,
		CumulativeCacheWriteTokens:      st.cumulativeCacheWrite,
		CumulativeEstimatedCachedTokens: st.cumulativeEstimatedCached,
		CumulativeCompletionTokens:      st.cumulativeCompletion,
		CumulativeCost:                  st.cumulativeCost,
		CumulativeEstimatedCacheSavings: st.cumulativeEstimatedCacheSavings,
		ActiveToolLoop:                  st.activeToolLoop,
		LastDecisionName:                st.lastDecisionName,
		LastDecisionReason:              st.lastDecisionReason,
		LastCacheAccountingSource:       st.lastCacheAccountingSource,
		LastPolicy:                      clonePolicyMap(st.lastPolicy),
		DecisionTurn:                    st.decisionTurn,
		RecentOutcomes:                  cloneTurnOutcomes(st.recentOutcomes),
		LastCacheReceipt:                cloneCacheReceipt(st.lastCacheReceipt),
	}
}

// sessionLocked returns the live session or a fresh one. An entry idle past
// routerMemoryTTL starts over: the throttled sweep may not have removed it yet.
func (s *routerSessionMemoryStore) sessionLocked(sessionID string, now time.Time) *routerSessionState {
	st := s.sessions[sessionID]
	if st != nil && now.Sub(st.lastSeen) <= routerMemoryTTL {
		return st
	}
	if len(s.sessions) >= maxRouterSessions {
		s.evictOldestLocked()
	}
	st = &routerSessionState{
		sessionID:  sessionID,
		modelTurns: make(map[string]int),
	}
	s.sessions[sessionID] = st
	return st
}

// evictExpiredLocked is throttled to one full sweep per evictInterval, like
// evictLocked; sessionLocked resets expired entries the sweep has not reached.
// Callers must hold s.mu.
func (s *routerSessionMemoryStore) evictExpiredLocked(now time.Time) {
	if !s.lastEvict.IsZero() && now.Sub(s.lastEvict) < evictInterval {
		return
	}
	s.lastEvict = now
	for k, v := range s.sessions {
		if now.Sub(v.lastSeen) > routerMemoryTTL {
			delete(s.sessions, k)
		}
	}
}

// evictOldestLocked evicts the oldest session among a bounded random sample
// (approximate LRU — see evictionSampleSize). It is a best-effort safety valve
// for the size cap when TTL eviction did not free room. Sessions with open
// token reservations are skipped, so the map passes the cap only by sessions
// holding one. Callers must hold s.mu.
func (s *routerSessionMemoryStore) evictOldestLocked() {
	var oldestKey string
	var oldestSeen time.Time
	sampled := 0
	for k, v := range s.sessions {
		if len(v.reservations) > 0 {
			continue
		}
		if sampled == 0 || v.lastSeen.Before(oldestSeen) {
			oldestKey, oldestSeen = k, v.lastSeen
		}
		sampled++
		if sampled >= evictionSampleSize {
			break
		}
	}
	if sampled > 0 {
		delete(s.sessions, oldestKey)
	}
}

func cloneIntMap(in map[string]int) map[string]int {
	if in == nil {
		return nil
	}
	out := make(map[string]int, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func cloneInt64Slice(in []int64) []int64 {
	if len(in) == 0 {
		return nil
	}
	out := make([]int64, len(in))
	copy(out, in)
	return out
}

// pruneSwitchTimestamps keeps the model-change times newer than ttl. Callers
// pass the append time so the series stays bounded without reads mutating it.
func pruneSwitchTimestamps(timestamps []int64, ttl time.Duration, now time.Time) []int64 {
	if len(timestamps) == 0 || ttl <= 0 || now.IsZero() {
		return timestamps
	}
	cutoff := now.Add(-ttl).UnixMilli()
	kept := timestamps[:0]
	for _, ts := range timestamps {
		if ts >= cutoff {
			kept = append(kept, ts)
		}
	}
	return kept
}

// CountRecentSwitches returns how many recorded model changes fall inside the
// window ending at now. The gate feeds its configured window TTL.
func CountRecentSwitches(timestamps []int64, window time.Duration, now time.Time) int {
	if len(timestamps) == 0 || window <= 0 || now.IsZero() {
		return 0
	}
	cutoff := now.Add(-window).UnixMilli()
	count := 0
	for _, ts := range timestamps {
		if ts >= cutoff && ts <= now.UnixMilli() {
			count++
		}
	}
	return count
}

func clonePolicyMap(in map[string]interface{}) map[string]interface{} {
	if in == nil {
		return nil
	}
	b, err := json.Marshal(in)
	if err != nil {
		return nil
	}
	var out map[string]interface{}
	if err := json.Unmarshal(b, &out); err != nil {
		return nil
	}
	return out
}

func policyDecisionReason(policy map[string]interface{}) string {
	if policy == nil {
		return ""
	}
	if reason, ok := policy["decision_reason"].(string); ok {
		return reason
	}
	return ""
}

// ResetRouterSessionMemoryForTesting clears router-owned session memory.
func ResetRouterSessionMemoryForTesting() {
	s := globalRouterSessionMemory
	s.mu.Lock()
	defer s.mu.Unlock()
	s.sessions = make(map[string]*routerSessionState)
	s.lastEvict = time.Time{}
}

// routerSessionCount returns the number of tracked sessions (tests only).
func routerSessionCount() int {
	s := globalRouterSessionMemory
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.sessions)
}

// setRouterSessionMemoryNowForTesting overrides the memory store clock.
func setRouterSessionMemoryNowForTesting(fn func() time.Time) {
	s := globalRouterSessionMemory
	s.mu.Lock()
	defer s.mu.Unlock()
	if fn == nil {
		fn = time.Now
	}
	s.nowFn = fn
}
