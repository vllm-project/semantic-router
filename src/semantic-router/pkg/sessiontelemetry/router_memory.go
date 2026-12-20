package sessiontelemetry

import (
	"encoding/json"
	"strings"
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

	// HeldDecisionName is the decision an open tool-turn hold serves,
	// HeldCandidate the model it holds, HeldSteps the tool turns it has
	// served, HeldLimit the steps it bounds, and HeldUserTurn the user turn it
	// belongs to. Once closed, the prefix remains available for deduplication.
	// HeldClosed distinguishes a past exit from the last served step.
	HeldClosed       bool             `json:"held_closed,omitempty"`
	HeldDecisionName string           `json:"held_decision,omitempty"`
	HeldCandidate    *config.ModelRef `json:"held_candidate,omitempty"`
	HeldSteps        int              `json:"held_steps,omitempty"`
	HeldLimit        int              `json:"held_limit,omitempty"`
	HeldUserTurn     int              `json:"held_user_turn,omitempty"`
	// The opening prefix scopes recovery. The last served prefix tracks the
	// budget and the events already consumed. Neither stores tool payloads.
	HeldStartBatch string           `json:"held_start_batch,omitempty"`
	HeldBatch      string           `json:"held_batch,omitempty"`
	ConsumedSweep  ToolSweepReceipt `json:"consumed_sweep,omitzero"`

	// RequestFingerprint identifies the last request of the session, and
	// RequestRepeats counts how many times in a row the session has received
	// it: a client that resends a request whose reply it discarded is visible
	// to routing through these.
	RequestFingerprint string `json:"request_fingerprint,omitempty"`
	RequestRepeats     int    `json:"request_repeats,omitempty"`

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
	// HoldWindow opens or advances a hold. Nil closes it, retaining the consumed prefix.
	HoldWindow    *SessionHoldWindow
	ConsumedSweep ToolSweepReceipt
	// RequestFingerprint identifies the request, so the session can count the
	// times a client resends it.
	RequestFingerprint string
	Timestamp          time.Time
}

// ToolSweepReceipt prevents reopening the same positive leaf on overlapping
// requests. Pair is a digest, never the instruction or a tool payload.
type ToolSweepReceipt struct {
	Decision string `json:"decision"`
	Signal   string `json:"signal"`
	Pair     string `json:"pair"`
}

// SessionHoldWindow is the tool-turn hold a request records: the decision and
// candidate it serves from, the step it serves, and the bound of the hold. A
// zero step opens the hold. Batch is an opaque prefix digest, never tool text.
type SessionHoldWindow struct {
	Decision  string
	Candidate config.ModelRef
	Steps     int
	Limit     int
	UserTurn  int
	Batch     string
	// StartBatch carries the opening prefix across selection and dispatch,
	// even if the local cache was evicted between the two.
	StartBatch string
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
	// Apart marks the usage of a request held under a key of its own in the
	// session, such as a side request's. It counts in the session's usage but
	// neither sets the session's model nor replaces its receipt.
	Apart     bool
	Timestamp time.Time
}

type routerSessionState struct {
	sessionID string
	userID    string

	currentModel     string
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

	heldDecisionName string
	heldCandidate    *config.ModelRef
	heldSteps        int
	heldLimit        int
	heldClosed       bool
	heldUserTurn     int
	heldStartBatch   string
	heldBatch        string
	consumedSweep    ToolSweepReceipt

	requestFingerprint string
	requestRepeats     int

	recentOutcomes    []TurnOutcome
	outcomeWindowSize int
	outcomeWindowTTL  time.Duration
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
	recordSessionDecision(p, false)
}

// RecordSessionDecisionWithSequence returns the dispatch ordinal under the
// session lock. Zero means no decision was committed. TurnCount can jump
// when a client starts with an existing history.
func RecordSessionDecisionWithSequence(p SessionDecisionParams) int {
	return recordSessionDecision(p, true)
}

func recordSessionDecision(p SessionDecisionParams, sequence bool) int {
	if p.SessionID == "" || p.SelectedModel == "" {
		return 0
	}
	RecordLastModel(p.SessionID, p.SelectedModel)

	s := globalRouterSessionMemory
	defer persistRouterSessionState(p.SessionID)
	s.mu.Lock()
	defer s.mu.Unlock()

	now := p.Timestamp
	if now.IsZero() {
		now = s.nowFn()
	}
	s.evictExpiredLocked(now)
	st := s.sessionLocked(p.SessionID, now)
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
	recordSessionHoldWindow(st, p.HoldWindow)
	st.consumedSweep = p.ConsumedSweep
	recordSessionRequestFingerprint(st, p.RequestFingerprint)
	if p.Policy != nil {
		st.lastPolicy = clonePolicyMap(p.Policy)
		st.lastDecisionReason = policyDecisionReason(p.Policy)
	}
	ordinal := 0
	if sequence {
		for _, count := range st.modelTurns {
			ordinal += count
		}
	}
	return ordinal
}

// recordSessionRequestFingerprint counts the requests a client resends: each
// request that repeats the session's last one increments the run, and any
// other request starts a new one.
func recordSessionRequestFingerprint(st *routerSessionState, fingerprint string) {
	if st == nil || fingerprint == "" {
		return
	}
	if st.requestFingerprint == fingerprint {
		st.requestRepeats++
		return
	}
	st.requestFingerprint = fingerprint
	st.requestRepeats = 0
}

// A completed dispatch outside a hold closes it. Retain its last consumed
// event so that the same old failure cannot reopen the window.
func recordSessionHoldWindow(st *routerSessionState, window *SessionHoldWindow) {
	if st == nil {
		return
	}
	if window == nil {
		st.heldSteps = st.heldLimit
		st.heldClosed = st.heldLimit > 0
		return
	}
	if window.Limit <= 0 || window.Decision == "" ||
		strings.TrimSpace(window.Candidate.Model) == "" {
		return
	}
	if window.Steps > 0 && st.heldLimit > 0 && st.heldUserTurn == window.UserTurn &&
		window.Steps <= st.heldSteps {
		return
	}
	if window.Steps == 0 {
		st.heldStartBatch = window.Batch
	} else if window.StartBatch != "" {
		st.heldStartBatch = window.StartBatch
	}
	st.heldDecisionName = window.Decision
	st.heldCandidate = cloneSessionCandidate(&window.Candidate)
	st.heldSteps = window.Steps
	st.heldLimit = window.Limit
	st.heldClosed = false
	st.heldUserTurn = window.UserTurn
	st.heldBatch = window.Batch
}

// RecordSessionUsage attaches response usage and cost to router-owned session
// memory. Flows without a dispatch decision (such as Looper) retain their last
// observed response model. Once RecordSessionDecision establishes ownership,
// responses must not change it: they can complete out of order.
func RecordSessionUsage(p SessionUsageParams) {
	if p.SessionID == "" || p.Model == "" {
		return
	}
	s := globalRouterSessionMemory
	defer persistRouterSessionState(p.SessionID)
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
	}
	st.lastSeen = now
	usage := modelpricing.Normalize(modelpricing.Usage{
		PromptTokens:       p.PromptTokens,
		CachedInputTokens:  p.CachedPromptTokens,
		CacheWriteTokens:   p.CacheWriteTokens,
		CacheWrite5mTokens: p.CacheWrite5mTokens,
		CacheWrite1hTokens: p.CacheWrite1hTokens,
		CompletionTokens:   p.CompletionTokens,
	})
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
			CacheReported: p.CacheReported,
			At:            now,
		}
	}
}

func cloneCacheReceipt(receipt *modelpricing.Receipt) *modelpricing.Receipt {
	if receipt == nil {
		return nil
	}
	clone := *receipt
	return &clone
}

// GetRouterSessionSnapshot returns a clone of the router-owned session memory.
func GetRouterSessionSnapshot(sessionID string, now time.Time) (RouterSessionSnapshot, bool) {
	return routerSessionSnapshot(sessionID, now, true)
}

// PeekRouterSessionSnapshot reads the same routing state without expiring local
// entries or hydrating shared storage into the live session cache.
func PeekRouterSessionSnapshot(sessionID string, now time.Time) (RouterSessionSnapshot, bool) {
	return routerSessionSnapshot(sessionID, now, false)
}

func routerSessionSnapshot(sessionID string, now time.Time, mutate bool) (RouterSessionSnapshot, bool) {
	if sessionID == "" {
		return RouterSessionSnapshot{}, false
	}
	s := globalRouterSessionMemory
	s.mu.Lock()
	st := s.sessions[sessionID]
	if st == nil {
		s.mu.Unlock()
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
		return RouterSessionSnapshot{}, false
	}
	snapshot := RouterSessionSnapshot{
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
		HeldDecisionName:                st.heldDecisionName,
		HeldCandidate:                   cloneSessionCandidate(st.heldCandidate),
		HeldSteps:                       st.heldSteps,
		HeldLimit:                       st.heldLimit,
		HeldClosed:                      st.heldClosed,
		HeldUserTurn:                    st.heldUserTurn,
		HeldStartBatch:                  st.heldStartBatch,
		HeldBatch:                       st.heldBatch,
		ConsumedSweep:                   st.consumedSweep,
		RequestFingerprint:              st.requestFingerprint,
		RequestRepeats:                  st.requestRepeats,
		RecentOutcomes:                  cloneTurnOutcomes(st.recentOutcomes),
		LastCacheReceipt:                cloneCacheReceipt(st.lastCacheReceipt),
	}
	s.mu.Unlock()
	if shared, ok := newerSharedRouterSessionSnapshot(snapshot, now, mutate); ok {
		return shared, true
	}
	return snapshot, true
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
// for the size cap when TTL eviction did not free room. Callers must hold s.mu.
func (s *routerSessionMemoryStore) evictOldestLocked() {
	var oldestKey string
	var oldestSeen time.Time
	sampled := 0
	for k, v := range s.sessions {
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
