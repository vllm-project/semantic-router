package looper

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/redis/go-redis/v9"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

const (
	defaultWorkflowStateRedisAddress = "localhost:6379"
	defaultWorkflowStateKeyPrefix    = "vllm-sr:flow:state:"
	defaultWorkflowStateFileDir      = "vllm-sr-flow-state"

	// maxStatePayloadBytes caps the serialised size of a single workflow
	// tool state entry. This prevents a runaway workflow with huge tool
	// trajectories from blowing up memory or Redis bandwidth.
	maxStatePayloadBytes = 512 * 1024 // 512 KiB

	// maxMemoryStateEntries caps how many in-flight states the memory
	// backend will hold. After cleanup, if the map is still at capacity
	// we reject the Put to prevent unbounded growth.
	maxMemoryStateEntries = 10_000

	// maxAggregateStateBytes caps the total serialized bytes stored across all
	// in-flight memory/file states to prevent OOMs even if entries are small.
	maxAggregateStateBytes = 100 * 1024 * 1024 // 100 MiB

	// workflowStateSweeperInterval is how often the background goroutine
	// proactively purges expired entries. Keeps memory/file state bounded
	// even when no new requests arrive.
	workflowStateSweeperInterval = 60 * time.Second

	// maxWorkflowRedisClaimAttempts bounds GET/EVAL retries when another
	// claimant advances the snapshot between the pre-script read and the
	// compare-and-swap.
	maxWorkflowRedisClaimAttempts = 32

	workflowRedisClaimConflict   = "conflict"
	workflowRedisClaimModeClaim  = "claim"
	workflowRedisClaimModeExpire = "expire"
)

// workflowStateClaimLease is how long a resume may hold exclusive access
// before another request can recover the same durable state.
var (
	workflowStateClaimLeaseMu sync.RWMutex
	workflowStateClaimLease   = 30 * time.Second
)

func currentWorkflowStateClaimLease() time.Duration {
	workflowStateClaimLeaseMu.RLock()
	defer workflowStateClaimLeaseMu.RUnlock()
	return workflowStateClaimLease
}

func workflowStateClaimRenewInterval() time.Duration {
	interval := currentWorkflowStateClaimLease() / 3
	if interval < time.Millisecond {
		return time.Millisecond
	}
	return interval
}

type workflowStateClaim struct {
	Recipe config.RecipeName
	ID     string
	Token  string
	State  *workflowPendingToolState
}

type workflowToolStateStore interface {
	Put(ctx context.Context, state *workflowPendingToolState) (string, error)
	Replace(ctx context.Context, recipe config.RecipeName, id, token string, state *workflowPendingToolState) error
	Claim(ctx context.Context, recipe config.RecipeName, id string) (*workflowStateClaim, bool, error)
	Renew(ctx context.Context, recipe config.RecipeName, id, token string) error
	Commit(ctx context.Context, recipe config.RecipeName, id, token string) error
	Release(ctx context.Context, recipe config.RecipeName, id, token string) error
	Clear(ctx context.Context) error
	Close() error
}

type workflowStepResultState struct {
	Step             workflowPlanStep                   `json:"step"`
	Responses        []*ModelResponse                   `json:"responses,omitempty"`
	Failed           []FusionFailedModel                `json:"failed,omitempty"`
	ToolTrajectories map[string][]workflowAgentToolTurn `json:"tool_trajectories,omitempty"`
}

func (r workflowStepResult) MarshalJSON() ([]byte, error) {
	return json.Marshal(workflowStepResultState{
		Step:             r.step,
		Responses:        r.responses,
		Failed:           r.failed,
		ToolTrajectories: cloneWorkflowToolTrajectories(r.toolTrajectories),
	})
}

func (r *workflowStepResult) UnmarshalJSON(data []byte) error {
	var state workflowStepResultState
	if err := json.Unmarshal(data, &state); err != nil {
		return err
	}
	r.step = state.Step
	r.responses = state.Responses
	r.failed = state.Failed
	r.toolTrajectories = cloneWorkflowToolTrajectories(state.ToolTrajectories)
	return nil
}

func newWorkflowToolStateStoreFromConfig(flow config.FlowRuntimeConfig) workflowToolStateStore {
	stateCfg := flow.State.WithDefaults()
	switch stateCfg.StoreBackend {
	case config.WorkflowStateBackendMemory:
		return newWorkflowMemoryToolStateStore(stateCfg.TTL())
	case config.WorkflowStateBackendRedis:
		return newWorkflowRedisToolStateStore(stateCfg.Redis, stateCfg.TTL())
	case config.WorkflowStateBackendFile:
		return newWorkflowFileToolStateStore(stateCfg.File.Directory, stateCfg.TTL())
	default:
		logging.ComponentWarnEvent("looper", "workflow_state_backend_unknown", map[string]interface{}{
			"backend":  stateCfg.StoreBackend,
			"fallback": config.WorkflowStateBackendFile,
		})
		return newWorkflowFileToolStateStore(stateCfg.File.Directory, stateCfg.TTL())
	}
}

func normalizeWorkflowToolStateForStore(state *workflowPendingToolState, now time.Time) {
	if state.ID == "" {
		state.ID = newWorkflowToolStateID()
	}
	if state.CreatedAt.IsZero() {
		state.CreatedAt = now.UTC()
	}
	state.RecipeName = string(normalizeWorkflowRecipeName(config.RecipeName(state.RecipeName)))
	state.ClaimToken = ""
	state.ClaimedAt = time.Time{}
}

func cloneWorkflowPendingToolState(state *workflowPendingToolState) (*workflowPendingToolState, error) {
	if state == nil {
		return nil, nil
	}
	data, err := json.Marshal(state)
	if err != nil {
		return nil, fmt.Errorf("clone workflow state: %w", err)
	}
	return cloneWorkflowPendingToolStateFromJSON(data)
}

func cloneWorkflowPendingToolStateFromJSON(data []byte) (*workflowPendingToolState, error) {
	var clone workflowPendingToolState
	if err := json.Unmarshal(data, &clone); err != nil {
		return nil, fmt.Errorf("clone workflow state: %w", err)
	}
	return &clone, nil
}

func workflowToolStateExpired(state *workflowPendingToolState, ttl time.Duration, now time.Time) bool {
	if state == nil || ttl <= 0 {
		return false
	}
	return now.Sub(state.CreatedAt) > ttl
}

func workflowMemoryClaimHeld(entry memoryStateEntry, now time.Time) bool {
	return entry.claimToken != "" && now.Before(entry.claimedUntil)
}

func workflowDurableClaimHeld(state *workflowPendingToolState, now time.Time) bool {
	if state == nil || state.ClaimToken == "" || state.ClaimedAt.IsZero() {
		return false
	}
	return now.Sub(state.ClaimedAt) < currentWorkflowStateClaimLease()
}

func workflowStateRecipeMissing(state *workflowPendingToolState) bool {
	return state == nil || strings.TrimSpace(state.RecipeName) == ""
}

func errWorkflowStateClaimHeld(id string) error {
	return fmt.Errorf("workflow state %q claim is held", id)
}

func errWorkflowStateClaimNotHeld(id string) error {
	return fmt.Errorf("workflow state %q claim is not held", id)
}

func workflowClaimTokenMatches(held, token string) bool {
	return token != "" && held == token
}

func redisExpirationMillis(d time.Duration) int64 {
	if d <= 0 {
		return 0
	}
	ms := d.Milliseconds()
	if ms < 1 {
		return 1
	}
	return ms
}

// checkPayloadSize rejects payloads that exceed the hard cap. Applied to
// claimed JSON so the stored document, including claim metadata, stays bounded.
func checkPayloadSize(data []byte) error {
	if len(data) > maxStatePayloadBytes {
		return fmt.Errorf("workflow state payload %d bytes exceeds limit %d", len(data), maxStatePayloadBytes)
	}
	return nil
}

// maxWorkflowStateClaimMetadataBytes is the worst-case JSON growth of
// claim_token plus claimed_at. Put reserves this so a max-size unclaimed
// document can still be claimed.
var maxWorkflowStateClaimMetadataBytes = workflowStateClaimMetadataOverhead()

func workflowStateClaimMetadataOverhead() int {
	unclaimed := workflowPendingToolState{ID: "id"}
	before, err := json.Marshal(&unclaimed)
	if err != nil {
		return 128
	}
	claimed := unclaimed
	claimed.ClaimToken = strings.Repeat("f", 24)
	claimed.ClaimedAt = time.Date(9999, 12, 31, 23, 59, 59, 999999999, time.UTC)
	after, err := json.Marshal(&claimed)
	if err != nil {
		return 128
	}
	return len(after) - len(before)
}

func checkUnclaimedPayloadSize(data []byte) error {
	if len(data)+maxWorkflowStateClaimMetadataBytes > maxStatePayloadBytes {
		return fmt.Errorf(
			"workflow state payload %d bytes exceeds limit %d after reserving %d bytes for claim metadata",
			len(data),
			maxStatePayloadBytes,
			maxWorkflowStateClaimMetadataBytes,
		)
	}
	return nil
}

type memoryStateEntry struct {
	state        *workflowPendingToolState
	size         int64
	claimToken   string
	claimedUntil time.Time
}

type workflowMemoryToolStateStore struct {
	mu           sync.Mutex
	ttl          time.Duration
	states       map[string]memoryStateEntry
	currentBytes int64
	done         chan struct{}
	closeOnce    sync.Once
	wg           sync.WaitGroup
	// now is the store's time source for claim leases and TTL. Tests replace
	// it with a manual clock instead of sleeping.
	now func() time.Time
}

func newWorkflowMemoryToolStateStore(ttl time.Duration) *workflowMemoryToolStateStore {
	s := &workflowMemoryToolStateStore{
		ttl:    ttl,
		now:    time.Now,
		states: map[string]memoryStateEntry{},
		done:   make(chan struct{}),
	}
	s.wg.Add(1)
	go s.sweepLoop()
	return s
}

func (s *workflowMemoryToolStateStore) sweepLoop() {
	defer s.wg.Done()
	ticker := time.NewTicker(workflowStateSweeperInterval)
	defer ticker.Stop()
	for {
		select {
		case <-s.done:
			return
		case <-ticker.C:
			s.mu.Lock()
			s.cleanupLocked(s.now().UTC())
			s.mu.Unlock()
		}
	}
}

func (s *workflowMemoryToolStateStore) Put(_ context.Context, state *workflowPendingToolState) (string, error) {
	normalizeWorkflowToolStateForStore(state, s.now())
	// Marshal early to enforce payload cap before touching the map.
	data, err := json.Marshal(state)
	if err != nil {
		return "", fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkUnclaimedPayloadSize(data); sizeErr != nil {
		return "", sizeErr
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now().UTC()
	s.cleanupLocked(now)
	key, err := workflowNamespacedStateID(config.RecipeName(state.RecipeName), state.ID)
	if err != nil {
		return "", err
	}
	old, replacing := s.states[key]
	if replacing && workflowMemoryClaimHeld(old, now) {
		return "", errWorkflowStateClaimHeld(state.ID)
	}
	if !replacing && len(s.states) >= maxMemoryStateEntries {
		return "", fmt.Errorf("workflow memory state store at capacity (%d entries)", maxMemoryStateEntries)
	}
	var oldSize int64
	if replacing {
		oldSize = old.size
	}
	if s.currentBytes+int64(len(data))-oldSize > maxAggregateStateBytes {
		return "", fmt.Errorf("workflow memory state store at capacity (%d bytes, max %d)", s.currentBytes+int64(len(data))-oldSize, maxAggregateStateBytes)
	}
	cloned, err := cloneWorkflowPendingToolStateFromJSON(data)
	if err != nil {
		return "", err
	}
	s.states[key] = memoryStateEntry{
		state: cloned,
		size:  int64(len(data)),
	}
	s.currentBytes += int64(len(data)) - oldSize
	return state.ID, nil
}

func (s *workflowMemoryToolStateStore) Replace(_ context.Context, recipe config.RecipeName, id, token string, state *workflowPendingToolState) error {
	if state == nil {
		return fmt.Errorf("workflow tool state missing")
	}
	if state.ID != "" && state.ID != id {
		return fmt.Errorf("workflow state %q replace id mismatch", id)
	}
	state.ID = id
	normalizeWorkflowToolStateForStore(state, s.now())
	data, err := json.Marshal(state)
	if err != nil {
		return fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkUnclaimedPayloadSize(data); sizeErr != nil {
		return sizeErr
	}
	key, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.states[key]
	if !ok || !workflowClaimTokenMatches(entry.claimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	if s.currentBytes+int64(len(data))-entry.size > maxAggregateStateBytes {
		return fmt.Errorf("workflow memory state store at capacity (%d bytes, max %d)", s.currentBytes+int64(len(data))-entry.size, maxAggregateStateBytes)
	}
	cloned, err := cloneWorkflowPendingToolStateFromJSON(data)
	if err != nil {
		return err
	}
	s.states[key] = memoryStateEntry{
		state: cloned,
		size:  int64(len(data)),
	}
	s.currentBytes += int64(len(data)) - entry.size
	return nil
}

func (s *workflowMemoryToolStateStore) Claim(_ context.Context, recipe config.RecipeName, id string) (*workflowStateClaim, bool, error) {
	key, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return nil, false, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now().UTC()
	s.cleanupLocked(now)
	if unscoped, ok := s.states[id]; ok && workflowStateRecipeMissing(unscoped.state) {
		return nil, false, errWorkflowStateUnscoped
	}
	entry, ok := s.states[key]
	if !ok {
		return nil, false, nil
	}
	if claimErr := workflowStateClaimable(entry.state, recipe); claimErr != nil {
		return nil, false, claimErr
	}
	if entry.claimToken != "" && now.Before(entry.claimedUntil) {
		return nil, false, nil
	}
	token := newWorkflowToolStateID()
	entry.claimToken = token
	entry.claimedUntil = now.Add(currentWorkflowStateClaimLease())
	s.states[key] = entry
	snapshot, err := cloneWorkflowPendingToolState(entry.state)
	if err != nil {
		entry.claimToken = ""
		entry.claimedUntil = time.Time{}
		s.states[key] = entry
		return nil, false, err
	}
	return &workflowStateClaim{
		Recipe: normalizeWorkflowRecipeName(recipe),
		ID:     id,
		Token:  token,
		State:  snapshot,
	}, true, nil
}

func (s *workflowMemoryToolStateStore) Renew(_ context.Context, recipe config.RecipeName, id, token string) error {
	key, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.states[key]
	if !ok || !workflowClaimTokenMatches(entry.claimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	entry.claimedUntil = s.now().UTC().Add(currentWorkflowStateClaimLease())
	s.states[key] = entry
	return nil
}

func (s *workflowMemoryToolStateStore) Commit(_ context.Context, recipe config.RecipeName, id, token string) error {
	key, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.states[key]
	if !ok {
		return nil
	}
	if !workflowClaimTokenMatches(entry.claimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	s.currentBytes -= entry.size
	delete(s.states, key)
	return nil
}

func (s *workflowMemoryToolStateStore) Release(_ context.Context, recipe config.RecipeName, id, token string) error {
	key, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entry, ok := s.states[key]
	if !ok || !workflowClaimTokenMatches(entry.claimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	entry.claimToken = ""
	entry.claimedUntil = time.Time{}
	s.states[key] = entry
	return nil
}

func (s *workflowMemoryToolStateStore) Clear(_ context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.states = map[string]memoryStateEntry{}
	s.currentBytes = 0
	return nil
}

func (s *workflowMemoryToolStateStore) Close() error {
	s.closeOnce.Do(func() {
		close(s.done)
		s.wg.Wait()
	})
	return nil
}

func (s *workflowMemoryToolStateStore) cleanupLocked(now time.Time) {
	for id, entry := range s.states {
		if workflowMemoryClaimHeld(entry, now) {
			continue
		}
		if workflowToolStateExpired(entry.state, s.ttl, now) {
			s.currentBytes -= entry.size
			delete(s.states, id)
		}
	}
}

type workflowFileToolStateStore struct {
	mu           sync.Mutex
	dir          string
	ttl          time.Duration
	done         chan struct{}
	closeOnce    sync.Once
	wg           sync.WaitGroup
	currentBytes int64
	// now is the store's time source for claim leases and TTL. Tests replace
	// it with a manual clock instead of sleeping.
	now func() time.Time
}

func cleanupStateStoreDirAndGetInitialBytes(storeDir string) int64 {
	var initialBytes int64
	entries, err := os.ReadDir(storeDir)
	if err != nil {
		return 0
	}
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() {
			continue
		}
		path := filepath.Join(storeDir, name)
		if strings.Contains(name, ".tmp-") {
			_ = os.Remove(path)
			continue
		}
		if strings.Contains(name, ".take-") {
			recoverInterruptedFileTake(storeDir, name)
			continue
		}
		if !strings.HasSuffix(name, ".json") {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		initialBytes += info.Size()
	}
	return initialBytes
}

func recoverInterruptedFileTake(storeDir, name string) {
	takePath := filepath.Join(storeDir, name)
	jsonName, _, found := strings.Cut(name, ".take-")
	if !found || !strings.HasSuffix(jsonName, ".json") {
		_ = os.Remove(takePath)
		return
	}
	jsonPath := filepath.Join(storeDir, jsonName)
	if _, err := os.Stat(jsonPath); err == nil {
		_ = os.Remove(takePath)
		return
	}
	_ = os.Rename(takePath, jsonPath)
}

func (s *workflowFileToolStateStore) sweepLoop() {
	defer s.wg.Done()
	ticker := time.NewTicker(workflowStateSweeperInterval)
	defer ticker.Stop()
	for {
		select {
		case <-s.done:
			return
		case <-ticker.C:
			s.cleanupExpired()
		}
	}
}

func workflowStateFileDir(dir string) string {
	if strings.TrimSpace(dir) != "" {
		return dir
	}
	base, err := os.UserCacheDir()
	if err != nil || strings.TrimSpace(base) == "" {
		base = os.TempDir()
	}
	return filepath.Join(base, defaultWorkflowStateFileDir)
}

func (s *workflowFileToolStateStore) Put(_ context.Context, state *workflowPendingToolState) (string, error) {
	normalizeWorkflowToolStateForStore(state, s.now())
	if err := os.MkdirAll(s.dir, 0o700); err != nil {
		return "", fmt.Errorf("create workflow state directory: %w", err)
	}

	data, err := json.Marshal(state)
	if err != nil {
		return "", fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkUnclaimedPayloadSize(data); sizeErr != nil {
		return "", sizeErr
	}

	path, err := s.pathForID(config.RecipeName(state.RecipeName), state.ID)
	if err != nil {
		return "", err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	now := s.now().UTC()
	s.cleanupExpiredLocked(now)

	var oldSize int64
	if existing, info, readErr := s.readStateLocked(path); readErr == nil {
		if workflowDurableClaimHeld(existing, now) {
			return "", errWorkflowStateClaimHeld(state.ID)
		}
		oldSize = info.Size()
	}

	if s.currentBytes+int64(len(data))-oldSize > maxAggregateStateBytes {
		return "", fmt.Errorf("workflow file state store at capacity (%d bytes, max %d)", s.currentBytes+int64(len(data))-oldSize, maxAggregateStateBytes)
	}

	tmp := path + ".tmp-" + newWorkflowToolStateID()
	if writeErr := os.WriteFile(tmp, data, 0o600); writeErr != nil {
		return "", fmt.Errorf("write workflow state: %w", writeErr)
	}
	if renameErr := os.Rename(tmp, path); renameErr != nil {
		_ = os.Remove(tmp)
		return "", fmt.Errorf("commit workflow state: %w", renameErr)
	}

	committedInfo, err := os.Stat(path)
	if err != nil {
		return "", fmt.Errorf("stat workflow state: %w", err)
	}
	s.currentBytes += committedInfo.Size() - oldSize
	return state.ID, nil
}

func (s *workflowFileToolStateStore) Replace(_ context.Context, recipe config.RecipeName, id, token string, state *workflowPendingToolState) error {
	if state == nil {
		return fmt.Errorf("workflow tool state missing")
	}
	if state.ID != "" && state.ID != id {
		return fmt.Errorf("workflow state %q replace id mismatch", id)
	}
	state.ID = id
	normalizeWorkflowToolStateForStore(state, s.now())
	path, err := s.pathForID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	current, _, err := s.readStateLocked(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return errWorkflowStateClaimNotHeld(id)
		}
		return err
	}
	if !workflowClaimTokenMatches(current.ClaimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	return s.writeUnclaimedStateLocked(path, state)
}

func (s *workflowFileToolStateStore) Claim(_ context.Context, recipe config.RecipeName, id string) (*workflowStateClaim, bool, error) {
	path, err := s.pathForID(recipe, id)
	if err != nil {
		return nil, false, err
	}
	legacyPath, err := s.legacyPathForID(id)
	if err != nil {
		return nil, false, err
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now().UTC()
	s.cleanupExpiredLocked(now)

	if _, namespacedErr := os.Stat(path); errors.Is(namespacedErr, os.ErrNotExist) {
		if data, readErr := os.ReadFile(legacyPath); readErr == nil {
			var legacy workflowPendingToolState
			if unmarshalErr := json.Unmarshal(data, &legacy); unmarshalErr == nil && workflowStateRecipeMissing(&legacy) {
				return nil, false, errWorkflowStateUnscoped
			}
		}
	}

	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, false, nil
		}
		return nil, false, fmt.Errorf("read workflow state: %w", err)
	}
	var state workflowPendingToolState
	if unmarshalErr := json.Unmarshal(data, &state); unmarshalErr != nil {
		return nil, false, fmt.Errorf("parse workflow state: %w", unmarshalErr)
	}
	if workflowDurableClaimHeld(&state, now) {
		return nil, false, nil
	}
	if workflowToolStateExpired(&state, s.ttl, now) {
		return nil, false, nil
	}
	if claimErr := workflowStateClaimable(&state, recipe); claimErr != nil {
		return nil, false, claimErr
	}
	if state.ClaimToken != "" && !state.ClaimedAt.IsZero() && now.Sub(state.ClaimedAt) < currentWorkflowStateClaimLease() {
		return nil, false, nil
	}
	token := newWorkflowToolStateID()
	state.ClaimToken = token
	state.ClaimedAt = now
	if err := s.writeStateLocked(path, &state); err != nil {
		return nil, false, err
	}
	state.ClaimToken = ""
	state.ClaimedAt = time.Time{}
	return &workflowStateClaim{
		Recipe: normalizeWorkflowRecipeName(recipe),
		ID:     id,
		Token:  token,
		State:  &state,
	}, true, nil
}

func (s *workflowFileToolStateStore) Renew(_ context.Context, recipe config.RecipeName, id, token string) error {
	path, err := s.pathForID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	state, _, err := s.readStateLocked(path)
	if err != nil {
		return err
	}
	if !workflowClaimTokenMatches(state.ClaimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	state.ClaimedAt = s.now().UTC()
	return s.writeStateLocked(path, state)
}

func (s *workflowFileToolStateStore) Commit(_ context.Context, recipe config.RecipeName, id, token string) error {
	path, err := s.pathForID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	state, info, err := s.readStateLocked(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return err
	}
	if !workflowClaimTokenMatches(state.ClaimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("commit workflow state: %w", err)
	}
	s.currentBytes -= info.Size()
	if s.currentBytes < 0 {
		s.currentBytes = 0
	}
	return nil
}

func (s *workflowFileToolStateStore) Release(_ context.Context, recipe config.RecipeName, id, token string) error {
	path, err := s.pathForID(recipe, id)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	state, _, err := s.readStateLocked(path)
	if err != nil {
		return err
	}
	if !workflowClaimTokenMatches(state.ClaimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	state.ClaimToken = ""
	state.ClaimedAt = time.Time{}
	return s.writeStateLocked(path, state)
}

func (s *workflowFileToolStateStore) readStateLocked(path string) (*workflowPendingToolState, os.FileInfo, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, nil, fmt.Errorf("stat workflow state: %w", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, fmt.Errorf("read workflow state: %w", err)
	}
	var state workflowPendingToolState
	if err := json.Unmarshal(data, &state); err != nil {
		return nil, nil, fmt.Errorf("parse workflow state: %w", err)
	}
	return &state, info, nil
}

func (s *workflowFileToolStateStore) writeUnclaimedStateLocked(path string, state *workflowPendingToolState) error {
	data, err := json.Marshal(state)
	if err != nil {
		return fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkUnclaimedPayloadSize(data); sizeErr != nil {
		return sizeErr
	}
	var oldSize int64
	if info, statErr := os.Stat(path); statErr == nil {
		oldSize = info.Size()
	}
	if s.currentBytes+int64(len(data))-oldSize > maxAggregateStateBytes {
		return fmt.Errorf("workflow file state store at capacity (%d bytes, max %d)", s.currentBytes+int64(len(data))-oldSize, maxAggregateStateBytes)
	}
	return s.writeBytesLocked(path, data)
}

func (s *workflowFileToolStateStore) writeStateLocked(path string, state *workflowPendingToolState) error {
	data, err := json.Marshal(state)
	if err != nil {
		return fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkPayloadSize(data); sizeErr != nil {
		return sizeErr
	}
	return s.writeBytesLocked(path, data)
}

func (s *workflowFileToolStateStore) writeBytesLocked(path string, data []byte) error {
	var oldSize int64
	if info, statErr := os.Stat(path); statErr == nil {
		oldSize = info.Size()
	}
	tmp := path + ".tmp-" + newWorkflowToolStateID()
	if writeErr := os.WriteFile(tmp, data, 0o600); writeErr != nil {
		return fmt.Errorf("write workflow state: %w", writeErr)
	}
	if renameErr := os.Rename(tmp, path); renameErr != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("commit workflow state: %w", renameErr)
	}
	committedInfo, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("stat workflow state: %w", err)
	}
	s.currentBytes += committedInfo.Size() - oldSize
	return nil
}

func (s *workflowFileToolStateStore) Clear(_ context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	entries, err := os.ReadDir(s.dir)
	if errors.Is(err, os.ErrNotExist) {
		s.currentBytes = 0
		return nil
	}
	if err != nil {
		return fmt.Errorf("list workflow states: %w", err)
	}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".json") && !strings.Contains(name, ".take-") && !strings.Contains(name, ".tmp-") {
			continue
		}
		path := filepath.Join(s.dir, name)
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("remove workflow state %s: %w", name, err)
		}
	}
	s.currentBytes = 0
	return nil
}

func (s *workflowFileToolStateStore) stopSweeper() error {
	s.closeOnce.Do(func() {
		close(s.done)
		s.wg.Wait()
	})
	return nil
}

func (s *workflowFileToolStateStore) cleanupExpired() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cleanupExpiredLocked(s.now().UTC())
}

func (s *workflowFileToolStateStore) cleanupExpiredLocked(now time.Time) {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		path := filepath.Join(s.dir, entry.Name())
		info, err := entry.Info()
		if err != nil {
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			continue
		}
		var state workflowPendingToolState
		if err := json.Unmarshal(data, &state); err != nil {
			if err := os.Remove(path); err == nil {
				s.currentBytes -= info.Size()
				if s.currentBytes < 0 {
					s.currentBytes = 0
				}
			}
			continue
		}
		if workflowDurableClaimHeld(&state, now) {
			continue
		}
		if workflowToolStateExpired(&state, s.ttl, now) {
			if err := os.Remove(path); err == nil {
				s.currentBytes -= info.Size()
				if s.currentBytes < 0 {
					s.currentBytes = 0
				}
			}
		}
	}
}

func (s *workflowFileToolStateStore) pathForID(recipe config.RecipeName, id string) (string, error) {
	namespaced, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return "", err
	}
	return filepath.Join(s.dir, workflowStateStoreFileName(namespaced)), nil
}

func (s *workflowFileToolStateStore) legacyPathForID(id string) (string, error) {
	if !validWorkflowStateID(id) {
		return "", fmt.Errorf("invalid workflow state id %q", id)
	}
	return filepath.Join(s.dir, id+".json"), nil
}

func (s *workflowFileToolStateStore) replaceTTL(ttl time.Duration) {
	s.mu.Lock()
	s.ttl = ttl
	s.mu.Unlock()
}

func validWorkflowStateID(id string) bool {
	if id == "" {
		return false
	}
	for _, ch := range id {
		if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_' {
			continue
		}
		return false
	}
	return true
}

type workflowRedisToolStateStore struct {
	client              *redis.Client
	keyPrefix           string
	ttl                 time.Duration
	closeOnce           sync.Once
	testClaimInterleave func()
}

func newWorkflowRedisToolStateStore(cfg config.WorkflowStateRedisConfig, ttl time.Duration) *workflowRedisToolStateStore {
	address := strings.TrimSpace(cfg.Address)
	if address == "" {
		address = defaultWorkflowStateRedisAddress
	}
	keyPrefix := strings.TrimSpace(cfg.KeyPrefix)
	if keyPrefix == "" {
		keyPrefix = defaultWorkflowStateKeyPrefix
	}
	poolSize := cfg.PoolSize
	if poolSize <= 0 {
		poolSize = 10
	}
	maxRetries := cfg.MaxRetries
	if maxRetries <= 0 {
		maxRetries = 3
	}
	opts := &redis.Options{
		Addr:       address,
		DB:         cfg.DB,
		Password:   cfg.Password,
		PoolSize:   poolSize,
		MaxRetries: maxRetries,
	}
	if cfg.UseTLS {
		opts.TLSConfig = &tls.Config{InsecureSkipVerify: cfg.TLSSkipVerify}
	}
	return &workflowRedisToolStateStore{
		client:    redis.NewClient(opts),
		keyPrefix: keyPrefix,
		ttl:       ttl,
	}
}

func (s *workflowRedisToolStateStore) Put(ctx context.Context, state *workflowPendingToolState) (string, error) {
	normalizeWorkflowToolStateForStore(state, time.Now())
	data, err := json.Marshal(state)
	if err != nil {
		return "", fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkUnclaimedPayloadSize(data); sizeErr != nil {
		return "", sizeErr
	}
	result, err := workflowRedisPutScript.Run(
		ctx,
		s.client,
		[]string{s.key(config.RecipeName(state.RecipeName), state.ID), s.claimKey(config.RecipeName(state.RecipeName), state.ID)},
		data,
		strconv.FormatInt(redisExpirationMillis(s.ttl), 10),
	).Result()
	if err != nil {
		return "", fmt.Errorf("store workflow state in redis: %w", err)
	}
	accepted, _ := result.(int64)
	if accepted != 1 {
		return "", errWorkflowStateClaimHeld(state.ID)
	}
	return state.ID, nil
}

func (s *workflowRedisToolStateStore) Replace(ctx context.Context, recipe config.RecipeName, id, token string, state *workflowPendingToolState) error {
	if state == nil {
		return fmt.Errorf("workflow tool state missing")
	}
	if state.ID != "" && state.ID != id {
		return fmt.Errorf("workflow state %q replace id mismatch", id)
	}
	state.ID = id
	normalizeWorkflowToolStateForStore(state, time.Now())
	data, err := json.Marshal(state)
	if err != nil {
		return fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkUnclaimedPayloadSize(data); sizeErr != nil {
		return sizeErr
	}
	result, err := workflowRedisReplaceScript.Run(
		ctx,
		s.client,
		[]string{s.key(recipe, id), s.claimKey(recipe, id)},
		token,
		data,
		strconv.FormatInt(redisExpirationMillis(s.ttl), 10),
	).Result()
	if err != nil {
		return fmt.Errorf("replace workflow state in redis: %w", err)
	}
	accepted, _ := result.(int64)
	if accepted != 1 {
		return errWorkflowStateClaimNotHeld(id)
	}
	return nil
}

func (s *workflowRedisToolStateStore) Claim(ctx context.Context, recipe config.RecipeName, id string) (*workflowStateClaim, bool, error) {
	if !validWorkflowStateID(id) {
		return nil, false, fmt.Errorf("invalid workflow state id %q", id)
	}
	for attempt := 1; attempt <= maxWorkflowRedisClaimAttempts; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, false, err
		}
		claim, ok, retry, err := s.claimAgainstCurrentSnapshot(ctx, recipe, id)
		if err != nil || !retry {
			return claim, ok, err
		}
	}
	return nil, false, fmt.Errorf("claim workflow state %q raced", id)
}

func (s *workflowRedisToolStateStore) claimAgainstCurrentSnapshot(
	ctx context.Context,
	recipe config.RecipeName,
	id string,
) (*workflowStateClaim, bool, bool, error) {
	data, err := s.client.Get(ctx, s.key(recipe, id)).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil, false, false, s.inspectLegacyRedisState(ctx, id)
	}
	if err != nil {
		return nil, false, false, fmt.Errorf("read workflow state from redis: %w", err)
	}
	var state workflowPendingToolState
	if unmarshalErr := json.Unmarshal(data, &state); unmarshalErr != nil {
		return nil, false, false, fmt.Errorf("parse workflow state: %w", unmarshalErr)
	}
	if claimErr := workflowStateClaimable(&state, recipe); claimErr != nil {
		return nil, false, false, claimErr
	}
	if s.testClaimInterleave != nil {
		s.testClaimInterleave()
	}
	now := time.Now().UTC()
	mode := workflowRedisClaimModeClaim
	token := ""
	claimedJSON := []byte{}
	if workflowToolStateExpired(&state, s.ttl, now) {
		mode = workflowRedisClaimModeExpire
	} else {
		token = newWorkflowToolStateID()
		claimedJSON, err = marshalWorkflowStateWithClaim(&state, token, now)
		if err != nil {
			return nil, false, false, err
		}
	}
	result, err := workflowRedisClaimScript.Run(
		ctx,
		s.client,
		[]string{s.key(recipe, id), s.claimKey(recipe, id)},
		token,
		claimedJSON,
		strconv.FormatInt(currentWorkflowStateClaimLease().Milliseconds(), 10),
		data,
		mode,
		workflowRedisClaimConflict,
	).Result()
	if errors.Is(err, redis.Nil) || result == nil {
		return nil, false, false, nil
	}
	if err != nil {
		return nil, false, false, fmt.Errorf("claim workflow state from redis: %w", err)
	}
	if workflowRedisResultIsConflict(result) {
		return nil, false, true, nil
	}
	if mode == workflowRedisClaimModeExpire {
		return nil, false, false, fmt.Errorf("claim workflow state from redis returned %T after expire", result)
	}
	snapshot, ok := workflowRedisScriptBytes(result)
	if !ok {
		return nil, false, false, fmt.Errorf("claim workflow state from redis returned %T", result)
	}
	if !bytes.Equal(snapshot, claimedJSON) {
		_ = s.Release(ctx, recipe, id, token)
		return nil, false, false, fmt.Errorf("claim workflow state from redis persisted a different snapshot")
	}
	if unmarshalErr := json.Unmarshal(snapshot, &state); unmarshalErr != nil {
		_ = s.Release(ctx, recipe, id, token)
		return nil, false, false, fmt.Errorf("parse workflow state: %w", unmarshalErr)
	}
	if claimErr := workflowStateClaimable(&state, recipe); claimErr != nil {
		_ = s.Release(ctx, recipe, id, token)
		return nil, false, false, claimErr
	}
	state.ClaimToken = ""
	state.ClaimedAt = time.Time{}
	return &workflowStateClaim{
		Recipe: normalizeWorkflowRecipeName(recipe),
		ID:     id,
		Token:  token,
		State:  &state,
	}, true, false, nil
}

func (s *workflowRedisToolStateStore) inspectLegacyRedisState(ctx context.Context, id string) error {
	legacy, err := s.client.Get(ctx, s.legacyKey(id)).Bytes()
	if errors.Is(err, redis.Nil) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect legacy workflow state in redis: %w", err)
	}
	var legacyState workflowPendingToolState
	if unmarshalErr := json.Unmarshal(legacy, &legacyState); unmarshalErr == nil && workflowStateRecipeMissing(&legacyState) {
		return errWorkflowStateUnscoped
	}
	return nil
}

func (s *workflowRedisToolStateStore) Renew(ctx context.Context, recipe config.RecipeName, id, token string) error {
	result, err := workflowRedisRenewScript.Run(
		ctx,
		s.client,
		[]string{s.key(recipe, id), s.claimKey(recipe, id)},
		token,
		strconv.FormatInt(currentWorkflowStateClaimLease().Milliseconds(), 10),
	).Result()
	if err != nil {
		return fmt.Errorf("renew workflow state in redis: %w", err)
	}
	accepted, _ := result.(int64)
	if accepted != 1 {
		return errWorkflowStateClaimNotHeld(id)
	}
	return nil
}

func (s *workflowRedisToolStateStore) Commit(ctx context.Context, recipe config.RecipeName, id, token string) error {
	result, err := workflowRedisCommitScript.Run(
		ctx,
		s.client,
		[]string{s.key(recipe, id), s.claimKey(recipe, id)},
		token,
	).Result()
	if err != nil {
		return fmt.Errorf("commit workflow state in redis: %w", err)
	}
	accepted, _ := result.(int64)
	if accepted != 1 {
		return errWorkflowStateClaimNotHeld(id)
	}
	return nil
}

func (s *workflowRedisToolStateStore) Release(ctx context.Context, recipe config.RecipeName, id, token string) error {
	data, err := s.client.Get(ctx, s.key(recipe, id)).Bytes()
	if errors.Is(err, redis.Nil) {
		return errWorkflowStateClaimNotHeld(id)
	}
	if err != nil {
		return fmt.Errorf("read workflow state from redis: %w", err)
	}
	var state workflowPendingToolState
	if parseErr := json.Unmarshal(data, &state); parseErr != nil {
		return fmt.Errorf("parse workflow state: %w", parseErr)
	}
	if !workflowClaimTokenMatches(state.ClaimToken, token) {
		return errWorkflowStateClaimNotHeld(id)
	}
	released, err := marshalWorkflowStateWithClaim(&state, "", time.Time{})
	if err != nil {
		return err
	}
	result, err := workflowRedisReleaseScript.Run(
		ctx,
		s.client,
		[]string{s.key(recipe, id), s.claimKey(recipe, id)},
		token,
		released,
	).Result()
	if err != nil {
		return fmt.Errorf("release workflow state in redis: %w", err)
	}
	accepted, _ := result.(int64)
	if accepted != 1 {
		return errWorkflowStateClaimNotHeld(id)
	}
	return nil
}

func (s *workflowRedisToolStateStore) Clear(ctx context.Context) error {
	var cursor uint64
	for {
		keys, next, err := s.client.Scan(ctx, cursor, s.keyPrefix+"*", 100).Result()
		if err != nil {
			return fmt.Errorf("scan workflow states in redis: %w", err)
		}
		if len(keys) > 0 {
			if err := s.client.Del(ctx, keys...).Err(); err != nil {
				return fmt.Errorf("clear workflow states in redis: %w", err)
			}
		}
		if next == 0 {
			return nil
		}
		cursor = next
	}
}

func (s *workflowRedisToolStateStore) Close() error {
	var err error
	s.closeOnce.Do(func() {
		if s.client != nil {
			err = s.client.Close()
		}
	})
	return err
}

func (s *workflowRedisToolStateStore) key(recipe config.RecipeName, id string) string {
	namespaced, err := workflowNamespacedStateID(recipe, id)
	if err != nil {
		return s.keyPrefix + id
	}
	return s.keyPrefix + namespaced
}

func (s *workflowRedisToolStateStore) claimKey(recipe config.RecipeName, id string) string {
	return s.key(recipe, id) + ":claim"
}

func (s *workflowRedisToolStateStore) legacyKey(id string) string {
	return s.keyPrefix + id
}

func workflowRedisScriptBytes(value interface{}) ([]byte, bool) {
	switch typed := value.(type) {
	case string:
		return []byte(typed), true
	case []byte:
		return typed, true
	default:
		return nil, false
	}
}

func workflowRedisResultIsConflict(value interface{}) bool {
	data, ok := workflowRedisScriptBytes(value)
	return ok && string(data) == workflowRedisClaimConflict
}

func marshalWorkflowStateWithClaim(state *workflowPendingToolState, token string, claimedAt time.Time) ([]byte, error) {
	if state == nil {
		return nil, fmt.Errorf("workflow tool state missing")
	}
	clone := *state
	clone.ClaimToken = token
	clone.ClaimedAt = claimedAt
	data, err := json.Marshal(&clone)
	if err != nil {
		return nil, fmt.Errorf("marshal workflow state: %w", err)
	}
	if sizeErr := checkPayloadSize(data); sizeErr != nil {
		return nil, sizeErr
	}
	return data, nil
}

var workflowRedisPutScript = redis.NewScript(`
if redis.call("GET", KEYS[2]) then
  return 0
end
local ttl = tonumber(ARGV[2]) or 0
if ttl > 0 then
  redis.call("SET", KEYS[1], ARGV[1], "PX", ttl)
else
  redis.call("SET", KEYS[1], ARGV[1])
end
return 1
`)

var workflowRedisReplaceScript = redis.NewScript(`
local value = redis.call("GET", KEYS[1])
if not value then
  return 0
end
local needle = '"claim_token":"' .. ARGV[1] .. '"'
if not string.find(value, needle, 1, true) then
  return 0
end
local ttl = tonumber(ARGV[3]) or 0
if ttl > 0 then
  redis.call("SET", KEYS[1], ARGV[2], "PX", ttl)
else
  redis.call("SET", KEYS[1], ARGV[2])
end
redis.call("DEL", KEYS[2])
return 1
`)

var workflowRedisClaimScript = redis.NewScript(`
local value = redis.call("GET", KEYS[1])
if not value then
  return false
end
local live = redis.call("GET", KEYS[2])
if live then
  local needle = '"claim_token":"' .. live .. '"'
  if string.find(value, needle, 1, true) then
    return false
  end
end
-- ARGV[4] is the snapshot from the pre-script GET. Refuse to persist a
-- claimed copy of that generation if another claimant already advanced it.
if value ~= ARGV[4] then
  return ARGV[6]
end
if ARGV[5] == "expire" then
  redis.call("DEL", KEYS[1], KEYS[2])
  return false
end
local ttl = redis.call("PTTL", KEYS[1])
local lease = tonumber(ARGV[3]) or 0
if ttl and ttl > 0 and lease > ttl then
  ttl = lease
end
redis.call("SET", KEYS[1], ARGV[2])
if ttl and ttl > 0 then
  redis.call("PEXPIRE", KEYS[1], ttl)
end
redis.call("SET", KEYS[2], ARGV[1], "PX", lease)
return ARGV[2]
`)

var workflowRedisCommitScript = redis.NewScript(`
local value = redis.call("GET", KEYS[1])
local needle = '"claim_token":"' .. ARGV[1] .. '"'
if not value then
  redis.call("DEL", KEYS[2])
  return 1
end
if string.find(value, needle, 1, true) then
  redis.call("DEL", KEYS[1], KEYS[2])
  return 1
end
return 0
`)

var workflowRedisReleaseScript = redis.NewScript(`
local value = redis.call("GET", KEYS[1])
if not value then
  return 0
end
local needle = '"claim_token":"' .. ARGV[1] .. '"'
if not string.find(value, needle, 1, true) then
  return 0
end
local ttl = redis.call("PTTL", KEYS[1])
redis.call("SET", KEYS[1], ARGV[2])
if ttl and ttl > 0 then
  redis.call("PEXPIRE", KEYS[1], ttl)
end
redis.call("DEL", KEYS[2])
return 1
`)

var workflowRedisRenewScript = redis.NewScript(`
local value = redis.call("GET", KEYS[1])
if not value then
  return 0
end
local needle = '"claim_token":"' .. ARGV[1] .. '"'
if not string.find(value, needle, 1, true) then
  return 0
end
local ttl = redis.call("PTTL", KEYS[1])
local lease = tonumber(ARGV[2]) or 0
if ttl and ttl > 0 and lease > ttl then
  redis.call("PEXPIRE", KEYS[1], lease)
end
redis.call("SET", KEYS[2], ARGV[1], "PX", lease)
return 1
`)
