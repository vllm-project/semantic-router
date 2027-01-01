package sessiontelemetry

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/redis/go-redis/v9"
)

const (
	// DefaultExperienceHalfLifeHours is the continuous exponential decay
	// half-life applied to shared experience counts across Redis replica merges.
	DefaultExperienceHalfLifeHours = 72.0

	redisExperienceVersion       = 1
	redisExperienceMergeAttempts = 8
	redisExperienceMaxReplicas   = 256
	defaultReplicaSeqRetention   = 7 * 24 * time.Hour
	defaultExperienceStoreTTLOp  = 50 * time.Millisecond
)

// RouterExperienceStore persists and merges per-(model, revision) experience
// batches across router replicas.
type RouterExperienceStore interface {
	MergeBatch(ctx context.Context, batch RouterExperienceBatch) (RouterExperienceModelState, error)
	PullAll(ctx context.Context) (RouterExperienceFleetSnapshot, error)
	Close() error
}

// RouterExperienceEntryState holds continuous decayed counts and EWMAs for one
// (decision, tier, model) context.
type RouterExperienceEntryState struct {
	Decision                string    `json:"decision"`
	Tier                    int       `json:"tier"`
	Model                   string    `json:"model"`
	GoodFit                 float64   `json:"good_fit"`
	Underpowered            float64   `json:"underpowered"`
	Overprovisioned         float64   `json:"overprovisioned"`
	Failed                  float64   `json:"failed"`
	LatencyEWMA             float64   `json:"latency_ewma,omitempty"`
	LatencyObserved         bool      `json:"latency_observed,omitempty"`
	LatencyWeight           float64   `json:"latency_weight,omitempty"`
	CacheHitEWMA            float64   `json:"cache_hit_ewma,omitempty"`
	CacheWriteEWMA          float64   `json:"cache_write_ewma,omitempty"`
	CacheObserved           bool      `json:"cache_observed,omitempty"`
	CacheWeight             float64   `json:"cache_weight,omitempty"`
	InputCostMultiplierEWMA float64   `json:"input_cost_multiplier_ewma,omitempty"`
	InputCostObserved       bool      `json:"input_cost_observed,omitempty"`
	InputCostWeight         float64   `json:"input_cost_weight,omitempty"`
	TelemetrySamples        float64   `json:"telemetry_samples,omitempty"`
	DecayedAt               time.Time `json:"decayed_at"`
	LastUpdated             time.Time `json:"last_updated"`
}

// RouterExperienceBatch is an idempotent per-(replica, seq) delta batch for one
// (model, revision). When ReplicaID is set, Seq is 1-based and must be >= 1.
type RouterExperienceBatch struct {
	ReplicaID string
	Seq       uint64
	Model     string
	Revision  string
	DecayedAt time.Time
	Entries   []RouterExperienceEntryState
}

// RouterExperienceReplicaSeq records the highest merged sequence number per replica.
type RouterExperienceReplicaSeq struct {
	Seq       uint64    `json:"seq"`
	UpdatedAt time.Time `json:"updated_at"`
}

// RouterExperienceModelState is the authoritative merged state stored in one
// Redis Hash field per (model, revision).
type RouterExperienceModelState struct {
	Version     int                                   `json:"version"`
	Model       string                                `json:"model"`
	Revision    string                                `json:"revision"`
	Entries     map[string]RouterExperienceEntryState `json:"entries,omitempty"`
	ReplicaSeqs map[string]RouterExperienceReplicaSeq `json:"replica_seqs,omitempty"`
	DecayedAt   time.Time                             `json:"decayed_at"`
	UpdatedAt   time.Time                             `json:"updated_at"`
}

// RouterExperienceFleetSnapshot contains all active model-revision states
// returned by PullAll.
type RouterExperienceFleetSnapshot struct {
	Models []RouterExperienceModelState
}

type redisRouterExperienceStore struct {
	client  redis.UniversalClient
	timeout time.Duration
	ttl     time.Duration
	hashKey string
}

// NewRedisRouterExperienceStore creates a Redis-backed multi-replica experience store.
func NewRedisRouterExperienceStore(config RedisRouterSessionStoreConfig) (RouterExperienceStore, error) {
	if strings.TrimSpace(config.Address) == "" {
		return nil, fmt.Errorf("redis router experience store address is required")
	}
	timeout := config.Timeout
	if timeout <= 0 {
		timeout = defaultExperienceStoreTTLOp
	}
	client := redis.NewClient(&redis.Options{
		Addr:         config.Address,
		Password:     config.Password,
		DB:           config.Database,
		DialTimeout:  timeout,
		ReadTimeout:  timeout,
		WriteTimeout: timeout,
	})
	return NewRedisRouterExperienceStoreWithClient(client, config)
}

// NewRedisRouterExperienceStoreWithClient creates a Redis experience store using
// an existing UniversalClient (such as one built from global.stores.redis).
func NewRedisRouterExperienceStoreWithClient(
	client redis.UniversalClient,
	config RedisRouterSessionStoreConfig,
) (RouterExperienceStore, error) {
	if client == nil {
		return nil, fmt.Errorf("redis router experience store client is required")
	}
	timeout := config.Timeout
	if timeout <= 0 {
		timeout = defaultExperienceStoreTTLOp
	}
	return &redisRouterExperienceStore{
		client:  client,
		timeout: timeout,
		ttl:     config.TTL,
		hashKey: experienceHashKey(config.KeyPrefix),
	}, nil
}

func experienceHashKey(keyPrefix string) string {
	trimmed := strings.TrimRight(strings.TrimSpace(keyPrefix), ":")
	if trimmed == "" {
		return "vsr:router-experience:v1:state"
	}
	return trimmed + ":experience:v1:state"
}

// ExperienceModelField builds the Redis Hash field "<escapedModel>|<revHash>".
func ExperienceModelField(model, revision string) string {
	escapedModel := url.PathEscape(strings.TrimSpace(model))
	rev := strings.TrimSpace(revision)
	sum := sha256.Sum256([]byte(rev))
	revHash := hex.EncodeToString(sum[:6])
	return escapedModel + "|" + revHash
}

// ExperienceEntryMapKey builds a deterministic JSON map key for one entry.
func ExperienceEntryMapKey(decision string, tier int, model string) string {
	return url.QueryEscape(strings.TrimSpace(decision)) + "|" + strconv.Itoa(tier) + "|" + url.QueryEscape(strings.TrimSpace(model))
}

// ExponentialDecayFactor returns 2^(-dt / DefaultExperienceHalfLifeHours) for dt > 0, and 1.0 otherwise.
func ExponentialDecayFactor(dt time.Duration) float64 {
	if dt <= 0 {
		return 1.0
	}
	return math.Exp(-math.Ln2 * dt.Hours() / DefaultExperienceHalfLifeHours)
}

func (s *redisRouterExperienceStore) operationContext(ctx context.Context) (context.Context, context.CancelFunc) {
	if ctx == nil {
		ctx = context.Background()
	}
	if s.timeout <= 0 {
		return context.WithCancel(ctx)
	}
	if deadline, ok := ctx.Deadline(); ok && time.Until(deadline) <= s.timeout {
		return context.WithCancel(ctx)
	}
	return context.WithTimeout(ctx, s.timeout)
}

func (s *redisRouterExperienceStore) MergeBatch(
	ctx context.Context,
	batch RouterExperienceBatch,
) (RouterExperienceModelState, error) {
	model := strings.TrimSpace(batch.Model)
	if model == "" {
		return RouterExperienceModelState{}, fmt.Errorf("experience batch model is required")
	}
	batch.Model = model
	batch.Revision = strings.TrimSpace(batch.Revision)
	batch.ReplicaID = strings.TrimSpace(batch.ReplicaID)
	if batch.ReplicaID != "" && batch.Seq == 0 {
		return RouterExperienceModelState{}, fmt.Errorf("experience batch seq must be >= 1 when replica_id is set")
	}
	field := ExperienceModelField(batch.Model, batch.Revision)

	var lastErr error
	for range redisExperienceMergeAttempts {
		opCtx, cancel := s.operationContext(ctx)
		var result RouterExperienceModelState
		err := s.client.Watch(opCtx, func(tx *redis.Tx) error {
			var remote RouterExperienceModelState
			var hasRemote bool
			raw, err := tx.HGet(opCtx, s.hashKey, field).Bytes()
			switch {
			case errors.Is(err, redis.Nil):
			case err != nil:
				return err
			default:
				if unmarshalErr := json.Unmarshal(raw, &remote); unmarshalErr != nil {
					return fmt.Errorf("decode remote experience state: %w", unmarshalErr)
				}
				if remote.Version == redisExperienceVersion {
					hasRemote = true
				}
			}

			if hasRemote && batch.ReplicaID != "" {
				if seq, ok := remote.ReplicaSeqs[batch.ReplicaID]; ok && seq.Seq >= batch.Seq {
					result = remote
					return nil
				}
			}

			now := time.Now().UTC()
			merged := mergeExperienceStates(remote, hasRemote, batch, s.ttl, now)
			payload, err := json.Marshal(merged)
			if err != nil {
				return err
			}
			_, err = tx.TxPipelined(opCtx, func(pipe redis.Pipeliner) error {
				pipe.HSet(opCtx, s.hashKey, field, payload)
				if s.ttl > 0 {
					pipe.Expire(opCtx, s.hashKey, s.ttl)
				}
				return nil
			})
			if err == nil {
				result = merged
			}
			return err
		}, s.hashKey)
		cancel()

		if errors.Is(err, redis.TxFailedErr) {
			lastErr = err
			continue
		}
		if err != nil {
			return RouterExperienceModelState{}, err
		}
		return result, nil
	}
	return RouterExperienceModelState{}, lastErr
}

func mergeExperienceStates(
	remote RouterExperienceModelState,
	hasRemote bool,
	batch RouterExperienceBatch,
	ttl time.Duration,
	now time.Time,
) RouterExperienceModelState {
	tRef := batch.DecayedAt
	if hasRemote && remote.DecayedAt.After(tRef) {
		tRef = remote.DecayedAt
	}
	if hasRemote {
		for _, entry := range remote.Entries {
			if entry.DecayedAt.After(tRef) {
				tRef = entry.DecayedAt
			}
		}
	}
	for _, entry := range batch.Entries {
		if entry.DecayedAt.After(tRef) {
			tRef = entry.DecayedAt
		}
	}
	if tRef.IsZero() {
		tRef = now
	}

	mergedEntries := make(map[string]RouterExperienceEntryState)
	if hasRemote {
		for k, entry := range remote.Entries {
			decayed := decayEntryState(entry, tRef)
			key := k
			if key == "" {
				key = ExperienceEntryMapKey(decayed.Decision, decayed.Tier, decayed.Model)
			}
			mergedEntries[key] = decayed
		}
	}
	for _, entry := range batch.Entries {
		if strings.TrimSpace(entry.Model) == "" {
			entry.Model = batch.Model
		}
		decayedBatch := decayEntryState(normalizeEntryMetricWeights(entry), tRef)
		key := ExperienceEntryMapKey(decayedBatch.Decision, decayedBatch.Tier, decayedBatch.Model)
		if existing, ok := mergedEntries[key]; ok {
			mergedEntries[key] = combineDecayedEntryStates(existing, decayedBatch, tRef)
		} else {
			mergedEntries[key] = decayedBatch
		}
	}

	seqs := make(map[string]RouterExperienceReplicaSeq)
	if hasRemote {
		for replicaID, seq := range remote.ReplicaSeqs {
			seqs[replicaID] = seq
		}
	}
	if batch.ReplicaID != "" {
		seqs[batch.ReplicaID] = RouterExperienceReplicaSeq{
			Seq:       batch.Seq,
			UpdatedAt: now,
		}
	}
	pruneReplicaSeqs(seqs, batch.ReplicaID, ttl, now)

	return RouterExperienceModelState{
		Version:     redisExperienceVersion,
		Model:       batch.Model,
		Revision:    batch.Revision,
		Entries:     mergedEntries,
		ReplicaSeqs: seqs,
		DecayedAt:   tRef,
		UpdatedAt:   now,
	}
}

func normalizeEntryMetricWeights(entry RouterExperienceEntryState) RouterExperienceEntryState {
	fallbackWeight := entry.TelemetrySamples
	if fallbackWeight <= 0 {
		fallbackWeight = entry.GoodFit + entry.Underpowered + entry.Overprovisioned + entry.Failed
	}
	if fallbackWeight <= 0 {
		fallbackWeight = 1
	}
	if entry.LatencyWeight > 0 || entry.LatencyObserved || entry.LatencyEWMA > 0 {
		entry.LatencyObserved = true
		if entry.LatencyWeight <= 0 {
			entry.LatencyWeight = fallbackWeight
		}
	} else {
		entry.LatencyWeight = 0
	}
	if entry.CacheWeight > 0 || entry.CacheObserved || entry.CacheHitEWMA > 0 || entry.CacheWriteEWMA > 0 {
		entry.CacheObserved = true
		if entry.CacheWeight <= 0 {
			entry.CacheWeight = fallbackWeight
		}
	} else {
		entry.CacheWeight = 0
	}
	if entry.InputCostWeight > 0 || entry.InputCostObserved || entry.InputCostMultiplierEWMA > 0 {
		entry.InputCostObserved = true
		if entry.InputCostWeight <= 0 {
			entry.InputCostWeight = fallbackWeight
		}
	} else {
		entry.InputCostWeight = 0
	}
	return entry
}

func decayEntryState(entry RouterExperienceEntryState, tRef time.Time) RouterExperienceEntryState {
	if !entry.DecayedAt.IsZero() && tRef.After(entry.DecayedAt) {
		factor := ExponentialDecayFactor(tRef.Sub(entry.DecayedAt))
		entry.GoodFit *= factor
		entry.Underpowered *= factor
		entry.Overprovisioned *= factor
		entry.Failed *= factor
		entry.LatencyWeight *= factor
		entry.CacheWeight *= factor
		entry.InputCostWeight *= factor
		entry.TelemetrySamples *= factor
	}
	entry.DecayedAt = tRef
	return entry
}

func combineDecayedEntryStates(a, b RouterExperienceEntryState, tRef time.Time) RouterExperienceEntryState {
	latencyEWMA, latencyObs := BlendExperienceEWMA(
		a.LatencyEWMA, a.LatencyObserved, a.LatencyWeight, a.LastUpdated,
		b.LatencyEWMA, b.LatencyObserved, b.LatencyWeight, b.LastUpdated,
	)
	cacheHitEWMA, cacheHitObs := BlendExperienceEWMA(
		a.CacheHitEWMA, a.CacheObserved, a.CacheWeight, a.LastUpdated,
		b.CacheHitEWMA, b.CacheObserved, b.CacheWeight, b.LastUpdated,
	)
	cacheWriteEWMA, cacheWriteObs := BlendExperienceEWMA(
		a.CacheWriteEWMA, a.CacheObserved, a.CacheWeight, a.LastUpdated,
		b.CacheWriteEWMA, b.CacheObserved, b.CacheWeight, b.LastUpdated,
	)
	inputCostEWMA, inputCostObs := BlendExperienceEWMA(
		a.InputCostMultiplierEWMA, a.InputCostObserved, a.InputCostWeight, a.LastUpdated,
		b.InputCostMultiplierEWMA, b.InputCostObserved, b.InputCostWeight, b.LastUpdated,
	)
	return RouterExperienceEntryState{
		Decision:                a.Decision,
		Tier:                    a.Tier,
		Model:                   a.Model,
		GoodFit:                 a.GoodFit + b.GoodFit,
		Underpowered:            a.Underpowered + b.Underpowered,
		Overprovisioned:         a.Overprovisioned + b.Overprovisioned,
		Failed:                  a.Failed + b.Failed,
		LatencyEWMA:             latencyEWMA,
		LatencyObserved:         latencyObs,
		LatencyWeight:           a.LatencyWeight + b.LatencyWeight,
		CacheHitEWMA:            cacheHitEWMA,
		CacheWriteEWMA:          cacheWriteEWMA,
		CacheObserved:           cacheHitObs || cacheWriteObs,
		CacheWeight:             a.CacheWeight + b.CacheWeight,
		InputCostMultiplierEWMA: inputCostEWMA,
		InputCostObserved:       inputCostObs,
		InputCostWeight:         a.InputCostWeight + b.InputCostWeight,
		TelemetrySamples:        a.TelemetrySamples + b.TelemetrySamples,
		DecayedAt:               tRef,
		LastUpdated:             laterTime(a.LastUpdated, b.LastUpdated),
	}
}

// BlendExperienceEWMA combines two weighted EWMA observations, preserving valid
// zero observations (such as a 0% cache hit rate) while ignoring unobserved
// entries.
func BlendExperienceEWMA(
	valA float64, obsA bool, weightA float64, timeA time.Time,
	valB float64, obsB bool, weightB float64, timeB time.Time,
) (float64, bool) {
	if !obsA && !obsB {
		return 0, false
	}
	if !obsA {
		return valB, true
	}
	if !obsB {
		return valA, true
	}
	total := weightA + weightB
	if total > 0 {
		return (valA*weightA + valB*weightB) / total, true
	}
	if timeB.After(timeA) {
		return valB, true
	}
	return valA, true
}

func pruneReplicaSeqs(seqs map[string]RouterExperienceReplicaSeq, keepID string, ttl time.Duration, now time.Time) {
	if len(seqs) == 0 {
		return
	}
	retention := ttl
	if retention <= 0 {
		retention = defaultReplicaSeqRetention
	}
	for id, seq := range seqs {
		if id == keepID {
			continue
		}
		if !seq.UpdatedAt.IsZero() && now.Sub(seq.UpdatedAt) > retention {
			delete(seqs, id)
		}
	}
	if len(seqs) <= redisExperienceMaxReplicas {
		return
	}
	type seqItem struct {
		id string
		at time.Time
	}
	items := make([]seqItem, 0, len(seqs))
	for id, seq := range seqs {
		if id == keepID {
			continue
		}
		items = append(items, seqItem{id: id, at: seq.UpdatedAt})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].at.Equal(items[j].at) {
			return items[i].id < items[j].id
		}
		return items[i].at.Before(items[j].at)
	})
	excess := len(seqs) - redisExperienceMaxReplicas
	for i := 0; i < excess && i < len(items); i++ {
		delete(seqs, items[i].id)
	}
}

func (s *redisRouterExperienceStore) PullAll(ctx context.Context) (RouterExperienceFleetSnapshot, error) {
	opCtx, cancel := s.operationContext(ctx)
	defer cancel()

	rawMap, err := s.client.HGetAll(opCtx, s.hashKey).Result()
	if errors.Is(err, redis.Nil) {
		return RouterExperienceFleetSnapshot{}, nil
	}
	if err != nil {
		return RouterExperienceFleetSnapshot{}, err
	}
	if len(rawMap) == 0 {
		return RouterExperienceFleetSnapshot{}, nil
	}

	fields := make([]string, 0, len(rawMap))
	for field := range rawMap {
		fields = append(fields, field)
	}
	sort.Strings(fields)

	var fleet RouterExperienceFleetSnapshot
	for _, field := range fields {
		var state RouterExperienceModelState
		if err := json.Unmarshal([]byte(rawMap[field]), &state); err != nil {
			return RouterExperienceFleetSnapshot{}, fmt.Errorf("decode model experience state %q: %w", field, err)
		}
		if state.Version == redisExperienceVersion {
			fleet.Models = append(fleet.Models, state)
		}
	}
	return fleet, nil
}

func (s *redisRouterExperienceStore) Close() error {
	return s.client.Close()
}
