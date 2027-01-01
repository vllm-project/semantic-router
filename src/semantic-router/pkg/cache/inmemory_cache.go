//go:build !windows

package cache

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// defaultEmbeddingMemoSize bounds the embedding memo. Each entry costs roughly
// embedding_dim * 4 bytes (e.g. ~1KB at 256 dims), so 512 entries is well under
// a few MB even for 1024-dim models.
const defaultEmbeddingMemoSize = 512

// InMemoryCache provides a high-performance semantic cache over embeddings held in memory
type InMemoryCache struct {
	embeddingProvider   embedding.Provider
	entries             []CacheEntry
	entryMap            map[string]int // requestID -> index for O(1) lookup
	exactEntries        map[string]exactMemoryEntry
	exactExpiries       exactExpiryHeap
	exactNextSweep      time.Time   // expiry exactSweepTimer is armed for
	exactSweepTimer     *time.Timer // fires a sweep at exactNextSweep
	exactClosed         bool        // stops exactSweepTimer after Close
	mu                  sync.RWMutex
	similarityThreshold float32
	maxEntries          int
	ttlSeconds          int
	enabled             bool
	hitCount            int64
	missCount           int64
	lastCleanupTime     *time.Time
	evictionPolicy      EvictionPolicy
	evictionPolicyType  EvictionPolicyType // Track the policy type for optimized eviction

	// O(1) eviction tracking
	optimizedLRU    *LRUPolicy
	optimizedLFU    *LFUPolicy
	optimizedFIFO   *FIFOPolicy
	optimizedShadow *ShadowCachePolicy
	shadowPending   map[string]shadowPendingEntry
	expirationHeap  *ExpirationHeap

	hnswIndex        *HNSWIndex
	useHNSW          bool
	hnswNeedsRebuild bool // true while the HNSW graph is stale relative to entries
	hnswEfSearch     int  // Search-time ef parameter
	// embeddingDeployment names the deployment entries are embedded with;
	// embeddingView is the view they read.
	embeddingDeployment string
	embeddingView       embedding.Options

	// embMemo deduplicates query-embedding inference: a cache-miss request
	// otherwise embeds the same query twice (lookup + pending write), so the
	// memo turns the second compute into a memory hit.
	//
	// An embedding is a deterministic pure function of (query text, configured
	// model), so memoizing it is always correct: the worst case under a race is
	// a redundant recompute, never a wrong vector.
	embMemo *embedding.Memo

	// Background cleanup
	cleanupTicker *time.Ticker
	stopCleanup   chan struct{}
	cleanupDone   chan struct{}
	closeOnce     sync.Once
}

// InMemoryCacheOptions contains configuration parameters for the in-memory cache
type InMemoryCacheOptions struct {
	EmbeddingProvider   embedding.Provider
	SimilarityThreshold float32
	MaxEntries          int
	TTLSeconds          int
	Enabled             bool
	EvictionPolicy      EvictionPolicyType
	ShadowCache         *ShadowCacheOptions
	UseHNSW             bool // Enable HNSW index for faster search
	HNSWM               int  // Number of bi-directional links (default: 16)
	HNSWEfConstruction  int  // Size of dynamic candidate list during construction (default: 200)
	HNSWEfSearch        int  // Size of dynamic candidate list during search (default: 50)
	// EmbeddingDeployment names the deployment entries are embedded with,
	// and EmbeddingDimension and EmbeddingLayer the view they read (zero:
	// the provider's full output).
	EmbeddingDeployment string
	EmbeddingDimension  int
	EmbeddingLayer      int
}

const maxShadowPendingEntries = 1024

type shadowPendingEntry struct {
	entry        CacheEntry
	prefixKey    string
	promptTokens int
	stagedAt     time.Time
}

func attachInMemoryEvictionPolicy(cache *InMemoryCache, policy EvictionPolicyType, shadowOpts *ShadowCacheOptions) {
	switch policy {
	case LRUEvictionPolicyType:
		cache.optimizedLRU = NewLRUPolicy()
		cache.evictionPolicy = cache.optimizedLRU
		logging.ComponentDebugEvent("cache", "inmemory_cache_eviction_policy_initialized", map[string]interface{}{
			"policy": "lru",
		})
	case LFUEvictionPolicyType:
		cache.optimizedLFU = NewLFUPolicy()
		cache.evictionPolicy = cache.optimizedLFU
		logging.ComponentDebugEvent("cache", "inmemory_cache_eviction_policy_initialized", map[string]interface{}{
			"policy": "lfu",
		})
	case ShadowCacheEvictionPolicyType:
		cache.optimizedShadow = NewShadowCachePolicy(shadowOpts)
		cache.shadowPending = make(map[string]shadowPendingEntry)
		cache.evictionPolicy = cache.optimizedShadow
		logging.ComponentDebugEvent("cache", "inmemory_cache_eviction_policy_initialized", map[string]interface{}{
			"policy": "shadowcache",
		})
	default: // FIFO
		cache.optimizedFIFO = NewFIFOPolicy()
		cache.evictionPolicy = cache.optimizedFIFO
		logging.ComponentDebugEvent("cache", "inmemory_cache_eviction_policy_initialized", map[string]interface{}{
			"policy": "fifo",
		})
	}
}

func attachInMemoryHNSW(cache *InMemoryCache, options InMemoryCacheOptions, efSearch int) {
	if !options.UseHNSW {
		return
	}
	M := options.HNSWM
	if M <= 0 {
		M = 16 // Default value
	}
	efConstruction := options.HNSWEfConstruction
	if efConstruction <= 0 {
		efConstruction = 200 // Default value
	}
	cache.hnswIndex = newHNSWIndex(M, efConstruction)
	logging.ComponentDebugEvent("cache", "inmemory_cache_hnsw_initialized", map[string]interface{}{
		"hnsw_m":               M,
		"hnsw_ef_construction": efConstruction,
		"hnsw_ef_search":       efSearch,
	})
}

func startInMemoryTTLCleanup(cache *InMemoryCache, options InMemoryCacheOptions) {
	if !options.Enabled || options.TTLSeconds <= 0 {
		return
	}
	cache.stopCleanup = make(chan struct{})
	cache.cleanupDone = make(chan struct{})
	cleanupInterval := time.Duration(options.TTLSeconds/2) * time.Second
	if cleanupInterval < 10*time.Second {
		cleanupInterval = 10 * time.Second // Minimum 10 seconds
	}
	cache.cleanupTicker = time.NewTicker(cleanupInterval)
	go cache.backgroundCleanup()
	logging.ComponentDebugEvent("cache", "inmemory_cache_cleanup_started", map[string]interface{}{
		"interval_seconds": cleanupInterval.Seconds(),
	})
}

// NewInMemoryCache initializes a new in-memory semantic cache instance
func NewInMemoryCache(options InMemoryCacheOptions) *InMemoryCache {
	// Set HNSW search ef parameter
	efSearch := options.HNSWEfSearch
	if efSearch <= 0 {
		efSearch = 50 // Default value
	}

	view := embedding.Options{Dimension: options.EmbeddingDimension, Layer: options.EmbeddingLayer}

	logging.ComponentEvent("cache", "inmemory_cache_init_started", map[string]interface{}{
		"enabled":              options.Enabled,
		"max_entries":          options.MaxEntries,
		"ttl_seconds":          options.TTLSeconds,
		"similarity_threshold": options.SimilarityThreshold,
		"eviction_policy":      options.EvictionPolicy,
		"use_hnsw":             options.UseHNSW,
		"embedding_deployment": options.EmbeddingDeployment,
	})

	cache := &InMemoryCache{
		entries:             []CacheEntry{},
		entryMap:            make(map[string]int),
		exactEntries:        make(map[string]exactMemoryEntry),
		similarityThreshold: options.SimilarityThreshold,
		maxEntries:          options.MaxEntries,
		ttlSeconds:          options.TTLSeconds,
		enabled:             options.Enabled,
		evictionPolicyType:  options.EvictionPolicy,
		expirationHeap:      NewExpirationHeap(),
		useHNSW:             options.UseHNSW,
		hnswEfSearch:        efSearch,
		embeddingDeployment: options.EmbeddingDeployment,
		embeddingView:       view,
		embeddingProvider:   embedding.WithOptions(options.EmbeddingProvider, view),
		embMemo:             embedding.NewMemo(defaultEmbeddingMemoSize),
	}

	logging.ComponentEvent("cache", "inmemory_cache_initialized", map[string]interface{}{
		"enabled":              options.Enabled,
		"max_entries":          options.MaxEntries,
		"ttl_seconds":          options.TTLSeconds,
		"similarity_threshold": options.SimilarityThreshold,
		"eviction_policy":      options.EvictionPolicy,
		"use_hnsw":             options.UseHNSW,
		"hnsw_ef_search":       efSearch,
		"embedding_deployment": options.EmbeddingDeployment,
	})

	attachInMemoryEvictionPolicy(cache, options.EvictionPolicy, options.ShadowCache)
	attachInMemoryHNSW(cache, options, efSearch)
	startInMemoryTTLCleanup(cache, options)

	return cache
}

// IsEnabled returns the current cache activation status
func (c *InMemoryCache) IsEnabled() bool {
	return c.enabled
}

// CheckConnection verifies the cache connection is healthy
// For in-memory cache, this is always healthy (no external connection)
func (c *InMemoryCache) CheckConnection(_ context.Context) error {
	// In-memory cache has no external connection to check
	return nil
}

// generateEmbedding returns an embedding for text using the configured model,
// served from the embedding memo when the same text was embedded recently
// (e.g. the lookup + pending-write pair of a single cache-miss request).
func (c *InMemoryCache) generateEmbedding(ctx context.Context, text string) ([]float32, error) {
	if err := ctxErr(ctx); err != nil {
		return nil, err
	}
	if c.embMemo != nil {
		return c.embMemo.GetOrCompute(text, func() ([]float32, error) {
			return c.computeEmbedding(ctx, text)
		})
	}
	return c.computeEmbedding(ctx, text)
}

// computeEmbedding runs the configured embedding model for text (no caching).
func (c *InMemoryCache) semanticEmbeddingProvider() embedding.Provider { return c.embeddingProvider }

func (c *InMemoryCache) computeEmbedding(ctx context.Context, text string) ([]float32, error) {
	return invokeCacheEmbedding(ctx, c.embeddingProvider, text)
}

// AddPendingRequest stores a request that is awaiting its response
func (c *InMemoryCache) AddPendingRequest(
	requestID string,
	model string,
	query string,
	requestBody []byte,
	ttlSeconds int,
) error {
	start := time.Now()

	if !c.enabled {
		return nil
	}

	// Handle TTL=0: skip caching entirely
	if ttlSeconds == 0 {
		logging.Debugf("InMemoryCache.AddPendingRequest: skipping cache (ttl_seconds=0)")
		return nil
	}

	// Determine effective TTL: use provided value or fall back to cache default
	effectiveTTL := ttlSeconds
	if ttlSeconds == -1 {
		effectiveTTL = c.ttlSeconds
	}

	// Generate semantic embedding using the configured model
	embedding, err := c.generateEmbedding(context.Background(), query)
	if err != nil {
		metrics.RecordCacheOperation("memory", "add_pending", "error", time.Since(start).Seconds())
		return fmt.Errorf("failed to generate embedding: %w", err)
	}

	polarityTokens := tokenizeForPolarity(query, nil)
	var shadowPfx string
	var shadowToks int
	if c.evictionPolicyType == ShadowCacheEvictionPolicyType && c.optimizedShadow != nil {
		shadowPfx, shadowToks = extractPrefixKey(model, requestBody)
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	// Remove expired entries to maintain cache hygiene, but defer the HNSW rebuild to the insertion below if HNSW is enabled.
	c.cleanupExpiredEntriesDeferred()

	// Create cache entry for the pending request
	now := time.Now()
	entry := CacheEntry{
		RequestID:      requestID,
		RequestBody:    requestBody,
		Model:          model,
		Query:          query,
		polarityTokens: polarityTokens,
		Embedding:      embedding,
		Timestamp:      now,
		LastAccessAt:   now,
		HitCount:       0,
		TTLSeconds:     ttlSeconds,
	}

	// Calculate expiration time if TTL is set
	if effectiveTTL > 0 {
		entry.ExpiresAt = now.Add(time.Duration(effectiveTTL) * time.Second)
	}

	// Under ShadowCache on a full cache, stage pending requests outside the
	// resident set until UpdateWithResponse completes so we never evict a usable
	// resident entry before a replacement response exists or fail completion on
	// admission rejection.
	if c.maxEntries > 0 && len(c.entries) >= c.maxEntries {
		if c.evictionPolicyType == ShadowCacheEvictionPolicyType && c.optimizedShadow != nil {
			c.stageShadowPendingLocked(requestID, shadowPendingEntry{
				entry:        entry,
				prefixKey:    shadowPfx,
				promptTokens: shadowToks,
				stagedAt:     now,
			})
			metrics.RecordCacheOperation("memory", "add_pending", "staged", time.Since(start).Seconds())
			return nil
		}
		c.evictOne()
	}

	c.entries = append(c.entries, entry)
	entryIndex := len(c.entries) - 1
	c.entryMap[requestID] = entryIndex

	// Register with optimized eviction policy for O(1) eviction
	c.registerEntryWithEvictionPolicyShadow(entryIndex, requestID, shadowPfx, query, shadowToks, true)

	// Register with expiration heap for efficient TTL cleanup
	if effectiveTTL > 0 {
		c.expirationHeap.Add(requestID, entryIndex, entry.ExpiresAt)
	}

	// Add to HNSW index if enabled. Do not call c.hnswIndex.addNode directly to keep in sync with entries slice when evictions/cleanups occurred.
	c.addEntryToHNSWIndex(entryIndex, embedding)

	logging.Debugf("InMemoryCache.AddPendingRequest: added pending entry (total entries: %d, embedding_dim: %d, useHNSW: %t, ttl=%d)",
		len(c.entries), len(embedding), c.useHNSW, effectiveTTL)

	// Record metrics
	metrics.RecordCacheOperation("memory", "add_pending", "success", time.Since(start).Seconds())
	metrics.UpdateCacheEntries("memory", len(c.entries))

	return nil
}

// UpdateWithResponse completes a pending request by adding the response
func (c *InMemoryCache) UpdateWithResponse(requestID string, responseBody []byte, ttlSeconds int) error {
	start := time.Now()

	if !c.enabled {
		return nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	if c.shadowPending != nil {
		if pending, ok := c.shadowPending[requestID]; ok {
			delete(c.shadowPending, requestID)
			return c.completeShadowPendingLocked(requestID, pending, responseBody, ttlSeconds, start)
		}
	}

	// Clean up expired entries during the update
	c.cleanupExpiredEntries()

	// Locate the pending request and complete it
	now := time.Now()
	// Fast path: use entryMap for O(1) lookup
	targetIdx := -1
	if idx, ok := c.entryMap[requestID]; ok && idx >= 0 && idx < len(c.entries) &&
		c.entries[idx].RequestID == requestID && c.entries[idx].ResponseBody == nil {
		targetIdx = idx
	}
	// Fallback to linear search if not found
	if targetIdx == -1 {
		for i, entry := range c.entries {
			if entry.RequestID == requestID && entry.ResponseBody == nil {
				targetIdx = i
				c.entryMap[requestID] = i
				break
			}
		}
	}
	// No matching pending request found
	if targetIdx == -1 {
		metrics.RecordCacheOperation("memory", "update_response", "error", time.Since(start).Seconds())
		return fmt.Errorf("no pending request found for request ID: %s", requestID)
	}

	// Complete the cache entry with the response
	c.entries[targetIdx].ResponseBody = responseBody
	c.entries[targetIdx].Timestamp = now
	c.entries[targetIdx].LastAccessAt = now
	// Update TTL if provided (ttlSeconds != -1)
	// If ttlSeconds == 0, this means we shouldn't cache - but entry already exists, so just mark as complete
	if ttlSeconds != -1 {
		c.entries[targetIdx].TTLSeconds = ttlSeconds
		if ttlSeconds > 0 {
			c.entries[targetIdx].ExpiresAt = now.Add(time.Duration(ttlSeconds) * time.Second)
			// Update expiration heap with new expiration time
			c.expirationHeap.UpdateExpiration(requestID, c.entries[targetIdx].ExpiresAt)
		}
	}

	// Record successful completion
	logging.Debugf("InMemoryCache.UpdateWithResponse: updated entry with response (response_size: %d bytes, ttl=%d)",
		len(responseBody), c.entries[targetIdx].TTLSeconds)
	metrics.RecordCacheOperation("memory", "update_response", "success", time.Since(start).Seconds())
	return nil
}

// AddEntry stores a complete request-response pair in the cache
func (c *InMemoryCache) AddEntry(
	ctx context.Context,
	requestID string,
	model string,
	query string,
	requestBody []byte,
	responseBody []byte,
	ttlSeconds int,
) error {
	start := time.Now()

	if !c.enabled {
		return nil
	}

	if ttlSeconds == 0 {
		logging.Debugf("InMemoryCache.AddEntry: skipping cache (ttl_seconds=0)")
		return nil
	}

	effectiveTTL := ttlSeconds
	if ttlSeconds == -1 {
		effectiveTTL = c.ttlSeconds
	}

	// Generate semantic embedding using the configured model
	embedding, err := c.generateEmbedding(ctx, query)
	if err != nil {
		metrics.RecordCacheOperation("memory", "add_entry", "error", time.Since(start).Seconds())
		return fmt.Errorf("failed to generate embedding: %w", err)
	}

	polarityTokens := tokenizeForPolarity(query, nil)
	var shadowPfx string
	var shadowToks int
	if c.evictionPolicyType == ShadowCacheEvictionPolicyType && c.optimizedShadow != nil {
		shadowPfx, shadowToks = extractPrefixKey(model, requestBody)
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	// Cancelled during the embed: publish nothing.
	if err := ctxErr(ctx); err != nil {
		metrics.RecordCacheOperation("memory", "add_entry", "canceled", time.Since(start).Seconds())
		return err
	}

	// Remove expired entries to maintain cache hygiene, but defer the HNSW rebuild to the insertion below if HNSW is enabled.
	c.cleanupExpiredEntriesDeferred()

	// Check if eviction is needed before adding the new entry
	shadowRecorded := false
	if c.maxEntries > 0 && len(c.entries) >= c.maxEntries {
		if c.evictionPolicyType == ShadowCacheEvictionPolicyType && c.optimizedShadow != nil {
			victimIdx, admit := c.optimizedShadow.EvaluateCandidateSwapWithQuery(requestID, shadowPfx, query, shadowToks)
			if !admit || victimIdx < 0 || victimIdx >= len(c.entries) {
				metrics.RecordCacheOperation("memory", "add_entry", "rejected", time.Since(start).Seconds())
				return nil
			}
			shadowRecorded = true
			c.evictAtIndex(victimIdx)
		} else {
			c.evictOne()
		}
	}

	now := time.Now()
	entry := CacheEntry{
		RequestID:      requestID,
		RequestBody:    requestBody,
		ResponseBody:   responseBody,
		Model:          model,
		Query:          query,
		polarityTokens: polarityTokens,
		Embedding:      embedding,
		Timestamp:      now,
		LastAccessAt:   now,
		HitCount:       0,
		TTLSeconds:     ttlSeconds,
	}

	// Calculate expiration time if TTL is set
	if effectiveTTL > 0 {
		entry.ExpiresAt = now.Add(time.Duration(effectiveTTL) * time.Second)
	}

	c.entries = append(c.entries, entry)
	entryIndex := len(c.entries) - 1
	c.entryMap[requestID] = entryIndex

	// Register with optimized eviction policy for O(1) eviction
	c.registerEntryWithEvictionPolicyShadow(entryIndex, requestID, shadowPfx, query, shadowToks, !shadowRecorded)

	// Register with expiration heap for efficient TTL cleanup
	if effectiveTTL > 0 {
		c.expirationHeap.Add(requestID, entryIndex, entry.ExpiresAt)
	}

	// Add to HNSW index if enabled. Do not call c.hnswIndex.addNode directly to keep in sync with entries slice when evictions/cleanups occurred.
	c.addEntryToHNSWIndex(entryIndex, embedding)

	logging.Debugf("InMemoryCache.AddEntry: added complete entry (total entries: %d, request_size: %d, response_size: %d, useHNSW: %t, ttl=%d)",
		len(c.entries), len(requestBody), len(responseBody), c.useHNSW, effectiveTTL)
	logging.LogEvent("cache_entry_added", map[string]interface{}{
		"backend": "memory",
		"query":   query,
		"model":   model,
		"useHNSW": c.useHNSW,
	})

	// Record success metrics
	metrics.RecordCacheOperation("memory", "add_entry", "success", time.Since(start).Seconds())
	metrics.UpdateCacheEntries("memory", len(c.entries))

	return nil
}

// ===== HNSW Index Implementation =====

// rebuildHNSWIndex rebuilds the HNSW index from scratch.
// Caller must hold a write lock.
func (c *InMemoryCache) rebuildHNSWIndex() {
	if !c.useHNSW || c.hnswIndex == nil {
		c.hnswNeedsRebuild = false
		return
	}

	logging.Debugf("InMemoryCache: Rebuilding HNSW index with %d entries", len(c.entries))

	// Clear the existing index
	c.hnswIndex.nodes = []*HNSWNode{}
	c.hnswIndex.nodeIndex = make(map[int]*HNSWNode) // Clear O(1) lookup map
	c.hnswIndex.entryPoint = -1
	c.hnswIndex.maxLayer = -1

	// Rebuild by adding all entries
	for i, entry := range c.entries {
		if len(entry.Embedding) > 0 {
			c.hnswIndex.addNode(i, entry.Embedding, c.entries)
		}
	}

	logging.Debugf("InMemoryCache: HNSW index rebuilt with %d nodes", len(c.hnswIndex.nodes))
	c.hnswNeedsRebuild = false
}

// ObserveUpstreamLatency feeds measured upstream latency and prompt-prefix hit
// status into ShadowCache's online (P, R) physics calibrator when enabled.
func (c *InMemoryCache) ObserveUpstreamLatency(latencySec float64, promptTokens int, prefixHit bool) {
	if c.optimizedShadow != nil {
		c.optimizedShadow.ObserveLatency(latencySec, promptTokens, prefixHit)
	}
}

func (c *InMemoryCache) stageShadowPendingLocked(requestID string, staged shadowPendingEntry) {
	if c.shadowPending == nil {
		c.shadowPending = make(map[string]shadowPendingEntry)
	}
	if _, exists := c.shadowPending[requestID]; !exists && len(c.shadowPending) >= maxShadowPendingEntries {
		var oldestID string
		var oldestTime time.Time
		for id, p := range c.shadowPending {
			if oldestID == "" || p.stagedAt.Before(oldestTime) {
				oldestID = id
				oldestTime = p.stagedAt
			}
		}
		if oldestID != "" {
			delete(c.shadowPending, oldestID)
		}
	}
	c.shadowPending[requestID] = staged
}

func (c *InMemoryCache) completeShadowPendingLocked(
	requestID string,
	pending shadowPendingEntry,
	responseBody []byte,
	ttlSeconds int,
	start time.Time,
) error {
	c.cleanupExpiredEntriesDeferred()

	if ttlSeconds == 0 {
		metrics.RecordCacheOperation("memory", "update_response", "skipped", time.Since(start).Seconds())
		return nil
	}

	shadowRecorded := false
	if c.maxEntries > 0 && len(c.entries) >= c.maxEntries {
		if c.optimizedShadow != nil {
			victimIdx, admit := c.optimizedShadow.EvaluateCandidateSwapWithQuery(
				requestID, pending.prefixKey, pending.entry.Query, pending.promptTokens,
			)
			if !admit || victimIdx < 0 || victimIdx >= len(c.entries) {
				metrics.RecordCacheOperation("memory", "update_response", "rejected", time.Since(start).Seconds())
				return nil
			}
			shadowRecorded = true
			c.evictAtIndex(victimIdx)
		} else {
			c.evictOne()
		}
	}

	now := time.Now()
	entry := pending.entry
	entry.ResponseBody = responseBody
	entry.Timestamp = now
	entry.LastAccessAt = now
	effectiveTTL := entry.TTLSeconds
	if effectiveTTL == -1 {
		effectiveTTL = c.ttlSeconds
	}
	if ttlSeconds != -1 {
		entry.TTLSeconds = ttlSeconds
		effectiveTTL = ttlSeconds
	}
	if effectiveTTL > 0 {
		entry.ExpiresAt = now.Add(time.Duration(effectiveTTL) * time.Second)
	} else {
		entry.ExpiresAt = time.Time{}
	}

	c.entries = append(c.entries, entry)
	entryIndex := len(c.entries) - 1
	c.entryMap[requestID] = entryIndex
	c.registerEntryWithEvictionPolicyShadow(entryIndex, requestID, pending.prefixKey, entry.Query, pending.promptTokens, !shadowRecorded)
	if effectiveTTL > 0 {
		c.expirationHeap.Add(requestID, entryIndex, entry.ExpiresAt)
	}
	c.addEntryToHNSWIndex(entryIndex, entry.Embedding)

	metrics.RecordCacheOperation("memory", "update_response", "success", time.Since(start).Seconds())
	metrics.UpdateCacheEntries("memory", len(c.entries))
	return nil
}
