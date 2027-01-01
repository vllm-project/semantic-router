package cache

import (
	"context"
	"crypto/md5" //nolint:gosec
	"fmt"
	"math"
	"sync/atomic"
	"time"

	"github.com/google/uuid"
	"github.com/qdrant/go-client/qdrant"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

const (
	pendingResponseMarker    = "__pending__"
	exactOnlyQdrantDimension = 384
)

// Fetch a bounded set so a rejected polarity candidate does not hide a valid
// nearby response. This does not widen the caller's similarity threshold.
const qdrantSemanticCandidateLimit = 5

type QdrantCache struct {
	embeddingProvider   embedding.Provider
	vectorDimension     int
	client              *qdrant.Client
	searchFn            func(context.Context, *qdrant.QueryPoints) ([]*qdrant.ScoredPoint, error)
	cfg                 *config.QdrantConfig
	collectionName      string
	similarityThreshold float32
	ttlSeconds          int
	enabled             bool
	hitCount            int64
	missCount           int64
	embeddingDeployment string
	expiredRowSweeper   *expiredRowSweeper
}

type QdrantCacheOptions struct {
	EmbeddingProvider   embedding.Provider
	SimilarityThreshold float32
	TTLSeconds          int
	Enabled             bool
	Config              *config.QdrantConfig
	EmbeddingDeployment string
}

func NewQdrantCache(opts QdrantCacheOptions) (*QdrantCache, error) {
	if !opts.Enabled {
		return &QdrantCache{enabled: false}, nil
	}

	if opts.Config == nil {
		return nil, fmt.Errorf("qdrant configuration is required")
	}

	port := opts.Config.Port
	if port <= 0 {
		port = 6334
	}
	collectionName := opts.Config.CollectionName
	if collectionName == "" {
		collectionName = "semantic_cache"
	}
	// Exact-only Qdrant stores retain their existing sentinel schema. Semantic
	// stores always use their prepared provider's actual output width.
	dimension := exactOnlyQdrantDimension
	if opts.EmbeddingProvider != nil {
		var err error
		dimension, err = embedding.ResolveDimension(opts.EmbeddingProvider, 0)
		if err != nil {
			return nil, err
		}
	}

	client, err := qdrant.NewClient(&qdrant.Config{
		Host:   opts.Config.Host,
		Port:   port,
		APIKey: opts.Config.APIKey,
		UseTLS: opts.Config.UseTLS,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create qdrant client: %w", err)
	}

	c := &QdrantCache{
		client:              client,
		vectorDimension:     dimension,
		cfg:                 opts.Config,
		collectionName:      collectionName,
		similarityThreshold: opts.SimilarityThreshold,
		ttlSeconds:          opts.TTLSeconds,
		enabled:             true,
		embeddingDeployment: opts.EmbeddingDeployment,
		embeddingProvider:   embedding.WithOptions(opts.EmbeddingProvider, embedding.Options{Dimension: dimension}),
	}

	if err := c.CheckConnection(context.Background()); err != nil {
		_ = client.Close()
		return nil, err
	}

	if err := c.ensureCollection(); err != nil {
		_ = client.Close()
		return nil, fmt.Errorf("failed to initialise qdrant cache collection: %w", err)
	}

	c.expiredRowSweeper = startExpiredRowSweeper(expiredRowSweepInterval(c.ttlSeconds), c.deleteExpiredRows)
	return c, nil
}

// deleteExpiredRows removes semantic and exact points whose expires_at has
// passed; reads already skip them, so this only reclaims storage.
func (c *QdrantCache) deleteExpiredRows(ctx context.Context) error {
	start := time.Now()
	_, err := c.client.Delete(ctx, &qdrant.DeletePoints{
		CollectionName: c.collectionName,
		Wait:           qdrant.PtrOf(true),
		Points: qdrant.NewPointsSelectorFilter(&qdrant.Filter{
			Must: []*qdrant.Condition{
				qdrant.NewRange("expires_at", &qdrant.Range{
					Gt:  qdrant.PtrOf(0.0),
					Lte: qdrant.PtrOf(float64(start.Unix())),
				}),
			},
		}),
	})
	if err != nil {
		metrics.RecordCacheOperation("qdrant", "cleanup_expired", "error", time.Since(start).Seconds())
		logging.Warnf("QdrantCache: failed to delete expired points from %s: %v", c.collectionName, err)
		return err
	}
	metrics.RecordCacheOperation("qdrant", "cleanup_expired", "success", time.Since(start).Seconds())
	return nil
}

func (c *QdrantCache) connTimeout() time.Duration {
	if c.cfg != nil && c.cfg.ConnectTimeout > 0 {
		return time.Duration(c.cfg.ConnectTimeout) * time.Second
	}
	return 30 * time.Second
}

func (c *QdrantCache) ensureCollection() error {
	ctx, cancel := context.WithTimeout(context.Background(), c.connTimeout())
	defer cancel()

	exists, err := c.client.CollectionExists(ctx, c.collectionName)
	if err != nil {
		return fmt.Errorf("failed to check qdrant collection: %w", err)
	}
	if exists {
		return nil
	}

	dim := c.embeddingDimension()

	if err := c.client.CreateCollection(ctx, &qdrant.CreateCollection{
		CollectionName: c.collectionName,
		VectorsConfig: qdrant.NewVectorsConfig(&qdrant.VectorParams{
			Size:     uint64(dim), //nolint:gosec
			Distance: qdrant.Distance_Cosine,
		}),
		HnswConfig: &qdrant.HnswConfigDiff{
			M:           qdrant.PtrOf(uint64(16)), //nolint:gosec
			EfConstruct: qdrant.PtrOf(uint64(64)), //nolint:gosec
		},
	}); err != nil {
		return fmt.Errorf("failed to create qdrant cache collection: %w", err)
	}

	if _, err := c.client.CreateFieldIndex(ctx, &qdrant.CreateFieldIndexCollection{
		CollectionName: c.collectionName,
		FieldName:      "request_id",
		FieldType:      qdrant.FieldType_FieldTypeKeyword.Enum(),
	}); err != nil {
		return fmt.Errorf("failed to create request_id index: %w", err)
	}

	logging.Debugf("QdrantCache: created collection %q (dim=%d)", c.collectionName, dim)
	return nil
}

// getEmbedding generates an embedding based on the configured embedding model.
// Cancellation is best-effort here; see ctxErr.
func (c *QdrantCache) getEmbedding(ctx context.Context, text string) ([]float32, error) {
	return computeCacheEmbedding(ctx, c.embeddingProvider, text)
}

func (c *QdrantCache) semanticEmbeddingProvider() embedding.Provider { return c.embeddingProvider }

func (c *QdrantCache) embeddingDimension() int {
	if c == nil {
		return 0
	}
	return semanticCacheEmbeddingDimension(c.vectorDimension, c.embeddingProvider)
}

// Qdrant only allows UUIDs and +ve integers.
// Ref: https://qdrant.tech/documentation/concepts/points/#point-ids
// So we create a deterministic UUID based on the original ID.
func arbitraryIDToUUID(id string) *qdrant.PointId {
	// If already a valid UUID, use it directly
	if _, err := uuid.Parse(id); err == nil {
		return qdrant.NewIDUUID(id)
	}

	// Otherwise create a deterministic UUID based on the ID
	deterministicUUID := uuid.NewSHA1(uuid.NameSpaceURL, []byte(id))
	return qdrant.NewIDUUID(deterministicUUID.String())
}

func (c *QdrantCache) expiresAt(ttlSeconds int) int64 {
	effective := ttlSeconds
	if effective < 0 {
		effective = c.ttlSeconds
	}
	if effective <= 0 {
		return 0
	}
	return time.Now().Add(time.Duration(effective) * time.Second).Unix()
}

func (c *QdrantCache) IsEnabled() bool { return c.enabled }

func (c *QdrantCache) CheckConnection(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, c.connTimeout())
	defer cancel()
	_, err := c.client.ListCollections(ctx)
	if err != nil {
		return fmt.Errorf("qdrant connection check failed: %w", err)
	}
	return nil
}

func (c *QdrantCache) AddPendingRequest(requestID, model, query string, requestBody []byte, ttlSeconds int) error {
	if !c.enabled || ttlSeconds == 0 {
		return nil
	}
	start := time.Now()
	ctx := context.Background()

	emb, err := c.getEmbedding(ctx, query)
	if err != nil {
		return fmt.Errorf("failed to generate embedding: %w", err)
	}

	id := fmt.Sprintf("%x", md5.Sum([]byte(requestID))) //nolint:gosec
	wait := true
	_, err = c.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.collectionName,
		Wait:           &wait,
		Points: []*qdrant.PointStruct{{
			Id:      arbitraryIDToUUID(id),
			Vectors: qdrant.NewVectorsDense(emb),
			Payload: qdrant.NewValueMap(map[string]any{
				"request_id":    requestID,
				"model":         model,
				"query":         query,
				"request_body":  string(requestBody),
				"response_body": pendingResponseMarker,
				"timestamp":     time.Now().Unix(),
				"expires_at":    int64(0),
			}),
		}},
	})
	if err != nil {
		metrics.RecordCacheOperation("qdrant", "add_pending", "error", time.Since(start).Seconds())
		return fmt.Errorf("failed to store pending request: %w", err)
	}
	metrics.RecordCacheOperation("qdrant", "add_pending", "success", time.Since(start).Seconds())
	return nil
}

func (c *QdrantCache) UpdateWithResponse(requestID string, responseBody []byte, ttlSeconds int) error {
	if !c.enabled {
		return nil
	}
	start := time.Now()

	ctx := context.Background()

	scrollResult, _, err := c.client.ScrollAndOffset(ctx, &qdrant.ScrollPoints{
		CollectionName: c.collectionName,
		Filter: &qdrant.Filter{
			Must: []*qdrant.Condition{
				qdrant.NewMatchKeyword("request_id", requestID),
			},
		},
		Limit:       qdrant.PtrOf(uint32(1)),
		WithPayload: qdrant.NewWithPayload(true),
		WithVectors: qdrant.NewWithVectors(true),
	})
	if err != nil {
		return fmt.Errorf("failed to find pending entry for request %q: %w", requestID, err)
	}
	if len(scrollResult) == 0 {
		return fmt.Errorf("no pending entry found for request_id %q", requestID)
	}

	pt := scrollResult[0]
	var emb []float32
	if pt.Vectors != nil {
		if dv := pt.Vectors.GetVector(); dv != nil {
			emb = dv.GetDenseVector().GetData()
		}
	}
	if len(emb) == 0 {
		return fmt.Errorf("pending entry for %q has no vector", requestID)
	}

	wait := true
	_, err = c.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.collectionName,
		Wait:           &wait,
		Points: []*qdrant.PointStruct{{
			Id:      pt.Id,
			Vectors: qdrant.NewVectorsDense(emb),
			Payload: qdrant.NewValueMap(map[string]any{
				"request_id":    requestID,
				"model":         pt.Payload["model"].GetStringValue(),
				"query":         pt.Payload["query"].GetStringValue(),
				"request_body":  pt.Payload["request_body"].GetStringValue(),
				"response_body": string(responseBody),
				"timestamp":     time.Now().Unix(),
				"expires_at":    c.expiresAt(ttlSeconds),
			}),
		}},
	})
	if err != nil {
		metrics.RecordCacheOperation("qdrant", "update_response", "error", time.Since(start).Seconds())
		return fmt.Errorf("failed to update entry with response: %w", err)
	}
	metrics.RecordCacheOperation("qdrant", "update_response", "success", time.Since(start).Seconds())
	return nil
}

func (c *QdrantCache) AddEntry(ctx context.Context, requestID, model, query string, requestBody, responseBody []byte, ttlSeconds int) error {
	if !c.enabled || ttlSeconds == 0 {
		return nil
	}
	start := time.Now()
	if ctx == nil {
		ctx = context.Background()
	}

	emb, err := c.getEmbedding(ctx, query)
	if err != nil {
		return fmt.Errorf("failed to generate embedding: %w", err)
	}

	// The request ID is the client's x-request-id, so it is neither unique
	// nor tied to a partition: a point keyed by it alone lets one tenant's
	// write replace another's entry. Each write gets its own point, as the
	// Milvus, Redis and Valkey backends do.
	id := semanticEntryPointID(model, query, requestID, time.Now().UnixNano())
	wait := true
	_, err = c.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: c.collectionName,
		Wait:           &wait,
		Points: []*qdrant.PointStruct{{
			Id:      arbitraryIDToUUID(id),
			Vectors: qdrant.NewVectorsDense(emb),
			Payload: qdrant.NewValueMap(map[string]any{
				"request_id":    requestID,
				"model":         model,
				"query":         query,
				"request_body":  string(requestBody),
				"response_body": string(responseBody),
				"timestamp":     time.Now().Unix(),
				"expires_at":    c.expiresAt(ttlSeconds),
			}),
		}},
	})
	if err != nil {
		metrics.RecordCacheOperation("qdrant", "add_entry", "error", time.Since(start).Seconds())
		return fmt.Errorf("failed to store cache entry: %w", err)
	}
	metrics.RecordCacheOperation("qdrant", "add_entry", "success", time.Since(start).Seconds())
	return nil
}

// semanticEntryPointID derives a completed entry's point ID from everything
// that tells two writes apart, its partition included.
func semanticEntryPointID(model, query, requestID string, nanos int64) string {
	return fmt.Sprintf("%x", md5.Sum(fmt.Appendf(nil, "%s\x00%s\x00%s\x00%d", model, query, requestID, nanos))) //nolint:gosec
}

func (c *QdrantCache) FindSimilar(model, query string) ([]byte, bool, error) {
	return c.FindSimilarWithThreshold(model, query, c.similarityThreshold)
}

func (c *QdrantCache) FindSimilarWithThreshold(model, query string, threshold float32) ([]byte, bool, error) {
	result, err := c.LookupSimilarWithThreshold(context.Background(), model, query, threshold)
	return result.ResponseBody, result.Found, err
}

// LookupSimilarWithThreshold returns the most similar entry within threshold.
func (c *QdrantCache) LookupSimilarWithThreshold(ctx context.Context, model, query string, threshold float32) (LookupResult, error) {
	return bestSimilar(c.LookupSimilar(ctx, model, query, SimilarityBounds{MinSimilarity: threshold, TopK: 1}))
}

// LookupSimilar returns the entries most similar to query, with their
// responses, from one query.
func (c *QdrantCache) LookupSimilar(ctx context.Context, model, query string, bounds SimilarityBounds) (SimilarEntries, error) {
	start := time.Now()

	if !c.enabled {
		return SimilarEntries{}, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}

	emb, err := c.getEmbedding(ctx, query)
	if err != nil {
		metrics.RecordCacheOperation("qdrant", "find_similar", "error", time.Since(start).Seconds())
		return SimilarEntries{}, fmt.Errorf("failed to generate embedding: %w", err)
	}
	threshold := bounds.MinSimilarity

	now := time.Now().Unix()
	filter := &qdrant.Filter{
		Must: []*qdrant.Condition{
			qdrant.NewMatchKeyword("model", model),
			{
				ConditionOneOf: &qdrant.Condition_Filter{
					Filter: &qdrant.Filter{
						MustNot: []*qdrant.Condition{
							qdrant.NewMatchKeyword("response_body", pendingResponseMarker),
							qdrant.NewMatchKeyword("query", exactCacheQueryMarker),
						},
					},
				},
			},
		},
		Should: []*qdrant.Condition{
			// expires_at == 0 (no TTL) OR expires_at > now
			qdrant.NewMatchInt("expires_at", 0),
			qdrant.NewRange("expires_at", &qdrant.Range{Gt: qdrant.PtrOf(float64(now))}),
		},
	}

	queryPoints := &qdrant.QueryPoints{
		CollectionName: c.collectionName,
		Query:          qdrant.NewQueryDense(emb),
		Limit:          qdrant.PtrOf(uint64(bounds.fetch(qdrantSemanticCandidateLimit))), //nolint:gosec // fetch is at least the positive candidate limit
		ScoreThreshold: &threshold,
		WithPayload:    qdrant.NewWithPayload(true),
		Filter:         filter,
	}
	var scored []*qdrant.ScoredPoint
	if c.searchFn != nil {
		scored, err = c.searchFn(ctx, queryPoints)
	} else {
		scored, err = c.client.Query(ctx, queryPoints)
	}
	if err != nil {
		atomic.AddInt64(&c.missCount, 1)
		metrics.RecordCacheOperation("qdrant", "find_similar", "error", time.Since(start).Seconds())
		if contextErr := contextErrorOnFailure(ctx, err); contextErr != nil {
			return SimilarEntries{}, contextErr
		}
		return SimilarEntries{}, nil
	}

	if len(scored) == 0 {
		atomic.AddInt64(&c.missCount, 1)
		metrics.RecordCacheOperation("qdrant", "find_similar", "miss", time.Since(start).Seconds())
		return SimilarEntries{}, nil
	}

	var queryBuffer [64]string
	queryTokens := tokenizeForPolarity(query, queryBuffer[:0])
	ranked := similarHits{bounds: bounds}
	for _, candidate := range scored {
		if candidate == nil || math.IsNaN(float64(candidate.Score)) || math.IsInf(float64(candidate.Score), 0) {
			continue
		}
		ranked.saw(candidate.Score)
		cachedQuery := candidate.Payload["query"].GetStringValue()
		if candidate.Score < threshold || !semanticCandidateMatchesPolarity(queryTokens, cachedQuery) {
			continue
		}
		responseBody := candidate.Payload["response_body"].GetStringValue()
		if responseBody == "" || responseBody == pendingResponseMarker {
			continue
		}
		storedAt, expiresAt := parseQdrantPayloadTiming(candidate.Payload)
		result := lookupResultFromTimestamps([]byte(responseBody), candidate.Score, storedAt, expiresAt)
		result.Query = cachedQuery
		result.NegationGuard = negationGuardOutcomeFor(queryTokens, cachedQuery)
		ranked.add(result)
	}
	entries := ranked.entries()
	if len(entries.Hits) > 0 {
		atomic.AddInt64(&c.hitCount, 1)
		logging.Debugf("QdrantCache: CACHE HIT %d entries, best similarity=%.4f threshold=%.4f", len(entries.Hits), entries.Hits[0].Similarity, threshold)
		metrics.RecordCacheOperation("qdrant", "find_similar", "hit", time.Since(start).Seconds())
		return entries, nil
	}
	atomic.AddInt64(&c.missCount, 1)
	metrics.RecordCacheOperation("qdrant", "find_similar", "miss", time.Since(start).Seconds())
	return entries, nil
}

func (c *QdrantCache) GetStats() CacheStats {
	hits := atomic.LoadInt64(&c.hitCount)
	misses := atomic.LoadInt64(&c.missCount)
	total := hits + misses
	ratio := float64(0)
	if total > 0 {
		ratio = float64(hits) / float64(total)
	}
	return CacheStats{
		HitCount:  hits,
		MissCount: misses,
		HitRatio:  ratio,
	}
}

func (c *QdrantCache) SearchCollection(
	ctx context.Context,
	collectionName string,
	embedding []float32,
	threshold float32,
	topK int,
	contentField string,
) ([]string, []float32, error) {
	if !c.enabled {
		return nil, nil, nil
	}
	if collectionName == "" {
		return nil, nil, fmt.Errorf("collection name is required")
	}
	if contentField == "" {
		contentField = "content"
	}

	queryPoints := &qdrant.QueryPoints{
		CollectionName: collectionName,
		Query:          qdrant.NewQueryDense(embedding),
		Limit:          qdrant.PtrOf(uint64(topK)), //nolint:gosec
		ScoreThreshold: &threshold,
		WithPayload:    qdrant.NewWithPayload(true),
	}

	var scored []*qdrant.ScoredPoint
	var err error

	if c.searchFn != nil {
		scored, err = c.searchFn(ctx, queryPoints)
	} else {
		if c.client == nil {
			return nil, nil, fmt.Errorf("qdrant client is not initialized")
		}
		scored, err = c.client.Query(ctx, queryPoints)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("qdrant search collection %q failed: %w", collectionName, err)
	}

	texts := make([]string, 0, len(scored))
	scores := make([]float32, 0, len(scored))
	for _, sp := range scored {
		if sp == nil {
			continue
		}

		v, ok := sp.Payload[contentField]
		if !ok {
			continue
		}

		content := v.GetStringValue()
		if content == "" {
			continue
		}

		texts = append(texts, content)
		scores = append(scores, sp.Score)
	}
	return texts, scores, nil
}

func (c *QdrantCache) Close() error {
	c.expiredRowSweeper.stop()
	if c.client != nil {
		return c.client.Close()
	}
	return nil
}
