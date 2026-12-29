//go:build !windows

package memory

import (
	"context"
	"fmt"
	"math"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/milvus-io/milvus-proto/go-api/v2/milvuspb"
	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
)

func TestInMemoryUpdateContract(t *testing.T) {
	assertMemoryUpdateContract(t, NewInMemoryStoreWithConfig(*reinforcementEmbeddingConfig()))
}

// StorageIntegration: qdrant
func TestQdrantUpdateContract(t *testing.T) {
	storagetest.Require(t, "qdrant")
	store := setupQdrantReinforcementStore(t)
	assertMemoryUpdateContract(t, store)
	t.Run("concurrent retrieval", func(t *testing.T) {
		assertUpdatePreservesConcurrentRetrieval(t, store, &store.embeddingConfig, store.recordRetrieval)
	})
}

// StorageIntegration: milvus
func TestMilvusUpdateContract(t *testing.T) {
	storagetest.Require(t, "milvus")
	address := os.Getenv("MILVUS_URI")
	if address == "" {
		address = "localhost:19530"
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	milvus, err := client.NewClient(ctx, client.Config{Address: address})
	if err != nil {
		storagetest.Unavailable(t, "milvus", err)
		return
	}
	t.Cleanup(func() { _ = milvus.Close() })
	collection := fmt.Sprintf("memory_update_%d", time.Now().UnixNano())
	store := newMilvusContractStore(t, milvus, collection)
	assertMemoryUpdateContract(t, store)
	t.Run("overlapping replica updates", func(t *testing.T) {
		assertMilvusReplicaUpdates(t, store, address)
	})
	t.Run("overlapping replica updates after alias change", func(t *testing.T) {
		assertMilvusAliasUpdates(t, store, address)
	})
}

func newMilvusContractStore(t *testing.T, milvus client.Client, name string) *MilvusStore {
	t.Helper()
	t.Cleanup(func() { _ = milvus.DropCollection(context.Background(), name) })
	store, err := NewMilvusStore(MilvusStoreOptions{
		Client: milvus, CollectionName: name, Enabled: true,
		EmbeddingConfig: reinforcementEmbeddingConfig(),
	})
	require.NoError(t, err)
	// An alias can move before cleanup. Track claims by physical collection
	// even when only the alias subtest runs.
	collection, err := milvus.DescribeCollection(t.Context(), name)
	require.NoError(t, err)
	claims := milvusUpdateClaimsName(collection.ID)
	t.Cleanup(func() { _ = milvus.DropCollection(context.Background(), claims) })
	return store
}

func assertMilvusAliasUpdates(t *testing.T, original *MilvusStore, address string) {
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	milvus := original.client
	alias, replacement := original.collectionName+"_alias", original.collectionName+"_next"
	newMilvusContractStore(t, milvus, replacement)
	require.NoError(t, milvus.CreateAlias(ctx, original.collectionName, alias))
	t.Cleanup(func() { _ = milvus.DropAlias(context.Background(), alias) })

	// Rebind while embedding the new content, after the strong read and
	// before the full-row write. The in-flight edit belongs to the old row.
	cfg := reinforcementEmbeddingConfig()
	provider, err := embedding.NewFuncProvider("switch-alias", cfg.Dimension, func(ctx context.Context, text string) ([]float32, error) {
		if swapErr := milvus.AlterAlias(ctx, replacement, alias); swapErr != nil {
			return nil, swapErr
		}
		return storageMemoryVectors().Embed(ctx, text)
	})
	require.NoError(t, err)
	cfg.Provider = provider
	warm, err := NewMilvusStore(MilvusStoreOptions{
		Client: milvus, CollectionName: alias, Enabled: true, EmbeddingConfig: cfg,
	})
	require.NoError(t, err)
	require.NoError(t, warm.Update(ctx, "memory-update", &Memory{Content: "before-swap"}))
	got, err := original.get(ctx, original.collectionName, "memory-update", client.WithSearchQueryConsistencyLevel(entity.ClStrong))
	require.NoError(t, err)
	require.Equal(t, "before-swap", got.Content)

	// The warm store must now contend with a fresh replica on the new target.
	assertMilvusReplicaUpdates(t, warm, address)
}

// Pause the replacement after the read and merge, at the last possible point
// before the RPC. Even a second read immediately before Upsert would be stale.
type pausedMemoryUpsert struct {
	*client.GrpcClient
	once    sync.Once
	entered chan struct{}
	resume  chan struct{}
}

func (c *pausedMemoryUpsert) UpsertOnce(ctx context.Context, collection string, cols ...entity.Column) (*milvuspb.MutationResult, error) {
	c.once.Do(func() { close(c.entered) })
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-c.resume:
		return sendMilvusUpsert(ctx, c.Service, collection, cols)
	}
}

func assertMilvusReplicaUpdates(t *testing.T, first *MilvusStore, address string) {
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	other, err := client.NewClient(ctx, client.Config{Address: address})
	require.NoError(t, err)
	t.Cleanup(func() { _ = other.Close() })
	sdk, ok := other.(*client.GrpcClient)
	require.True(t, ok)
	paused := &pausedMemoryUpsert{GrpcClient: sdk, entered: make(chan struct{}), resume: make(chan struct{})}
	second, err := NewMilvusStore(MilvusStoreOptions{
		Client: paused, CollectionName: first.collectionName, Enabled: true,
		EmbeddingConfig: reinforcementEmbeddingConfig(),
	})
	require.NoError(t, err)
	const id = "replica-update"
	require.NoError(t, first.Store(ctx, &Memory{
		ID: id, UserID: "owner", Content: "original", ProjectID: "old-project", Source: "old-source",
		Type: MemoryTypeSemantic, Embedding: memoryUpdateUnitVector(0),
	}))

	done := make(chan error, 1)
	go func() { done <- second.Update(ctx, id, &Memory{Source: "new-source"}) }()
	select {
	case <-paused.entered:
	case updateErr := <-done:
		t.Fatalf("update returned before upsert: %v", updateErr)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	patch := &Memory{ProjectID: "new-project"}
	conflict := first.Update(ctx, id, patch)
	close(paused.resume)
	require.NoError(t, <-done)
	require.ErrorIs(t, conflict, ErrMemoryUpdateConflict)
	require.Equal(t, &Memory{ProjectID: "new-project"}, patch)
	require.NoError(t, first.Update(ctx, id, patch))
	got, err := first.get(ctx, first.collectionName, id, client.WithSearchQueryConsistencyLevel(entity.ClStrong))
	require.NoError(t, err)
	require.Equal(t, "new-source", got.Source)
	require.Equal(t, "new-project", got.ProjectID)
}

// StorageIntegration: valkey
func TestValkeyUpdateContract(t *testing.T) {
	store, _ := setupValkeyMemoryIntegration(t)
	assertMemoryUpdateContract(t, store)
	t.Run("concurrent retrieval", func(t *testing.T) {
		assertUpdatePreservesConcurrentRetrieval(t, store, &store.embeddingConfig, store.recordRetrieval)
	})
}

func assertMemoryUpdateContract(t *testing.T, store Store) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	read := store.Get
	if qdrant, ok := store.(*QdrantStore); ok {
		read = func(ctx context.Context, id string) (*Memory, error) {
			point, err := qdrant.getPoint(ctx, id, true)
			if err != nil {
				return nil, err
			}
			mem := payloadToMemory(point.Payload)
			mem.Embedding = point.GetVectors().GetVector().GetDenseVector().GetData()
			return mem, nil
		}
	}

	mem := &Memory{
		ID: "memory-update", UserID: "owner", ProjectID: "project",
		Content: "original", Type: MemoryTypeSemantic, Source: "api",
		CreatedAt: time.Unix(1704067200, 0), LastAccessed: time.Unix(1704067210, 0),
		AccessCount: 7, Importance: 0.75, Embedding: memoryUpdateUnitVector(0),
		CreatedByUserID: "author", ConversationID: "conversation", CreatedVia: "api",
	}
	require.NoError(t, store.Store(ctx, mem))
	getMemoryEventually(t, store, mem.ID, 15*time.Second)
	mem = cloneMemory(mem)

	t.Run("content only", func(t *testing.T) {
		require.NoError(t, store.Update(ctx, mem.ID, &Memory{Content: "corrected"}))
		mem.Content = "corrected"
		var err error
		mem.Embedding, err = storageMemoryVectors().Embed(ctx, mem.Content)
		require.NoError(t, err)
		assertStoredMemoryUpdate(t, ctx, read, mem)
	})

	t.Run("explicit vector only", func(t *testing.T) {
		mem.Embedding = memoryUpdateUnitVector(1)
		require.NoError(t, store.Update(ctx, mem.ID, &Memory{Embedding: mem.Embedding}))
		assertStoredMemoryUpdate(t, ctx, read, mem)
	})

	t.Run("metadata only", func(t *testing.T) {
		patch := &Memory{
			ID: "another-id", UserID: "another-user", CreatedAt: mem.CreatedAt.Add(time.Hour),
			ProjectID: "new-project", Importance: 0.25, AccessCount: 100,
			LastAccessed: mem.LastAccessed.Add(time.Hour),
		}
		require.NoError(t, store.Update(ctx, mem.ID, patch))
		mem.ProjectID = patch.ProjectID
		mem.Importance = patch.Importance
		assertStoredMemoryUpdate(t, ctx, read, mem)
		_, err := store.Get(ctx, "another-id")
		require.Error(t, err)
	})

	t.Run("missing record", func(t *testing.T) {
		require.Error(t, store.Update(ctx, "missing", &Memory{Content: "new"}))
		_, err := store.Get(ctx, "missing")
		require.Error(t, err)
	})
}

func memoryUpdateUnitVector(axis int) []float32 {
	vector := make([]float32, 384)
	vector[axis] = 1
	return vector
}

func assertStoredMemoryUpdate(t *testing.T, ctx context.Context, read func(context.Context, string) (*Memory, error), expected *Memory) {
	t.Helper()
	var got *Memory
	require.Eventually(t, func() bool {
		var err error
		got, err = read(ctx, expected.ID)
		return err == nil && got.Content == expected.Content && got.ProjectID == expected.ProjectID &&
			len(got.Embedding) > 0 && math.Abs(float64(got.Embedding[0]-expected.Embedding[0])) < 1e-6
	}, 5*time.Second, 50*time.Millisecond)
	want := *expected
	require.True(t, got.UpdatedAt.After(want.CreatedAt))
	require.InDeltaSlice(t, want.Embedding, got.Embedding, 1e-6)
	want.Embedding = got.Embedding
	want.UpdatedAt = got.UpdatedAt
	require.Equal(t, &want, got)
}

func assertUpdatePreservesConcurrentRetrieval(
	t *testing.T, store Store, cfg *EmbeddingConfig, reinforce func(context.Context, string) error,
) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	entered, release := make(chan struct{}), make(chan struct{})
	var once sync.Once
	provider, err := embedding.NewFuncProvider("paused-memory-update", cfg.Dimension, func(ctx context.Context, text string) ([]float32, error) {
		once.Do(func() { close(entered) })
		select {
		case <-release:
			return storageMemoryVectors().Embed(ctx, text)
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	require.NoError(t, err)
	cfg.Provider = provider

	mem := &Memory{ID: "concurrent", Content: "before", UserID: "owner", Embedding: memoryUpdateUnitVector(0)}
	require.NoError(t, store.Store(ctx, mem))
	done := make(chan error, 1)
	go func() { done <- store.Update(ctx, mem.ID, &Memory{Content: "after"}) }()
	select {
	case <-entered:
	case updateErr := <-done:
		t.Fatalf("update returned before embedding: %v", updateErr)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}

	require.NoError(t, reinforce(ctx, mem.ID))
	close(release)
	require.NoError(t, <-done)
	updated, err := store.Get(ctx, mem.ID)
	require.NoError(t, err)
	require.Equal(t, "after", updated.Content)
	require.Equal(t, 1, updated.AccessCount)
}

// StorageIntegration: redis
func TestCachingStoreUpdateInvalidatesStoredOwner(t *testing.T) {
	storagetest.Require(t, "redis")
	ctx := context.Background()
	cache, err := NewRedisCache(ctx, &RedisCacheConfig{
		Address: storageRedisAddress(), KeyPrefix: fmt.Sprintf("%s:%d:", t.Name(), time.Now().UnixNano()), TTLSeconds: 60,
	})
	if err != nil {
		storagetest.Unavailable(t, "redis", err)
		return
	}
	t.Cleanup(func() { _ = cache.Close() })

	backing := NewInMemoryStoreWithConfig(EmbeddingConfig{
		Provider: storagetest.Vectors{Size: 384, Aliases: map[string]string{"corrected": "original"}},
	})
	wrapped := NewCachingStore(backing, cache, "inmemory")
	mem := &Memory{ID: "cached-memory", UserID: "owner", Content: "original", Type: MemoryTypeSemantic}
	require.NoError(t, backing.Store(ctx, mem))
	opts := RetrieveOptions{UserID: mem.UserID, Query: mem.Content, Limit: 1, Threshold: 0.5}
	results, err := wrapped.Retrieve(ctx, opts)
	require.NoError(t, err)
	require.Len(t, results, 1)
	_, hit := cache.Get(ctx, opts)
	require.True(t, hit, "the original result must be cached")

	require.NoError(t, wrapped.Update(ctx, mem.ID, &Memory{Content: "corrected"}))
	_, hit = cache.Get(ctx, opts)
	require.False(t, hit, "the stored owner's result must be invalidated")
	results, err = wrapped.Retrieve(ctx, opts)
	require.NoError(t, err)
	require.Len(t, results, 1)
	require.Equal(t, "corrected", results[0].Memory.Content)
}
