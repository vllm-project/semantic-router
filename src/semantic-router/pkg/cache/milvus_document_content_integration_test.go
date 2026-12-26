//go:build !windows

package cache

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// StorageIntegration: milvus
func TestMilvusRAGIntegrationPreservesConfiguredContent(t *testing.T) {
	cfg := milvusExactIntegrationConfig(t)
	cache, err := NewMilvusCache(MilvusCacheOptions{
		Enabled:           true,
		Config:            cfg,
		EmbeddingProvider: cacheTestEmbeddingProvider(),
	})
	require.NoError(t, err)
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	collection := fmt.Sprintf("rag_content_%d", time.Now().UnixNano())
	t.Cleanup(func() {
		cleanupCtx, cleanupCancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cleanupCancel()
		_ = cache.client.DropCollection(cleanupCtx, collection)
		_ = cache.client.DropCollection(cleanupCtx, cache.collectionName)
		_ = cache.Close()
	})

	schema := entity.NewSchema().WithName(collection).
		WithField(entity.NewField().WithName("id").WithDataType(entity.FieldTypeVarChar).WithIsPrimaryKey(true).WithMaxLength(128)).
		WithField(entity.NewField().WithName("body").WithDataType(entity.FieldTypeVarChar).WithMaxLength(1024)).
		WithField(entity.NewField().WithName("embedding").WithDataType(entity.FieldTypeFloatVector).WithDim(384))
	require.NoError(t, cache.client.CreateCollection(ctx, schema, 1, client.WithConsistencyLevel(entity.ClStrong)))
	index, err := entity.NewIndexHNSW(entity.IP, 8, 64)
	require.NoError(t, err)
	require.NoError(t, cache.client.CreateIndex(ctx, collection, "embedding", index, false))
	vector := make([]float32, 384)
	vector[0] = 1
	want := []string{"Restart the service after updating its configuration.", "abcdef0123456789abcdef0123456789"}
	_, err = cache.client.Upsert(ctx, collection, "",
		entity.NewColumnVarChar("id", []string{"document-1", "document-2"}),
		entity.NewColumnVarChar("body", want),
		entity.NewColumnFloatVector("embedding", 384, [][]float32{vector, vector}),
	)
	require.NoError(t, err)
	require.NoError(t, cache.client.Flush(ctx, collection, false))
	require.NoError(t, cache.client.LoadCollection(ctx, collection, false))

	contents, scores, err := cache.SearchDocuments(ctx, collection, vector, 0.5, 2, "", "body", "embedding", "IP", 64)
	require.NoError(t, err)
	assert.ElementsMatch(t, want, contents)
	require.Len(t, scores, len(want))
	for _, score := range scores {
		assert.InDelta(t, 1, score, 0.001)
	}
}
