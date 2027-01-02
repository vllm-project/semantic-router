package memory

import (
	"context"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
)

func TestInMemoryStoreReturnsIsolatedClonesDuringConcurrentUpdates(t *testing.T) {
	ctx := context.Background()
	provider, err := embedding.NewFuncProvider("test", 2, func(context.Context, string) ([]float32, error) {
		return []float32{1, 0}, nil
	})
	require.NoError(t, err)

	store := NewInMemoryStoreWithConfig(EmbeddingConfig{Provider: provider})
	input := &Memory{
		ID:        "m1",
		UserID:    "u1",
		Content:   "initial",
		Embedding: []float32{1, 0},
	}
	require.NoError(t, store.Store(ctx, input))

	// Mutating the caller's struct after Store must not affect stored state.
	input.Content = "caller-mutated"
	input.Embedding[0] = 0

	got, getErr := store.Get(ctx, "m1")
	require.NoError(t, getErr)
	require.Equal(t, "initial", got.Content)
	require.Equal(t, []float32{1, 0}, got.Embedding)

	// Mutating memories returned by Retrieve or List must not affect stored state.
	retrieved, retrieveErr := store.Retrieve(ctx, RetrieveOptions{
		UserID:    "u1",
		Query:     "q",
		Threshold: 0,
		Limit:     1,
	})
	require.NoError(t, retrieveErr)
	require.Len(t, retrieved, 1)
	retrieved[0].Memory.Content = "retrieve-mutated"
	retrieved[0].Memory.Embedding[0] = 0

	got, getErr = store.Get(ctx, "m1")
	require.NoError(t, getErr)
	require.Equal(t, "initial", got.Content)
	require.Equal(t, []float32{1, 0}, got.Embedding)

	listed, listErr := store.List(ctx, ListOptions{UserID: "u1"})
	require.NoError(t, listErr)
	require.Len(t, listed.Memories, 1)
	listed.Memories[0].Content = "list-mutated"
	listed.Memories[0].Embedding[0] = 0

	got, getErr = store.Get(ctx, "m1")
	require.NoError(t, getErr)
	require.Equal(t, "initial", got.Content)
	require.Equal(t, []float32{1, 0}, got.Embedding)

	var wg sync.WaitGroup
	wg.Add(3)
	go func() {
		defer wg.Done()
		for range 200 {
			_ = store.Update(ctx, "m1", &Memory{
				Content:   "updated",
				Embedding: []float32{1, 0},
			})
		}
	}()
	go func() {
		defer wg.Done()
		for range 200 {
			res, retrieveErr := store.Retrieve(ctx, RetrieveOptions{
				UserID:    "u1",
				Query:     "q",
				Threshold: 0,
			})
			if retrieveErr == nil && len(res) > 0 {
				_ = res[0].Memory.Content
				_ = len(res[0].Memory.Embedding)
			}
		}
	}()
	go func() {
		defer wg.Done()
		for range 200 {
			res, listErr := store.List(ctx, ListOptions{UserID: "u1"})
			if listErr == nil && len(res.Memories) > 0 {
				_ = res.Memories[0].Content
				_ = len(res.Memories[0].Embedding)
			}
		}
	}()
	wg.Wait()
}
