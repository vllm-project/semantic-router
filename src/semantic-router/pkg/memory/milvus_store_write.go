package memory

import (
	"context"
	"errors"
	"fmt"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

func (m *MilvusStore) Store(ctx context.Context, memory *Memory) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	startTime := time.Now()
	backend := "milvus"
	operation := "store"
	status := "success"

	defer func() {
		duration := time.Since(startTime).Seconds()
		RecordMemoryStoreOperation(backend, operation, status, duration)
	}()

	if !m.enabled {
		status = "error"
		return fmt.Errorf("milvus store is not enabled")
	}

	if err := prepareMemoryForStore(memory); err != nil {
		status = "error"
		return err
	}

	logging.Debugf("MilvusStore.Store: id=%s, user=%s, type=%s, content_len=%d",
		memory.ID, memory.UserID, memory.Type, len(memory.Content))

	embedding, err := memoryEmbedding(ctx, memory, m.embeddingConfig)
	if err != nil {
		status = "error"
		return err
	}

	metadataJSON, err := memoryMetadataJSON(memory)
	if err != nil {
		status = "error"
		return fmt.Errorf("failed to marshal metadata: %w", err)
	}

	cols := newMemoryRowColumns(memory, embedding, string(metadataJSON))
	attempted := false
	err = m.retryWithBackoff(ctx, func() error {
		// A transient Insert error may still have written the row, so retries upsert to stay idempotent.
		if attempted {
			_, upsertErr := m.client.Upsert(ctx, m.collectionName, "", cols.insertArgs()...)
			return upsertErr
		}
		attempted = true
		_, insertErr := m.client.Insert(ctx, m.collectionName, "", cols.insertArgs()...)
		return insertErr
	})
	if err != nil {
		status = "error"
		return fmt.Errorf("milvus insert failed: %w", err)
	}

	logging.Debugf("MilvusStore.Store: successfully stored memory id=%s", memory.ID)
	return nil
}

func (m *MilvusStore) upsert(ctx context.Context, memory *Memory) error {
	metadataJSON, err := memoryMetadataJSON(memory)
	if err != nil {
		return fmt.Errorf("failed to marshal metadata: %w", err)
	}

	if len(memory.Embedding) == 0 {
		return fmt.Errorf("embedding is required for upsert")
	}

	cols := newMemoryRowColumns(memory, memory.Embedding, string(metadataJSON))
	err = m.retryWithBackoff(ctx, func() error {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}
		_, upsertErr := m.client.Upsert(ctx, m.collectionName, "", cols.insertArgs()...)
		// A lost reply can leave the original RPC in flight. Replaying it and
		// releasing the claim could let it land after the next writer.
		if milvusUpsertUnconfirmed(upsertErr) {
			return fmt.Errorf("%w: %w", errMilvusUpdateUnconfirmed, upsertErr)
		}
		return upsertErr
	})
	if err != nil {
		return fmt.Errorf("milvus upsert failed: %w", err)
	}

	logging.Debugf("MilvusStore.upsert: successfully upserted memory id=%s", memory.ID)
	return nil
}

func milvusUpsertUnconfirmed(err error) bool {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	switch status.Code(err) {
	case codes.Canceled, codes.DeadlineExceeded, codes.Unavailable:
		return true
	default:
		return false
	}
}

func memoryEmbedding(ctx context.Context, memory *Memory, cfg EmbeddingConfig) ([]float32, error) {
	if len(memory.Embedding) > 0 {
		return memory.Embedding, nil
	}
	embedding, err := embedForWrite(ctx, memory.Content, cfg)
	if err != nil {
		return nil, fmt.Errorf("failed to generate embedding: %w", err)
	}
	return embedding, nil
}
