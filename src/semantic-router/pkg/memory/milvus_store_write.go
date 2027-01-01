package memory

import (
	"context"
	"fmt"
	"time"

	grpcretry "github.com/grpc-ecosystem/go-grpc-middleware/retry"
	"github.com/milvus-io/milvus-proto/go-api/v2/milvuspb"
	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"
	"github.com/milvus-io/milvus-sdk-go/v2/merr"
	"google.golang.org/grpc"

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

func (m *MilvusStore) upsert(ctx context.Context, collection string, memory *Memory) error {
	metadataJSON, err := memoryMetadataJSON(memory)
	if err != nil {
		return fmt.Errorf("failed to marshal metadata: %w", err)
	}

	if len(memory.Embedding) == 0 {
		return fmt.Errorf("embedding is required for upsert")
	}

	cols := newMemoryRowColumns(memory, memory.Embedding, string(metadataJSON))
	if err = ctx.Err(); err != nil {
		return err
	}
	// A lost reply can leave the first RPC in flight. Replaying a full row
	// and releasing its claim could let that RPC overwrite the next writer.
	if err = upsertMemoryOnce(ctx, m.client, collection, cols.insertArgs()); err != nil {
		return fmt.Errorf("milvus upsert failed: %w", err)
	}

	logging.Debugf("MilvusStore.upsert: successfully upserted memory id=%s", memory.ID)
	return nil
}

// The SDK's high-level Upsert does not accept per-call gRPC options. Use
// its existing service stub for this single fixed-schema row. Disable the
// SDK's rate-limit and transport retries and gRPC's own replay buffer.
func upsertMemoryOnce(ctx context.Context, c client.Client, collection string, cols []entity.Column) error {
	if writer, ok := c.(MilvusUpdateWriter); ok {
		return checkMilvusUpsert(writer.UpsertOnce(ctx, collection, cols...))
	}
	sdk, ok := c.(*client.GrpcClient)
	if !ok {
		return fmt.Errorf("milvus client %T does not support single-attempt updates", c)
	}
	if sdk.Service == nil {
		return client.ErrClientNotReady
	}
	return checkMilvusUpsert(sendMilvusUpsert(ctx, sdk.Service, collection, cols))
}

func sendMilvusUpsert(ctx context.Context, service milvuspb.MilvusServiceClient, collection string, cols []entity.Column) (*milvuspb.MutationResult, error) {
	req := &milvuspb.UpsertRequest{CollectionName: collection, NumRows: 1}
	for _, col := range cols {
		req.FieldsData = append(req.FieldsData, col.FieldData())
	}
	ctx = context.WithValue(ctx, client.RetryOnRateLimit, false)
	return service.Upsert(ctx, req, grpcretry.Disable(), grpc.MaxRetryRPCBufferSize(0))
}

// A transport error can occur while receiving a reply to a committed write.
// Only a Milvus response can confirm the outcome, including a rejection.
func checkMilvusUpsert(resp *milvuspb.MutationResult, err error) error {
	if err != nil {
		return fmt.Errorf("%w: %w", errMilvusUpdateUnconfirmed, err)
	}
	if resp.GetStatus() == nil {
		return fmt.Errorf("%w: %w", errMilvusUpdateUnconfirmed, client.ErrStatusNil)
	}
	return merr.Error(resp.GetStatus())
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
