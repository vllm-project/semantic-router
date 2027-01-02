package memory

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/google/uuid"
	"github.com/milvus-io/milvus-sdk-go/v2/client"
	"github.com/milvus-io/milvus-sdk-go/v2/entity"

	milvuslifecycle "github.com/vllm-project/semantic-router/src/semantic-router/pkg/milvus"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// ErrMemoryUpdateConflict indicates another writer may be updating the same
// memory. The caller can retry the original patch against a fresh record.
var ErrMemoryUpdateConflict = errors.New("memory update conflict")

var errMilvusUpdateUnconfirmed = errors.New("milvus memory upsert outcome unknown")

func milvusUpdateClaimsName(collectionID int64) string {
	return fmt.Sprintf("sr_memory_updates_%d", collectionID)
}

// Resolve the alias once per Update under mutationMu. The same description
// supplies the physical name for both row operations and the ID for claims.
// Only cache initialization of the claims collection, never the alias binding.
func (m *MilvusStore) prepareUpdate(ctx context.Context) (string, error) {
	collection, err := m.client.DescribeCollection(ctx, m.collectionName)
	if err != nil {
		return "", err
	}
	if collection == nil || collection.ID <= 0 || collection.Name == "" {
		return "", fmt.Errorf("missing Milvus physical collection name or ID for %q", m.collectionName)
	}
	name := milvusUpdateClaimsName(collection.ID)
	if name != m.updateClaims {
		if err := m.ensureUpdateClaims(ctx, name); err != nil {
			return "", err
		}
		m.updateClaims = name
	}
	return collection.Name, nil
}

func (m *MilvusStore) ensureUpdateClaims(ctx context.Context, name string) error {
	// Milvus 2.3 requires an indexed vector even for scalar-only queries.
	// Repeating index creation also repairs interrupted initialization.
	ensureIndex := func(ctx context.Context) error {
		index, err := entity.NewIndexFlat(entity.L2)
		if err != nil {
			return err
		}
		return m.client.CreateIndex(ctx, name, "vector", index, false)
	}
	create := func(ctx context.Context) error {
		schema := entity.NewSchema().WithName(name).
			WithField(entity.NewField().WithName("claim_id").WithDataType(entity.FieldTypeVarChar).WithMaxLength(36).WithIsPrimaryKey(true)).
			WithField(entity.NewField().WithName("memory_id").WithDataType(entity.FieldTypeVarChar).WithMaxLength(milvusMemoryIDMaxLength)).
			WithField(entity.NewField().WithName("vector").WithDataType(entity.FieldTypeFloatVector).WithDim(2))
		// An expired claim would allow a paused writer to overwrite its successor.
		if err := m.client.CreateCollection(ctx, schema, 1, client.WithCollectionProperty("collection.ttl.seconds", "0")); err != nil {
			return err
		}
		return ensureIndex(ctx)
	}
	return milvuslifecycle.EnsureCollectionLoadedWithHooksRetry(ctx, m.client, name, create, ensureIndex, milvuslifecycle.CollectionRetryOptions{})
}

func newMilvusUpdateClaim() *entity.ColumnVarChar {
	return entity.NewColumnVarChar("claim_id", []string{uuid.NewString()})
}

// Publish a distinct row before checking for competing writers. Once a strong
// read sees only our claim, every later writer must see it until we release it,
// or read the memory after our upsert. Simultaneous contenders can both back off.
func (m *MilvusStore) claimUpdate(ctx context.Context, id string, claim *entity.ColumnVarChar) error {
	_, err := m.client.Insert(ctx, m.updateClaims, "", claim,
		entity.NewColumnVarChar("memory_id", []string{id}),
		entity.NewColumnFloatVector("vector", 2, [][]float32{{0, 0}}))
	if err != nil {
		return fmt.Errorf("register Milvus memory update: %w", err)
	}
	rows, err := m.client.Query(ctx, m.updateClaims, nil, milvusEqString("memory_id", id),
		[]string{"claim_id"}, client.WithSearchQueryConsistencyLevel(entity.ClStrong), client.WithLimit(2))
	if err != nil {
		return fmt.Errorf("check Milvus memory update claims: %w", err)
	}
	ids, ok := rows.GetColumn("claim_id").(*entity.ColumnVarChar)
	if !ok || ids.Len() != 1 || ids.Data()[0] != claim.Data()[0] {
		return fmt.Errorf("%w for %q", ErrMemoryUpdateConflict, id)
	}
	return nil
}

// Never delete a competitor's claim. Give cleanup its own bounded budget even
// when the caller canceled the read or embedding operation.
func (m *MilvusStore) releaseUpdateClaim(ctx context.Context, claim *entity.ColumnVarChar) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	err := m.retryWithBackoff(ctx, func() error {
		return m.client.DeleteByPks(ctx, m.updateClaims, "", claim)
	})
	if err != nil {
		logging.Warnf("MilvusStore.Update: failed to release claim %s in %s: %v", claim.Data()[0], m.updateClaims, err)
	}
}
