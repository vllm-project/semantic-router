package memory

import (
	"context"
	"fmt"
	"maps"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/qdrant/go-client/qdrant"
)

const (
	qdrantMemoryUpdateRevisionField = "memory_update_revision"
	qdrantAccessClaimPrefix         = "access_claim_"
)

func (s *QdrantStore) Update(ctx context.Context, id string, patch *Memory) (err error) {
	start := time.Now()
	defer func() {
		status := "success"
		if err != nil {
			status = "error"
		}
		RecordMemoryStoreOperation("qdrant", "update", status, time.Since(start).Seconds())
	}()

	if id == "" {
		return fmt.Errorf("memory ID is required")
	}
	for range memoryUpdateAttempts {
		point, err := s.getPoint(ctx, id, true)
		if err != nil {
			return err
		}
		existing := payloadToMemory(point.Payload)
		existing.Embedding = point.GetVectors().GetVector().GetDenseVector().GetData()
		merged, err := mergeMemoryUpdate(ctx, existing, patch, s.embeddingConfig)
		if err != nil {
			return err
		}
		updated, err := s.writeMemoryUpdate(ctx, id, point.Payload, merged)
		if err != nil {
			return err
		}
		if updated {
			setMemoryUpdateResult(patch, merged)
			return nil
		}
	}
	return fmt.Errorf("memory %q changed repeatedly during update", id)
}

func (s *QdrantStore) writeMemoryUpdate(ctx context.Context, id string, previous map[string]*qdrant.Value, merged *Memory) (bool, error) {
	fields := memoryToPayload(merged)
	for _, field := range []string{"id", "user_id", "created_at", "access_count", "last_accessed"} {
		delete(fields, field)
	}
	revision := uuid.NewString()
	fields[qdrantMemoryUpdateRevisionField] = revision
	payload := make(map[string]*qdrant.Value, len(previous)+1)
	maps.Copy(payload, previous)
	maps.Copy(payload, qdrant.NewValueMap(fields))

	wait := true
	mode := qdrant.UpdateMode_UpdateOnly
	_, err := s.client.Upsert(ctx, &qdrant.UpsertPoints{
		CollectionName: s.collectionName,
		Wait:           &wait,
		UpdateMode:     &mode,
		UpdateFilter:   qdrantMemoryUpdateFilter(previous),
		Points: []*qdrant.PointStruct{{
			Id:      arbitraryIDToUUID(id),
			Vectors: qdrant.NewVectorsDense(merged.Embedding),
			Payload: payload,
		}},
	})
	if err != nil {
		return false, fmt.Errorf("qdrant update failed: %w", err)
	}
	// A conditional upsert can complete without matching the snapshot.
	current, err := s.getPoint(ctx, id, false)
	if err != nil {
		return false, err
	}
	return current.Payload[qdrantMemoryUpdateRevisionField].GetStringValue() == revision, nil
}

// Match both kinds of writes to the point. The update revision detects other
// patches, while the access count detects a concurrent retrieval increment.
func qdrantMemoryUpdateFilter(previous map[string]*qdrant.Value) *qdrant.Filter {
	filter := &qdrant.Filter{}
	for _, field := range []string{qdrantMemoryUpdateRevisionField, "user_id"} {
		if value := previous[field]; value != nil {
			filter.Must = append(filter.Must, qdrant.NewMatchKeyword(field, value.GetStringValue()))
		} else {
			filter.Must = append(filter.Must, qdrant.NewIsEmpty(field))
		}
	}
	for _, field := range []string{"access_count", "created_at"} {
		if value := previous[field]; value != nil {
			filter.Must = append(filter.Must, qdrant.NewMatchInt(field, value.GetIntegerValue()))
		} else {
			filter.Must = append(filter.Must, qdrant.NewIsEmpty(field))
		}
	}
	// Claims must survive an update while a retrieval is confirming its write,
	// but a claim removed after the snapshot must not be copied back.
	for field := range previous {
		if strings.HasPrefix(field, qdrantAccessClaimPrefix) {
			filter.Must = append(filter.Must, qdrant.NewMatchBool(field, true))
		}
	}
	return filter
}
