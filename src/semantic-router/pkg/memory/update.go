package memory

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"time"
)

const memoryUpdateAttempts = 5

// mergeMemoryUpdate overlays editable fields on the stored record before
// choosing a vector. Identity and retrieval history belong to the record.
func mergeMemoryUpdate(ctx context.Context, existing, patch *Memory, cfg EmbeddingConfig) (*Memory, error) {
	if patch == nil {
		return nil, fmt.Errorf("memory is required")
	}
	merged := *existing
	merged.Type = cmp.Or(patch.Type, existing.Type)
	merged.Content = cmp.Or(patch.Content, existing.Content)
	merged.ProjectID = cmp.Or(patch.ProjectID, existing.ProjectID)
	merged.Source = cmp.Or(patch.Source, existing.Source)
	merged.Importance = cmp.Or(patch.Importance, existing.Importance)
	merged.CreatedByUserID = cmp.Or(patch.CreatedByUserID, existing.CreatedByUserID)
	merged.ConversationID = cmp.Or(patch.ConversationID, existing.ConversationID)
	merged.CreatedVia = cmp.Or(patch.CreatedVia, existing.CreatedVia)

	merged.Embedding = patch.Embedding
	vector, err := memoryUpdateEmbedding(ctx, &merged, existing, cfg)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	merged.Embedding = slices.Clone(vector)
	merged.UpdatedAt = time.Now()
	return &merged, nil
}

// Keep the ID and timestamp output of the persistent stores' Update methods.
func setMemoryUpdateResult(patch, stored *Memory) {
	patch.ID = stored.ID
	if patch.CreatedAt.IsZero() {
		patch.CreatedAt = stored.CreatedAt
		patch.CreatedAtSecondsOnly = stored.CreatedAtSecondsOnly
	}
	patch.UpdatedAt = stored.UpdatedAt
}
