package memory

import (
	"encoding/json"
	"fmt"
	"math"
	"time"

	"github.com/milvus-io/milvus-sdk-go/v2/entity"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

func memoryFromQueryColumns(queryResult []entity.Column) (*Memory, error) {
	_, cols := indexMilvusReadColumns(queryResult)
	memory := cols.memoryAt(0, "")
	if memory.ID == "" {
		return nil, fmt.Errorf("memory not found")
	}
	return memory, nil
}

func populateMemoryFromMetadataString(memory *Memory, raw string) {
	if raw == "" {
		return
	}
	var metadata map[string]interface{}
	if err := json.Unmarshal([]byte(raw), &metadata); err != nil {
		return
	}
	applyMemoryMetadataMap(memory, metadata)
}

func applyMemoryMetadataMap(memory *Memory, metadata map[string]interface{}) {
	if fraction, present := metadata[milvusCreatedAtFraction]; present && memory.CreatedAtSecondsOnly {
		ns, ok := fraction.(float64)
		if ok && ns >= 0 && ns < float64(time.Second) && ns == math.Trunc(ns) {
			memory.CreatedAt = memory.CreatedAt.Add(time.Duration(ns))
			memory.CreatedAtSecondsOnly = false
		} else {
			logging.Warnf("MilvusStore: invalid creation time fraction; retaining whole-second precision")
		}
	}
	// Search supplies the requesting user as a fallback; Get and List take
	// the owner from the user_id column, not from optional metadata.
	if userID, ok := metadata["user_id"].(string); ok && memory.UserID != "" {
		memory.UserID = userID
	}
	if projectID, ok := metadata["project_id"].(string); ok {
		memory.ProjectID = projectID
	}
	if source, ok := metadata["source"].(string); ok {
		memory.Source = source
	}
	if importance, ok := metadata["importance"].(float64); ok {
		memory.Importance = float32(importance)
	}
	if accessCount, ok := metadata["access_count"].(float64); ok {
		memory.AccessCount = int(accessCount)
	}
	if lastAccessed, ok := metadata["last_accessed"].(float64); ok {
		memory.LastAccessed = time.Unix(int64(lastAccessed), 0)
	}
	applyProvenanceMetadata(memory, metadata)
}

type milvusReadColumns struct {
	id        *entity.ColumnVarChar
	content   *entity.ColumnVarChar
	userID    *entity.ColumnVarChar
	typeCol   *entity.ColumnVarChar
	metadata  *entity.ColumnVarChar
	createdAt *entity.ColumnInt64
	updatedAt *entity.ColumnInt64
	embedding *entity.ColumnFloatVector
}

func indexMilvusReadColumns(queryResult []entity.Column) (rowCount int, cols milvusReadColumns) {
	for _, col := range queryResult {
		if col.Len() > rowCount {
			rowCount = col.Len()
		}
		switch col.Name() {
		case "id":
			cols.id, _ = col.(*entity.ColumnVarChar)
		case "content":
			cols.content, _ = col.(*entity.ColumnVarChar)
		case "user_id":
			cols.userID, _ = col.(*entity.ColumnVarChar)
		case "memory_type":
			cols.typeCol, _ = col.(*entity.ColumnVarChar)
		case "metadata":
			cols.metadata, _ = col.(*entity.ColumnVarChar)
		case "created_at":
			cols.createdAt, _ = col.(*entity.ColumnInt64)
		case "updated_at":
			cols.updatedAt, _ = col.(*entity.ColumnInt64)
		case "embedding":
			cols.embedding, _ = col.(*entity.ColumnFloatVector)
		}
	}
	return rowCount, cols
}

// Get, List and Retrieve decode the same row, regardless of column order.
func (cols milvusReadColumns) memoryAt(row int, defaultUserID string) *Memory {
	mem := &Memory{UserID: defaultUserID}
	assignVarCharColumnAt(cols.id, row, func(v string) { mem.ID = v })
	assignVarCharColumnAt(cols.content, row, func(v string) { mem.Content = v })
	assignVarCharColumnAt(cols.typeCol, row, func(v string) { mem.Type = MemoryType(v) })
	assignInt64ColumnAt(cols.createdAt, row, func(v int64) {
		mem.CreatedAt = time.Unix(v, 0)
		mem.CreatedAtSecondsOnly = true
	})
	assignInt64ColumnAt(cols.updatedAt, row, func(v int64) { mem.UpdatedAt = time.Unix(v, 0) })
	assignVarCharColumnAt(cols.metadata, row, func(v string) { populateMemoryFromMetadataString(mem, v) })
	assignVarCharColumnAt(cols.userID, row, func(v string) { mem.UserID = v })
	if cols.embedding != nil && row < cols.embedding.Len() {
		mem.Embedding = cols.embedding.Data()[row]
	}
	return mem
}

func assignVarCharColumnAt(col *entity.ColumnVarChar, row int, assign func(string)) {
	if col == nil || col.Len() <= row {
		return
	}
	val, _ := col.ValueByIdx(row)
	assign(val)
}

func assignInt64ColumnAt(col *entity.ColumnInt64, row int, assign func(int64)) {
	if col == nil || col.Len() <= row {
		return
	}
	val, _ := col.ValueByIdx(row)
	assign(val)
}
