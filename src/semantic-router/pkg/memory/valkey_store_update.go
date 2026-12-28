package memory

import (
	"context"
	"fmt"
	"time"
)

const valkeyUpdateRevisionField = "__update_revision"

// Compare the record's creation token and update revision, then write the
// merged fields in one operation. Retrieval increments touch neither token.
const valkeyAtomicUpdateScript = `
if not redis.call("HGET", KEYS[1], "id") then
	return "missing"
end

local creation = redis.call("HGET", KEYS[1], "__store_operation_id") or ""
if creation ~= ARGV[1] then
	return "conflict"
end

local revision = redis.call("HGET", KEYS[1], "__update_revision") or ""
if revision == ARGV[3] then
	return "updated"
end
if revision ~= ARGV[2] then
	return "conflict"
end

redis.call("HSET", KEYS[1], "__update_revision", ARGV[3], unpack(ARGV, 4))
return "updated"
`

func (v *ValkeyStore) Update(ctx context.Context, id string, patch *Memory) (err error) {
	start := time.Now()
	defer func() {
		status := "success"
		if err != nil {
			status = "error"
		}
		RecordMemoryStoreOperation("valkey", "update", status, time.Since(start).Seconds())
	}()

	if !v.enabled {
		return fmt.Errorf("valkey store is not enabled")
	}
	if id == "" {
		return fmt.Errorf("memory ID is required")
	}

	revision, err := valkeyNewOperationID()
	if err != nil {
		return fmt.Errorf("create Valkey memory update revision: %w", err)
	}
	for range memoryUpdateAttempts {
		fields, err := v.readMemoryHash(ctx, id)
		if err != nil {
			return err
		}
		merged, err := mergeMemoryUpdate(ctx, valkeyFieldsToMemory(fields), patch, v.embeddingConfig)
		if err != nil {
			return err
		}
		updated, err := v.writeMemoryUpdate(ctx, id, fields, merged, revision)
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

func (v *ValkeyStore) writeMemoryUpdate(ctx context.Context, id string, previous map[string]string, merged *Memory, revision string) (bool, error) {
	fields, err := valkeyBuildHashFields(merged, merged.Embedding)
	if err != nil {
		return false, err
	}
	delete(fields, "id")
	delete(fields, "user_id")
	delete(fields, "created_at")
	// Search reinforcement increments this field without replacing the hash.
	delete(fields, "access_count")

	command := appendValkeyHashFields([]string{
		"EVAL", valkeyAtomicUpdateScript, "1", v.hashKey(id),
		previous[valkeyStoreOperationIDField], previous[valkeyUpdateRevisionField], revision,
	}, fields)

	var result any
	err = v.retryWithBackoff(ctx, func() error {
		var writeErr error
		result, writeErr = v.client.CustomCommand(ctx, command)
		return writeErr
	})
	if err != nil {
		return false, fmt.Errorf("atomic Valkey update failed for memory id=%s: %w", id, err)
	}
	if value, ok := result.([]byte); ok {
		result = string(value)
	}
	switch result {
	case "updated":
		return true, nil
	case "conflict":
		return false, nil
	case "missing":
		return false, fmt.Errorf("memory not found: %s", id)
	default:
		return false, fmt.Errorf("unexpected atomic Valkey update response %v for memory id=%s", result, id)
	}
}
