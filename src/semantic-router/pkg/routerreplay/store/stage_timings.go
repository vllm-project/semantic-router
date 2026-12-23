package store

import (
	"context"
	"encoding/json"
	"fmt"
)

// StageTimings are the stages a request went through, each with its start in
// milliseconds from the record's timestamp and its duration. The timestamp is
// taken when the record is written, after routing, so the routing stages
// start before it, at negative offsets. A stage the request did not go
// through is absent. The routing stages are written with the record; the
// upstream call and the memory update when the request ends.
type StageTimings struct {
	MemoryLoad    *StageTiming    `json:"memory_load,omitempty"`
	Signals       *StageTiming    `json:"signals,omitempty"`
	Decision      *StageTiming    `json:"decision,omitempty"`
	SessionPolicy *StageTiming    `json:"session_policy,omitempty"`
	Selection     *StageTiming    `json:"selection,omitempty"`
	Upstream      *UpstreamTiming `json:"upstream,omitempty"`
	MemoryUpdate  *StageTiming    `json:"memory_update,omitempty"`
}

// StageTiming is when a stage started and how long it took. Outcome is how
// the session's routing memory was read (hit, miss or error) or written
// (stored, newer_kept or error), empty for the other stages.
type StageTiming struct {
	StartMS    float64 `json:"start_ms"`
	DurationMS float64 `json:"duration_ms"`
	Outcome    string  `json:"outcome,omitempty"`
}

// UpstreamTiming is the upstream call, from the request's dispatch to the
// response's end, with when the first response's headers arrived and, on a
// stream, its first token, both from the record's timestamp.
type UpstreamTiming struct {
	StageTiming
	FirstByteMS  *float64 `json:"first_byte_ms,omitempty"`
	FirstTokenMS *float64 `json:"first_token_ms,omitempty"`
	// Event offsets describe what the Router decoded, not client receipt.
	FirstEventMS     *float64 `json:"first_event_ms,omitempty"`
	FirstReasoningMS *float64 `json:"first_reasoning_ms,omitempty"`
	FirstAnswerMS    *float64 `json:"first_answer_ms,omitempty"`
	FirstToolItemMS  *float64 `json:"first_tool_item_ms,omitempty"`
	// First nonempty body released during streaming, before terminal settlement.
	FirstLiveReleaseMS *float64 `json:"first_live_release_ms,omitempty"`
	// A held stream can send comments while withholding every data frame.
	HoldKeepalives int `json:"hold_keepalives,omitempty"`
}

// The routing memory's outcomes.
const (
	MemoryLoadHit      = "hit"
	MemoryLoadMiss     = "miss"
	MemoryUpdateStored = "stored"
	MemoryUpdateNewer  = "newer_kept"
	MemoryOutcomeError = "error"
)

// StageTimingWriter adds the stages timed after an existing record was
// written.
type StageTimingWriter interface {
	UpdateStageTimings(ctx context.Context, id string, timings StageTimings) error
}

// add sets the stages later times on the record's route diagnostics. It
// replaces the timings instead of changing them, since a copy of the record
// may share them.
func (later StageTimings) add(record *Record) {
	if record.RouteDiagnostics == nil {
		record.RouteDiagnostics = &RouteDiagnostics{}
	}
	timings := record.RouteDiagnostics.StageTimings.clone()
	if timings == nil {
		timings = &StageTimings{}
	}
	record.RouteDiagnostics.StageTimings = timings
	if later.MemoryLoad != nil {
		timings.MemoryLoad = later.MemoryLoad
	}
	if later.Signals != nil {
		timings.Signals = later.Signals
	}
	if later.Decision != nil {
		timings.Decision = later.Decision
	}
	if later.SessionPolicy != nil {
		timings.SessionPolicy = later.SessionPolicy
	}
	if later.Selection != nil {
		timings.Selection = later.Selection
	}
	if later.Upstream != nil {
		timings.Upstream = later.Upstream
	}
	if later.MemoryUpdate != nil {
		timings.MemoryUpdate = later.MemoryUpdate
	}
}

// clone copies the timings. A stage's timing is never changed once set, so
// the copy shares them.
func (t *StageTimings) clone() *StageTimings {
	if t == nil {
		return nil
	}
	cloned := *t
	return &cloned
}

// UpdateStageTimings adds the stages timed after a record was written.
func (m *MemoryStore) UpdateStageTimings(ctx context.Context, id string, timings StageTimings) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.byID[id]
	if !ok {
		return fmt.Errorf("record with ID %s not found", id)
	}
	timings.add(rec)
	return nil
}

// UpdateStageTimings adds the stages timed after a record was written.
func (r *RedisStore) UpdateStageTimings(ctx context.Context, id string, timings StageTimings) error {
	return r.updateRecord(ctx, id, func(record *Record) bool {
		timings.add(record)
		return true
	})
}

// UpdateStageTimings adds the stages timed after a record was written.
func (m *MilvusStore) UpdateStageTimings(ctx context.Context, id string, timings StageTimings) error {
	return m.updateRecord(ctx, id, timings.add)
}

// UpdateStageTimings adds the stages timed after a record was written.
func (q *QdrantStore) UpdateStageTimings(ctx context.Context, id string, timings StageTimings) error {
	return q.updateRecord(ctx, id, timings.add)
}

// UpdateStageTimings adds the stages timed after a record was written to its
// route diagnostics, keeping the stages written with it. A record written
// without route diagnostics gets them.
func (p *PostgresStore) UpdateStageTimings(ctx context.Context, id string, timings StageTimings) error {
	encoded, err := json.Marshal(timings)
	if err != nil {
		return fmt.Errorf("marshal stage timings: %w", err)
	}
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return err
	}
	defer release()
	//nolint:gosec // tableName is validated during store creation
	query := fmt.Sprintf(`
		UPDATE %s
		SET route_diagnostics = jsonb_set(
		        CASE WHEN jsonb_typeof(route_diagnostics) = 'object' THEN route_diagnostics ELSE '{}'::jsonb END,
		        '{stage_timings}',
		        CASE WHEN jsonb_typeof(route_diagnostics->'stage_timings') = 'object'
		             THEN route_diagnostics->'stage_timings' ELSE '{}'::jsonb END || $2::jsonb)
		WHERE id = $1
	`, p.tableName)
	fn := func() error {
		result, err := p.db.ExecContext(ctx, query, id, string(encoded))
		if err != nil {
			return fmt.Errorf("failed to update stage timings: %w", err)
		}
		rows, err := result.RowsAffected()
		if err != nil {
			return err
		}
		if rows == 0 {
			return fmt.Errorf("record with ID %s not found", id)
		}
		return nil
	}
	if p.asyncWrites {
		return p.runAsyncAndWait(ctx, fn)
	}
	return fn()
}
