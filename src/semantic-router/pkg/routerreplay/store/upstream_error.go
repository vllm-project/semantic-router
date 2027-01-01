package store

import (
	"context"
	"encoding/json"
	"fmt"
)

// UpstreamError is what the Router keeps of an upstream error reply: its
// status, content type, size and wire format, and the provider's error type,
// code and param where the reply names them, with its message cut to a
// bounded excerpt without quoted strings. The reply's body itself, which may
// repeat the prompt, is never kept. Keys are the top-level members of a JSON
// reply the Router could not read as its wire format's error.
type UpstreamError struct {
	Status      int      `json:"status"`
	ContentType string   `json:"content_type,omitempty"`
	Bytes       int      `json:"bytes"`
	WireFormat  string   `json:"wire_format,omitempty"`
	Decoded     bool     `json:"decoded"`
	Type        string   `json:"type,omitempty"`
	Code        string   `json:"code,omitempty"`
	Param       string   `json:"param,omitempty"`
	Message     string   `json:"message,omitempty"`
	Keys        []string `json:"keys,omitempty"`
	Model       string   `json:"model,omitempty"`
}

// UpstreamErrorWriter records the upstream error reply of an existing
// record.
type UpstreamErrorWriter interface {
	UpdateUpstreamError(ctx context.Context, id string, upstreamError UpstreamError) error
}

// clone copies the error, its keys included.
func (e *UpstreamError) clone() *UpstreamError {
	if e == nil {
		return nil
	}
	cloned := *e
	cloned.Keys = cloneStringSlice(e.Keys)
	return &cloned
}

// set puts the error on the record's route diagnostics. It replaces the
// diagnostics instead of changing them, since a copy of the record may share
// them.
func (e UpstreamError) set(record *Record) {
	diagnostics := RouteDiagnostics{}
	if record.RouteDiagnostics != nil {
		diagnostics = *record.RouteDiagnostics
	}
	diagnostics.UpstreamError = e.clone()
	record.RouteDiagnostics = &diagnostics
}

// UpdateUpstreamError records the upstream error reply of a record.
func (m *MemoryStore) UpdateUpstreamError(ctx context.Context, id string, upstreamError UpstreamError) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.byID[id]
	if !ok {
		return fmt.Errorf("record with ID %s not found", id)
	}
	upstreamError.set(rec)
	return nil
}

// UpdateUpstreamError records the upstream error reply of a record.
func (r *RedisStore) UpdateUpstreamError(ctx context.Context, id string, upstreamError UpstreamError) error {
	return r.updateRecord(ctx, id, func(record *Record) bool {
		upstreamError.set(record)
		return true
	})
}

// UpdateUpstreamError records the upstream error reply of a record.
func (m *MilvusStore) UpdateUpstreamError(ctx context.Context, id string, upstreamError UpstreamError) error {
	return m.updateRecord(ctx, id, upstreamError.set)
}

// UpdateUpstreamError records the upstream error reply of a record.
func (q *QdrantStore) UpdateUpstreamError(ctx context.Context, id string, upstreamError UpstreamError) error {
	return q.updateRecord(ctx, id, upstreamError.set)
}

// UpdateUpstreamError records the upstream error reply of a record in its
// route diagnostics, keeping the rest of them. A record written without
// route diagnostics gets them.
func (p *PostgresStore) UpdateUpstreamError(ctx context.Context, id string, upstreamError UpstreamError) error {
	return p.setRouteDiagnosticsMember(ctx, id, "upstream_error", upstreamError)
}

// setRouteDiagnosticsMember sets one member of a record's route diagnostics,
// keeping the rest of them. A record written without route diagnostics gets
// them. member is the JSON name of a RouteDiagnostics field.
func (p *PostgresStore) setRouteDiagnosticsMember(ctx context.Context, id, member string, value any) error {
	encoded, err := json.Marshal(value)
	if err != nil {
		return fmt.Errorf("marshal %s: %w", member, err)
	}
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return err
	}
	defer release()
	//nolint:gosec // tableName is validated during store creation and member names a RouteDiagnostics field
	query := fmt.Sprintf(`
		UPDATE %s
		SET route_diagnostics = jsonb_set(
		        CASE WHEN jsonb_typeof(route_diagnostics) = 'object' THEN route_diagnostics ELSE '{}'::jsonb END,
		        '{%s}', $2::jsonb)
		WHERE id = $1
	`, p.tableName, member)
	fn := func() error {
		result, err := p.db.ExecContext(ctx, query, id, string(sanitizePostgresJSON(encoded)))
		if err != nil {
			return fmt.Errorf("failed to update %s: %w", member, err)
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
