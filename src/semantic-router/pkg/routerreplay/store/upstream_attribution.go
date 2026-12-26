package store

import (
	"context"
	"fmt"
)

// UpstreamAttribution names the call that answered a request: the backend
// the Router sent it to, the provider that backend is configured as, the
// model the Router asked it for, and what its reply said about who answered.
// A model with several backends, among which Envoy picks, names no backend.
// The model the client requested is the record's original_model (and
// requested_model), and the model the Router selected its selected_model.
type UpstreamAttribution struct {
	Backend  string           `json:"backend,omitempty"`
	Provider string           `json:"provider,omitempty"`
	Model    string           `json:"model,omitempty"`
	Reported ReportedIdentity `json:"reported"`
}

// ReportedIdentity is what a reply said about who answered it: the model it
// names and, from a gateway that passes calls on to other providers, the
// provider it names. An empty field was not reported. A provider a gateway
// names is its claim, not proof of where the call ran.
type ReportedIdentity struct {
	Model    string `json:"model,omitempty"`
	Provider string `json:"provider,omitempty"`
}

// UpstreamAttributionWriter records the call that answered an existing
// record.
type UpstreamAttributionWriter interface {
	UpdateUpstreamAttribution(ctx context.Context, id string, upstream UpstreamAttribution) error
}

// set puts the attribution on the record's route diagnostics. It replaces the
// diagnostics instead of changing them, since a copy of the record may share
// them.
func (a UpstreamAttribution) set(record *Record) {
	diagnostics := RouteDiagnostics{}
	if record.RouteDiagnostics != nil {
		diagnostics = *record.RouteDiagnostics
	}
	diagnostics.Upstream = &a
	record.RouteDiagnostics = &diagnostics
}

// UpdateUpstreamAttribution records the call that answered a record.
func (m *MemoryStore) UpdateUpstreamAttribution(ctx context.Context, id string, upstream UpstreamAttribution) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	rec, ok := m.byID[id]
	if !ok {
		return fmt.Errorf("record with ID %s not found", id)
	}
	upstream.set(rec)
	return nil
}

// UpdateUpstreamAttribution records the call that answered a record.
func (r *RedisStore) UpdateUpstreamAttribution(ctx context.Context, id string, upstream UpstreamAttribution) error {
	return r.updateRecord(ctx, id, func(record *Record) bool {
		upstream.set(record)
		return true
	})
}

// UpdateUpstreamAttribution records the call that answered a record.
func (m *MilvusStore) UpdateUpstreamAttribution(ctx context.Context, id string, upstream UpstreamAttribution) error {
	return m.updateRecord(ctx, id, upstream.set)
}

// UpdateUpstreamAttribution records the call that answered a record.
func (q *QdrantStore) UpdateUpstreamAttribution(ctx context.Context, id string, upstream UpstreamAttribution) error {
	return q.updateRecord(ctx, id, upstream.set)
}

// UpdateUpstreamAttribution records the call that answered a record in its
// route diagnostics, keeping the rest of them. A record written without route
// diagnostics gets them.
func (p *PostgresStore) UpdateUpstreamAttribution(ctx context.Context, id string, upstream UpstreamAttribution) error {
	return p.setRouteDiagnosticsMember(ctx, id, "upstream", upstream)
}
