package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
)

// RoutingMemoryFallbackKeys are the fallback outcome's metadata keys the
// routing-memory views read. The scan sends no other key, not the
// execution record nor the token counts.
var RoutingMemoryFallbackKeys = []string{
	"initial_model", "fallback_model", "final_status", "served_by_fallback", "anchor_model", "anchor_effort", "retry_same_model",
}

// ScanRoutingMemory reads only the columns the routing-memory views read, and
// takes the session policy's utility and failover traces, the agent
// identity, the reasoning effort, the selection method, the session action,
// the client's protocol, the Looper parent request and the fallback outcome's labels out of their
// documents in SQL, so neither the rest of those documents nor the signals,
// cost accounting, provider cache or review are sent or decoded. A record's
// SessionPolicy holds only "utility" and "failover", undecoded
// (json.RawMessage), and is empty, not nil, for a record that has a session
// policy document without either.
func (p *PostgresStore) ScanRoutingMemory(ctx context.Context, filters QueryFilters, visit func(Record) error) (err error) {
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return err
	}
	defer release()
	query, args := postgresRoutingMemoryQuery(p.tableName, filters)
	rows, err := p.db.QueryContext(ctx, query, args...)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	for rows.Next() {
		var (
			record                                              Record
			prompt, cachedPrompt, cacheWrite, completion, total sql.NullInt64
			actualCost                                          sql.NullFloat64
			currency                                            sql.NullString
			utilityJSON, agentJSON, failoverJSON, fallbackJSON  []byte
			requestKind, sessionAction                          string
			hasPolicy                                           bool
		)
		if err = rows.Scan(&record.ID, &record.SessionID, &record.TurnIndex, &record.Timestamp, &record.Recipe,
			&record.Decision, &record.SelectedModel, &prompt, &cachedPrompt, &cacheWrite, &completion, &total,
			&actualCost, &currency, &utilityJSON, &agentJSON, &record.ReasoningEffort,
			&requestKind, &record.SelectionMethod, &sessionAction, &hasPolicy, &failoverJSON, &fallbackJSON,
			&record.ClientProtocol, &record.PreviousResponseID, &record.ParentRequestID); err != nil {
			return err
		}
		record.RequestKind = RequestKind(requestKind)
		if hasPolicy {
			record.SessionPolicy = map[string]interface{}{}
			for key, raw := range map[string][]byte{"utility": utilityJSON, "failover": failoverJSON} {
				if len(raw) > 0 && string(raw) != "null" {
					record.SessionPolicy[key] = json.RawMessage(raw)
				}
			}
		}
		if err = unmarshalReplayOptionalJSON(agentJSON, &record.Agent); err != nil {
			return err
		}
		if sessionAction != "" {
			record.RouteDiagnostics = &RouteDiagnostics{SessionAction: sessionAction}
		}
		if len(fallbackJSON) > 0 && string(fallbackJSON) != "null" {
			outcome := Outcome{Source: OutcomeSourceFallback}
			if err = json.Unmarshal(fallbackJSON, &outcome.Metadata); err != nil {
				return err
			}
			record.Outcomes = []Outcome{outcome}
		}
		assignUsageCostFields(&record, prompt, cachedPrompt, cacheWrite, completion, total, actualCost,
			sql.NullFloat64{}, sql.NullFloat64{}, currency, sql.NullString{})
		if err = visit(record); err != nil {
			return err
		}
	}
	return rows.Err()
}

// postgresRoutingMemoryQuery is ScanRoutingMemory's query: the filters,
// including the window's Since on the indexed timestamp, are parameters. A
// record written before the Router recorded the client's protocol takes the
// one its tool trace's first step names, when the trace kept its steps.
func postgresRoutingMemoryQuery(table string, filters QueryFilters) (string, []interface{}) {
	where, args := postgresReplayWhere(filters)
	fallback := "jsonb_strip_nulls(jsonb_build_object("
	for index, key := range RoutingMemoryFallbackKeys {
		if index > 0 {
			fallback += ", "
		}
		fallback += fmt.Sprintf("'%s', o->'metadata'->>'%s'", key, key)
	}
	fallback += "))"
	//nolint:gosec // table is validated during store creation; the keys are constants; filters are parameters
	return fmt.Sprintf(`SELECT id, COALESCE(session_id,''), COALESCE(turn_index, 0), timestamp, COALESCE(recipe,''),
		COALESCE(decision,''), COALESCE(selected_model,''), prompt_tokens, cached_prompt_tokens, cache_write_tokens,
		completion_tokens, total_tokens, actual_cost, currency, session_policy->'utility', routing_metadata->'agent',
		COALESCE(routing_metadata->>'reasoning_effort', ''), COALESCE(request_kind, ''),
		COALESCE(routing_metadata->>'selection_method', ''), COALESCE(route_diagnostics->>'session_action', ''),
		COALESCE(jsonb_typeof(session_policy) = 'object', false), session_policy->'failover',
		(SELECT %s FROM jsonb_array_elements(CASE WHEN jsonb_typeof(outcomes) = 'array' THEN outcomes ELSE '[]'::jsonb END) o
		 WHERE o->>'source' = '%s' LIMIT 1),
		COALESCE(NULLIF(routing_metadata->>'client_protocol', ''), tool_trace #>> '{steps,0,api_type}', ''),
		COALESCE(previous_response_id, ''), COALESCE(routing_metadata->>'parent_request_id', '')
		FROM %s%s`, fallback, OutcomeSourceFallback, table, where), args
}

// SessionIDs lists the distinct sessions of the records the filters select.
func (p *PostgresStore) SessionIDs(ctx context.Context, filters QueryFilters) (ids []string, err error) {
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return nil, err
	}
	defer release()
	where, args := postgresReplayWhere(filters)
	//nolint:gosec // tableName is validated during store creation; filters are parameters
	query := fmt.Sprintf(`SELECT DISTINCT session_id FROM %s%s`, p.tableName, where)
	rows, err := p.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	for rows.Next() {
		var id sql.NullString
		if err = rows.Scan(&id); err != nil {
			return nil, err
		}
		if id.String != "" {
			ids = append(ids, id.String)
		}
	}
	return ids, rows.Err()
}
