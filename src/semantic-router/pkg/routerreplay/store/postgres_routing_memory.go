package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
)

// ScanRoutingMemory reads only the columns the routing-memory views read, and
// takes the session policy's utility trace, the agent identity and the
// reasoning effort out of their documents in SQL, so neither the rest of those
// documents nor the signals, cost accounting, provider cache or review are
// sent or decoded. A record's SessionPolicy holds only "utility", undecoded
// (json.RawMessage).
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
			utilityJSON, agentJSON                              []byte
		)
		if err = rows.Scan(&record.ID, &record.SessionID, &record.TurnIndex, &record.Timestamp, &record.Recipe,
			&record.Decision, &record.SelectedModel, &prompt, &cachedPrompt, &cacheWrite, &completion, &total,
			&actualCost, &currency, &utilityJSON, &agentJSON, &record.ReasoningEffort); err != nil {
			return err
		}
		if len(utilityJSON) > 0 && string(utilityJSON) != "null" {
			record.SessionPolicy = map[string]interface{}{"utility": json.RawMessage(utilityJSON)}
		}
		if err = unmarshalReplayOptionalJSON(agentJSON, &record.Agent); err != nil {
			return err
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
// including the window's Since on the indexed timestamp, are parameters.
func postgresRoutingMemoryQuery(table string, filters QueryFilters) (string, []interface{}) {
	where, args := postgresReplayWhere(filters)
	//nolint:gosec // table is validated during store creation; filters are parameters
	return fmt.Sprintf(`SELECT id, COALESCE(session_id,''), COALESCE(turn_index, 0), timestamp, COALESCE(recipe,''),
		COALESCE(decision,''), COALESCE(selected_model,''), prompt_tokens, cached_prompt_tokens, cache_write_tokens,
		completion_tokens, total_tokens, actual_cost, currency, session_policy->'utility', routing_metadata->'agent',
		COALESCE(routing_metadata->>'reasoning_effort', '')
		FROM %s%s`, table, where), args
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
