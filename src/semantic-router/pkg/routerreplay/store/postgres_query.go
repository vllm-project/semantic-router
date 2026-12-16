package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// postgresHarnessColumn is the harness that sent a record, empty for a plain
// API client.
const postgresHarnessColumn = `COALESCE(routing_metadata->'agent'->>'harness', '')`

// QueryPage counts and reads one snapshot, so concurrent inserts cannot make
// the page disagree with its total. Only the requested page loads full bodies.
func (p *PostgresStore) QueryPage(ctx context.Context, filters QueryFilters, limit, offset int, details bool) (RecordPage, error) {
	if limit <= 0 || offset < 0 {
		return RecordPage{}, errors.New("replay query requires a positive limit and nonnegative offset")
	}
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return RecordPage{}, err
	}
	defer release()
	tx, err := p.db.BeginTx(ctx, &sql.TxOptions{ReadOnly: true, Isolation: sql.LevelRepeatableRead})
	if err != nil {
		return RecordPage{}, err
	}
	defer func() { _ = tx.Rollback() }()
	where, args := postgresReplayWhere(filters)
	page := RecordPage{Records: []Record{}}
	if page.HarnessCounts, page.Total, err = countPostgresHarnesses(ctx, tx, p.tableName, filters); err != nil {
		return RecordPage{}, err
	}
	page.Offset = min(offset, page.Total)
	columns := postgresRecordSelectColumns
	if !details {
		columns = postgresSummarySelectColumns()
	}
	//nolint:gosec // tableName is validated; filters and pagination are parameters
	query := fmt.Sprintf("SELECT %s FROM %s%s ORDER BY timestamp DESC, id DESC LIMIT $%d OFFSET $%d", columns, p.tableName, where, len(args)+1, len(args)+2)
	args = append(args, limit, page.Offset)
	rows, err := tx.QueryContext(ctx, query, args...)
	if err != nil {
		return RecordPage{}, err
	}
	page.Records, err = scanPostgresRecordList(rows)
	if err != nil {
		return RecordPage{}, err
	}
	if err = tx.Commit(); err != nil {
		return RecordPage{}, err
	}
	return page, nil
}

// countPostgresHarnesses counts in one grouped query the records every filter
// but Harness selects, by harness, and totals the ones Harness keeps. The
// Router writes a handful of harness ids, so the groups are few.
func countPostgresHarnesses(ctx context.Context, tx *sql.Tx, tableName string, filters QueryFilters) (counts map[string]int, total int, err error) {
	harnesses := filters.Harness
	filters.Harness = ""
	where, args := postgresReplayWhere(filters)
	//nolint:gosec // tableName is validated; filters are parameters
	rows, err := tx.QueryContext(ctx, "SELECT "+postgresHarnessColumn+", COUNT(*) FROM "+tableName+where+" GROUP BY 1", args...)
	if err != nil {
		return nil, 0, err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	counts = map[string]int{}
	for rows.Next() {
		var harness string
		var count int
		if err = rows.Scan(&harness, &count); err != nil {
			return nil, 0, err
		}
		if harness == "" {
			harness = HarnessAPIClient
		}
		counts[harness] += count
		if harnesses == "" || HarnessListed(harnesses, harness) {
			total += count
		}
	}
	return counts, total, rows.Err()
}

func postgresReplayWhere(filters QueryFilters) (string, []interface{}) {
	var clauses []string
	var args []interface{}
	add := func(clause string, value interface{}) {
		args = append(args, value)
		clauses = append(clauses, strings.ReplaceAll(clause, "?", fmt.Sprintf("$%d", len(args))))
	}
	if filters.RecipeSet || filters.Recipe != "" {
		add("COALESCE(recipe, '') = ?", filters.Recipe)
	}
	for _, field := range []struct{ column, value string }{
		{"decision", filters.Decision},
		{"session_id", filters.SessionID},
		{"request_kind", filters.RequestKind},
		{"review_status", filters.ReviewStatus},
		{"review_outcome", filters.ReviewOutcome},
		{"review_risk", filters.ReviewRisk},
	} {
		if field.value != "" {
			add(field.column+" = ?", field.value)
		}
	}
	if filters.Model != "" {
		add("(selected_model = ? OR original_model = ?)", filters.Model)
	}
	if filters.TurnID != "" {
		add("(turn_id = ? OR parent_turn_id = ?)", filters.TurnID)
	}
	if filters.Harness != "" {
		var placeholders []string
		for harness := range strings.SplitSeq(filters.Harness, ",") {
			if harness == HarnessAPIClient {
				harness = ""
			}
			args = append(args, harness)
			placeholders = append(placeholders, fmt.Sprintf("$%d", len(args)))
		}
		clauses = append(clauses, postgresHarnessColumn+" IN ("+strings.Join(placeholders, ", ")+")")
	}
	if filters.Search != "" {
		add("(strpos(lower(COALESCE(request_id, '')), lower(?)) > 0 OR strpos(lower(COALESCE(recipe, '')), lower(?)) > 0 OR strpos(lower(COALESCE(session_id, '')), lower(?)) > 0)", filters.Search)
	}
	if !filters.Since.IsZero() {
		// timestamp holds UTC wall-clock time without a zone.
		add("timestamp >= ?", filters.Since.UTC())
	}
	if filters.HasSession {
		clauses = append(clauses, "COALESCE(session_id, '') <> ''")
	}
	switch filters.CacheStatus {
	case "cached":
		clauses = append(clauses, "from_cache = TRUE")
	case "streamed":
		clauses = append(clauses, "streaming = TRUE")
	}
	if len(clauses) == 0 {
		return "", args
	}
	return " WHERE " + strings.Join(clauses, " AND "), args
}

// postgresSummaryToolTraceColumn keeps a trace's tool names discoverable
// without returning arguments or results, and of its steps the tool calls the
// response asked for, by type, source and name alone, as
// routerreplay.ListSummaryRecord does.
const postgresSummaryToolTraceColumn = `CASE WHEN tool_trace IS NULL OR tool_trace = 'null'::jsonb THEN NULL ELSE
			jsonb_build_object('flow', tool_trace->'flow', 'stage', tool_trace->'stage', 'tool_names',
			(SELECT jsonb_agg(name ORDER BY name) FROM (
			SELECT DISTINCT name FROM (
			SELECT jsonb_array_elements_text(COALESCE(NULLIF(tool_trace->'tool_names', 'null'::jsonb), '[]'::jsonb)) AS name
			UNION ALL SELECT step->>'tool_name' FROM jsonb_array_elements(COALESCE(NULLIF(tool_trace->'steps', 'null'::jsonb), '[]'::jsonb)) AS step
			) names WHERE name IS NOT NULL AND name <> '') distinct_names), 'steps',
			(SELECT jsonb_agg(jsonb_strip_nulls(jsonb_build_object('type', step->'type', 'source', step->'source',
			'tool_name', step->'tool_name')) ORDER BY position)
			FROM jsonb_array_elements(COALESCE(NULLIF(tool_trace->'steps', 'null'::jsonb), '[]'::jsonb))
			WITH ORDINALITY AS steps(step, position)
			WHERE COALESCE(step->>'source', '') <> 'request' AND step->>'type' = 'assistant_tool_call')) END`

// postgresRunToolTraceColumn keeps of a trace what an agent run reads: each
// step's type, source, tool, call id and status, in order, without the text,
// arguments or output it carries, and of the history the request repeats only
// what the call adds. A request repeats every earlier turn, so a session's
// traces grow with the square of its calls; the run reads the response's
// steps and, of the request's, those from its last group of assistant tool
// calls on (the tools its results answer, then the results), else from its
// last assistant turn on, else every one.
const postgresRunToolTraceColumn = `CASE WHEN tool_trace IS NULL OR tool_trace = 'null'::jsonb THEN NULL ELSE
			jsonb_strip_nulls(jsonb_build_object('flow', tool_trace->'flow', 'stage', tool_trace->'stage',
			'tool_names', tool_trace->'tool_names', 'offered_tools', tool_trace->'offered_tools',
			'steps_truncated', tool_trace->'steps_truncated',
			'dropped_step_count', tool_trace->'dropped_step_count', 'steps',
			(SELECT jsonb_agg(jsonb_strip_nulls(jsonb_build_object('type', step->'type', 'source', step->'source',
			'tool_name', step->'tool_name', 'tool_call_id', step->'tool_call_id', 'status', step->'status'))
			ORDER BY position)
			FROM (SELECT step, position, asked, max(position) FILTER (WHERE position < last_call AND NOT call) OVER () AS before_call,
			last_call, last_turn
			FROM (SELECT step, position, asked, call, max(position) FILTER (WHERE call) OVER () AS last_call,
			max(position) FILTER (WHERE asked AND step->>'type' IN ('assistant_tool_call', 'assistant_final_response')) OVER () AS last_turn
			FROM (SELECT step, position, COALESCE(step->>'source', '') = 'request' AS asked,
			COALESCE(step->>'source', '') = 'request' AND step->>'type' = 'assistant_tool_call' AS call
			FROM jsonb_array_elements(COALESCE(NULLIF(tool_trace->'steps', 'null'::jsonb), '[]'::jsonb))
			WITH ORDINALITY AS steps(step, position)) marked) bounded) cut
			WHERE NOT asked OR position >= CASE WHEN last_call IS NOT NULL THEN COALESCE(before_call, 0) + 1
			ELSE COALESCE(last_turn, 1) END))) END`

// postgresRunRouteDiagnosticsColumn keeps of the route diagnostics what an
// agent run reads: the session's action and reasons and the Looper's attempts.
const postgresRunRouteDiagnosticsColumn = `CASE WHEN route_diagnostics IS NULL OR route_diagnostics = 'null'::jsonb THEN NULL ELSE
			jsonb_strip_nulls(jsonb_build_object('looper', route_diagnostics->'looper',
			'session_action', route_diagnostics->'session_action', 'session_reason', route_diagnostics->'session_reason',
			'hard_lock_reason', route_diagnostics->'hard_lock_reason', 'decision_reason', route_diagnostics->'decision_reason')) END`

// postgresRunOutcomesColumn keeps of a record's outcomes what an agent run
// reads: each typed field and only the stop_reason and attempts metadata keys,
// preserving order while dropping bulky metadata such as execution_record and
// skipping any legacy null array elements.
const postgresRunOutcomesColumn = `CASE WHEN outcomes IS NULL OR jsonb_typeof(outcomes) <> 'array' THEN NULL ELSE
			(SELECT jsonb_agg(jsonb_strip_nulls(jsonb_build_object(
			'timestamp', elem->'timestamp', 'source', elem->'source', 'target', elem->'target',
			'target_ref', elem->'target_ref', 'verdict', elem->'verdict', 'reason', elem->'reason',
			'score', elem->'score', 'idempotency_key', elem->'idempotency_key', 'metadata',
			CASE WHEN jsonb_typeof(elem->'metadata') = 'object' THEN
			NULLIF(jsonb_strip_nulls(jsonb_build_object(
			'stop_reason', elem->'metadata'->'stop_reason',
			'attempts', elem->'metadata'->'attempts')), '{}'::jsonb)
			ELSE NULL END)) ORDER BY position)
			FROM jsonb_array_elements(outcomes) WITH ORDINALITY AS elements(elem, position)
			WHERE elem IS NOT NULL AND jsonb_typeof(elem) = 'object') END`

// postgresSafetyBoolColumn projects one boolean guard flag from the nullable
// safety_evidence JSONB column without transferring the full document.
func postgresSafetyBoolColumn(key string) string {
	return fmt.Sprintf(`CASE WHEN jsonb_typeof(safety_evidence) = 'object' THEN COALESCE(safety_evidence->'%s' = 'true'::jsonb, false) ELSE false END`, key)
}

func postgresSummarySelectColumns() string {
	return postgresLeanSelectColumns(postgresSummaryToolTraceColumn)
}

// postgresRunSelectColumns is the summary projection with each tool trace's
// steps kept as an agent run reads them, the route diagnostics narrowed to
// what it reads, and NULL for the documents it doesn't read: the session
// policy, learning, projections, signal scores, hallucination spans and
// provider cache, which are most of a record's metadata.
func postgresRunSelectColumns() string {
	columns := strings.Split(postgresRecordSelectColumns, ",")
	for i, raw := range columns {
		switch strings.TrimSpace(raw) {
		case "projections", "projection_scores", "signal_confidences", "signal_values", "session_policy", "learning",
			"hallucination_spans", "hallucination_span_details", "provider_cache":
			columns[i] = "NULL"
		case "route_diagnostics":
			columns[i] = postgresRunRouteDiagnosticsColumn
		default:
			columns[i] = postgresLeanColumn(raw, postgresRunToolTraceColumn)
		}
	}
	return strings.Join(columns, ",")
}

// postgresLeanSelectColumns reads a record without its request, response,
// prompt and tool definitions, its projection trace, or its review's action
// arguments, with the tool trace as toolTrace keeps it.
func postgresLeanSelectColumns(toolTrace string) string {
	columns := strings.Split(postgresRecordSelectColumns, ",")
	for i, raw := range columns {
		columns[i] = postgresLeanColumn(raw, toolTrace)
	}
	return strings.Join(columns, ",")
}

// postgresLeanColumn is how a lean projection reads one column of
// postgresRecordSelectColumns, as written there.
func postgresLeanColumn(raw, toolTrace string) string {
	switch strings.TrimSpace(raw) {
	case "request_body", "response_body", "prompt", "tool_definitions":
		return "''"
	case "projection_trace":
		return "NULL"
	case "review":
		return postgresReviewSummaryColumn
	case "tool_trace":
		return toolTrace
	}
	return raw
}

// QueryRun reads the records the filters select, oldest first, as an agent
// run reads them: without the request and response bodies, the prompt or the
// tool payloads, which for a long coding session are megabytes per call.
func (p *PostgresStore) QueryRun(ctx context.Context, filters QueryFilters) ([]Record, error) {
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return nil, err
	}
	defer release()
	where, args := postgresReplayWhere(filters)
	//nolint:gosec // tableName is validated; filters are parameters
	query := fmt.Sprintf("SELECT %s FROM %s%s ORDER BY timestamp ASC, id ASC", postgresRunSelectColumns(), p.tableName, where)
	rows, err := p.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	return scanPostgresRecordList(rows)
}

// ScanMetadata streams only the columns used by Insights and the routing-memory
// API, with each record's id, its place in its agent run, how it ended, the
// session policy's trace and its cache tokens, for the records the filters
// select. Large request, response, tool, safety, and learning payloads never
// cross the database wire. Its readers aggregate, so it asks for no order
// and the database need not sort the history.
func (p *PostgresStore) ScanMetadata(ctx context.Context, filters QueryFilters, visit func(Record) error) error {
	query, args := postgresMetadataQuery(p.tableName, filters, false)
	return p.scanMetadata(ctx, query, args, visit)
}

// ScanRunList streams what ScanMetadata does but the provider cache and the
// session policy, which the agent runs list doesn't read and which for an
// agent session's records are most of the metadata.
func (p *PostgresStore) ScanRunList(ctx context.Context, filters QueryFilters, visit func(Record) error) error {
	query, args := postgresMetadataQuery(p.tableName, filters, true)
	return p.scanMetadata(ctx, query, args, visit)
}

// postgresMetadataQuery is ScanMetadata's query, or with runList
// ScanRunList's, which reads the provider cache and session policy as NULL and
// adds the lean tool trace, route diagnostics and outcomes projections. Both
// scans project the four lightweight guard booleans directly in SQL.
// The filters, including Since on the indexed timestamp, are parameters.
func postgresMetadataQuery(table string, filters QueryFilters, runList bool) (string, []interface{}) {
	providerCache, sessionPolicy := "provider_cache", "session_policy"
	toolTrace, routeDiagnostics, outcomes := "NULL::jsonb", "NULL::jsonb", "NULL::jsonb"
	if runList {
		providerCache, sessionPolicy = "NULL::jsonb", "NULL::jsonb"
		toolTrace, routeDiagnostics, outcomes = postgresRunToolTraceColumn, postgresRunRouteDiagnosticsColumn, postgresRunOutcomesColumn
	}
	where, args := postgresReplayWhere(filters)
	//nolint:gosec // table is validated during store creation; filters are parameters
	return fmt.Sprintf(`SELECT id, COALESCE(request_id,''), COALESCE(recipe,''), COALESCE(decision,''),
		COALESCE(original_model,''), COALESCE(selected_model,''), COALESCE(session_id,''), COALESCE(turn_index, 0),
		from_cache, streaming, lifecycle_state, COALESCE(signals, '{}'::jsonb),
		prompt_tokens, completion_tokens, total_tokens, actual_cost, baseline_cost, cost_savings, currency, baseline_model,
		%s, timestamp, COALESCE(duration_ms, 0), request_kind, %s, COALESCE(turn_id, ''), COALESCE(parent_turn_id, ''), cost_accounting,
		routing_metadata, COALESCE(response_status, 0), COALESCE(terminal_reason, ''),
		%s, cached_prompt_tokens, cache_write_tokens,
		%s, %s, %s, COALESCE(hallucination_detected, false),
		%s, %s, %s
		FROM %s%s`,
		providerCache, postgresReviewMetadataColumn, sessionPolicy,
		postgresSafetyBoolColumn("pii_blocked"), postgresSafetyBoolColumn("pii_detected"), postgresSafetyBoolColumn("jailbreak_detected"),
		toolTrace, routeDiagnostics, outcomes,
		table, where), args
}

func (p *PostgresStore) scanMetadata(ctx context.Context, query string, args []interface{}, visit func(Record) error) (err error) {
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return err
	}
	defer release()
	rows, err := p.db.QueryContext(ctx, query, args...)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	for rows.Next() {
		row := postgresRecordRow{}
		if err = rows.Scan(&row.record.ID, &row.record.RequestID, &row.record.Recipe, &row.record.Decision,
			&row.record.OriginalModel, &row.record.SelectedModel, &row.record.SessionID, &row.record.TurnIndex,
			&row.record.FromCache, &row.record.Streaming, &row.record.LifecycleState, &row.signalsJSON,
			&row.promptTokens, &row.completionTokens, &row.totalTokens, &row.actualCost,
			&row.baselineCost, &row.costSavings, &row.currency, &row.baselineModel, &row.providerCacheJSON,
			&row.record.Timestamp, &row.record.DurationMS, &row.review.requestKind, &row.review.reviewJSON,
			&row.record.TurnID, &row.record.ParentTurnID, &row.costAccountingJSON, &row.routingMetadataJSON,
			&row.record.ResponseStatus, &row.record.TerminalReason,
			&row.sessionPolicyJSON, &row.cachedPromptTokens, &row.cacheWriteTokens,
			&row.record.PIIBlocked, &row.record.PIIDetected, &row.record.JailbreakDetected, &row.record.HallucinationDetected,
			&row.toolTraceJSON, &row.routeDiagnosticsJSON, &row.outcomesJSON); err != nil {
			return err
		}
		if err = unmarshalPostgresRoutingMetadata(row.routingMetadataJSON, &row.record); err != nil {
			return err
		}
		if err = row.review.assign(&row.record); err != nil {
			return err
		}
		if err = json.Unmarshal(row.signalsJSON, &row.record.Signals); err != nil {
			return err
		}
		if err = unmarshalReplayOptionalJSON(row.providerCacheJSON, &row.record.ProviderCache); err != nil {
			return err
		}
		if err = unmarshalReplayOptionalJSON(row.costAccountingJSON, &row.record.CostAccounting); err != nil {
			return err
		}
		if err = unmarshalReplayOptionalJSON(row.sessionPolicyJSON, &row.record.SessionPolicy); err != nil {
			return err
		}
		if err = unmarshalReplayOptionalJSON(row.toolTraceJSON, &row.record.ToolTrace); err != nil {
			return err
		}
		if err = unmarshalReplayOptionalJSON(row.routeDiagnosticsJSON, &row.record.RouteDiagnostics); err != nil {
			return err
		}
		if err = unmarshalReplayOptionalJSON(row.outcomesJSON, &row.record.Outcomes); err != nil {
			return err
		}
		assignUsageCostFields(&row.record, row.promptTokens, row.cachedPromptTokens, row.cacheWriteTokens, row.completionTokens,
			row.totalTokens, row.actualCost, row.baselineCost, row.costSavings, row.currency, row.baselineModel)
		if err = visit(row.record); err != nil {
			return err
		}
	}
	return rows.Err()
}

// RecordPrompts reads only the prompt column of the records with these ids.
func (p *PostgresStore) RecordPrompts(ctx context.Context, ids []string) (prompts map[string]string, err error) {
	prompts = make(map[string]string, len(ids))
	if len(ids) == 0 {
		return prompts, nil
	}
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return nil, err
	}
	defer release()
	placeholders := make([]string, len(ids))
	args := make([]interface{}, len(ids))
	for index, id := range ids {
		placeholders[index], args[index] = fmt.Sprintf("$%d", index+1), id
	}
	//nolint:gosec // tableName is validated during store creation; ids are parameters
	query := fmt.Sprintf("SELECT id, COALESCE(prompt, '') FROM %s WHERE id IN (%s)", p.tableName, strings.Join(placeholders, ", "))
	rows, err := p.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	for rows.Next() {
		var id, prompt string
		if err = rows.Scan(&id, &prompt); err != nil {
			return nil, err
		}
		prompts[id] = prompt
	}
	return prompts, rows.Err()
}

// ScanFilterOptions reads the distinct filter values in one grouped query, so
// a filtered scan does not have to read every record for them.
func (p *PostgresStore) ScanFilterOptions(ctx context.Context, visit func(Record) error) (err error) {
	release, err := p.lifecycle.beginMutation()
	if err != nil {
		return err
	}
	defer release()
	//nolint:gosec // tableName is validated during store creation
	query := fmt.Sprintf(`SELECT DISTINCT COALESCE(recipe,''), COALESCE(decision,''), COALESCE(selected_model,''),
		COALESCE(original_model,''), COALESCE(request_kind,'') FROM %s`, p.tableName)
	rows, err := p.db.QueryContext(ctx, query)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, rows.Close()) }()
	for rows.Next() {
		var record Record
		if err = rows.Scan(&record.Recipe, &record.Decision, &record.SelectedModel, &record.OriginalModel, &record.RequestKind); err != nil {
			return err
		}
		if err = visit(record); err != nil {
			return err
		}
	}
	return rows.Err()
}
