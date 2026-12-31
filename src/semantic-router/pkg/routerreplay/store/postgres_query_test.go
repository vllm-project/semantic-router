package store

import (
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestPostgresReplayWhereParameters(t *testing.T) {
	// since in another zone: the timestamp column holds UTC wall-clock time.
	since := time.Date(2026, 11, 16, 0, 0, 0, 0, time.FixedZone("KST", 9*3600))
	filters := QueryFilters{Recipe: "recipe'", Decision: "decision", SessionID: "session", Model: "model", Search: "_%_'", CacheStatus: "cached", Since: since}
	where, args := postgresReplayWhere(filters)
	if strings.Contains(where, filters.Recipe) || strings.Contains(where, filters.Search) || strings.Contains(where, " LIKE ") {
		t.Fatalf("filters must remain literal parameters: %s", where)
	}
	if !reflect.DeepEqual(args, []interface{}{filters.Recipe, filters.Decision, filters.SessionID, filters.Model, filters.Search, since.UTC()}) {
		t.Fatalf("unexpected args: %#v", args)
	}
	for _, expression := range []string{"COALESCE(recipe, '') = $1", "decision = $2", "session_id = $3", "selected_model = $4 OR original_model = $4", "strpos(lower(COALESCE(session_id, '')), lower($5))", "timestamp >= $6", "from_cache = TRUE"} {
		if !strings.Contains(where, expression) {
			t.Fatalf("missing %s in %s", expression, where)
		}
	}
}

// The routing-memory scan filters its window on the indexed timestamp in SQL
// and selects only the session policy's utility trace.
func TestPostgresRoutingMemoryQueryWindow(t *testing.T) {
	since := time.Date(2026, 12, 13, 2, 0, 0, 0, time.FixedZone("CST", 8*3600))
	query, args := postgresRoutingMemoryQuery("replay", QueryFilters{HasSession: true, Since: since})
	for _, expression := range []string{"FROM replay WHERE", "COALESCE(session_id, '') <> ''", "timestamp >= $1", "session_policy->'utility'"} {
		if !strings.Contains(query, expression) {
			t.Fatalf("missing %s in %s", expression, query)
		}
	}
	if strings.Contains(query, "currency, session_policy,") {
		t.Fatalf("the scan selects the whole session policy: %s", query)
	}
	if !reflect.DeepEqual(args, []interface{}{since.UTC()}) {
		t.Fatalf("args = %#v, want the window's start in UTC", args)
	}
}

// The runs list's scan filters its window on the indexed timestamp in SQL,
// reads neither the provider cache nor the session policy, and adds the lean
// tool trace, route diagnostics and outcomes projections; the metadata scan
// keeps provider cache and session policy and reads those three as NULL::jsonb,
// while both scans project the four guard booleans in the same column positions
// so one row decoder reads either.
func TestPostgresRunListQueryWindow(t *testing.T) {
	since := time.Date(2026, 12, 14, 2, 0, 0, 0, time.FixedZone("CST", 8*3600))
	filters := QueryFilters{HasSession: true, Since: since}
	runs, args := postgresMetadataQuery("replay", filters, true)
	for _, expression := range []string{"FROM replay WHERE", "COALESCE(session_id, '') <> ''", "timestamp >= $1"} {
		if !strings.Contains(runs, expression) {
			t.Fatalf("missing %q in %s", expression, runs)
		}
	}
	if strings.Contains(runs, "provider_cache") || strings.Contains(runs, "session_policy") {
		t.Fatalf("the runs scan reads the provider cache or the session policy: %s", runs)
	}
	if !reflect.DeepEqual(args, []interface{}{since.UTC()}) {
		t.Fatalf("args = %#v, want the window's start in UTC", args)
	}
	metadata, _ := postgresMetadataQuery("replay", filters, false)
	selectColumns := func(query string) []string {
		proj, _, ok := strings.Cut(strings.TrimPrefix(strings.TrimSpace(query), "SELECT "), "FROM replay")
		if !ok {
			t.Fatalf("missing FROM replay in query: %s", query)
		}
		return postgresTopLevelColumns(strings.TrimSpace(proj))
	}
	runCols := selectColumns(runs)
	metaCols := selectColumns(metadata)
	if len(metaCols) != len(runCols) {
		t.Fatalf("metadata scan has %d top-level columns, runs scan has %d", len(metaCols), len(runCols))
	}
	// provider_cache and session_policy stay aligned and are NULL::jsonb only in ScanRunList.
	var sawProviderCache, sawSessionPolicy bool
	for i := range metaCols {
		metaCol, runCol := strings.TrimSpace(metaCols[i]), strings.TrimSpace(runCols[i])
		switch metaCol {
		case "provider_cache":
			sawProviderCache = true
			if runCol != "NULL::jsonb" {
				t.Fatalf("runs scan column %d = %q, want NULL::jsonb for provider_cache", i, runCol)
			}
		case "session_policy":
			sawSessionPolicy = true
			if runCol != "NULL::jsonb" {
				t.Fatalf("runs scan column %d = %q, want NULL::jsonb for session_policy", i, runCol)
			}
		}
	}
	if !sawProviderCache || !sawSessionPolicy {
		t.Fatalf("metadata scan lost provider_cache (%v) or session_policy (%v)", sawProviderCache, sawSessionPolicy)
	}

	// Both scans project the 4 guard booleans directly before the 3 lean JSONB columns.
	guardStart := len(metaCols) - 7
	wantGuards := []string{
		"safety_evidence->'pii_blocked' = 'true'::jsonb",
		"safety_evidence->'pii_detected' = 'true'::jsonb",
		"safety_evidence->'jailbreak_detected' = 'true'::jsonb",
		"COALESCE(hallucination_detected, false)",
	}
	for offset, want := range wantGuards {
		metaCol := strings.TrimSpace(metaCols[guardStart+offset])
		runCol := strings.TrimSpace(runCols[guardStart+offset])
		if metaCol != runCol || !strings.Contains(metaCol, want) {
			t.Fatalf("guard column %d mismatch: meta=%q run=%q want substring %q", guardStart+offset, metaCol, runCol, want)
		}
		if offset < 3 && (!strings.Contains(metaCol, "jsonb_typeof(safety_evidence) = 'object'") || strings.Contains(metaCol, "::boolean")) {
			t.Fatalf("guard column %d must use safe JSONB boolean comparison: %q", guardStart+offset, metaCol)
		}
	}

	// ScanMetadata leaves tool_trace, route_diagnostics, and outcomes as NULL::jsonb,
	// while ScanRunList keeps their lean projections and strips payloads.
	leanStart := len(metaCols) - 3
	for offset, name := range []string{"tool_trace", "route_diagnostics", "outcomes"} {
		if got := strings.TrimSpace(metaCols[leanStart+offset]); got != "NULL::jsonb" {
			t.Fatalf("metadata scan reads %s as %q, want NULL::jsonb", name, got)
		}
	}
	runToolTrace := strings.TrimSpace(runCols[leanStart])
	for _, key := range []string{"'offered_tools'", "'tool_call_id'", "'status'", "WITH ORDINALITY"} {
		if !strings.Contains(runToolTrace, key) {
			t.Fatalf("runs scan tool_trace missing %s: %s", key, runToolTrace)
		}
	}
	for _, stripped := range []string{"'arguments'", "'output'", "'text'", "'raw_output'"} {
		if strings.Contains(runToolTrace, stripped) {
			t.Fatalf("runs scan tool_trace kept %s: %s", stripped, runToolTrace)
		}
	}
	runRouteDiag := strings.TrimSpace(runCols[leanStart+1])
	for _, key := range []string{"'looper'", "'session_action'", "'session_reason'", "'hard_lock_reason'", "'decision_reason'"} {
		if !strings.Contains(runRouteDiag, key) {
			t.Fatalf("runs scan route_diagnostics missing %s: %s", key, runRouteDiag)
		}
	}
	runOutcomes := strings.TrimSpace(runCols[leanStart+2])
	for _, key := range []string{"jsonb_typeof(outcomes) <> 'array'", "'stop_reason'", "'attempts'", "'verdict'", "'source'", "WITH ORDINALITY"} {
		if !strings.Contains(runOutcomes, key) {
			t.Fatalf("runs scan outcomes missing %s: %s", key, runOutcomes)
		}
	}
	if strings.Contains(runOutcomes, "'execution_record'") {
		t.Fatalf("runs scan outcomes kept execution_record: %s", runOutcomes)
	}
}

// has_session keeps the records with a session id, with no parameter.
func TestPostgresReplayWhereHasSession(t *testing.T) {
	where, args := postgresReplayWhere(QueryFilters{HasSession: true})
	if where != " WHERE COALESCE(session_id, '') <> ''" || len(args) != 0 {
		t.Fatalf("where = %q args = %v", where, args)
	}
}

// The run projection keeps every column of a full record, in order, but
// reads the bodies, prompt and tool definitions as empty, the documents the
// run doesn't read as NULL, the route diagnostics narrowed, and each tool step
// without its payload.
func TestPostgresRunColumnsLeaveTheBodiesOut(t *testing.T) {
	run := postgresRunSelectColumns()
	columns := postgresTopLevelColumns(run)
	names := strings.Split(postgresRecordSelectColumns, ",")
	if len(columns) != len(names) {
		t.Fatalf("run projection has %d columns, want %d", len(columns), len(names))
	}
	for index, raw := range names {
		name, column := strings.TrimSpace(raw), strings.TrimSpace(columns[index])
		switch name {
		case "request_body", "response_body", "prompt", "tool_definitions":
			if column != "''" {
				t.Fatalf("run projection reads %s as %s, want ''", name, column)
			}
		case "projection_trace", "projections", "projection_scores", "signal_confidences", "signal_values", "session_policy",
			"learning", "hallucination_spans", "hallucination_span_details", "provider_cache":
			if column != "NULL" {
				t.Fatalf("run projection reads %s as %s, want NULL", name, column)
			}
		case "route_diagnostics":
			if !strings.Contains(column, "'looper'") || !strings.Contains(column, "'session_action'") || strings.Contains(column, "'learning'") {
				t.Fatalf("run projection reads the route diagnostics as %s", column)
			}
		case "tool_trace":
			if !strings.Contains(column, "'offered_tools'") {
				t.Fatalf("run projection drops offered_tools from tool_trace: %s", column)
			}
		}
	}
	for _, key := range []string{"'offered_tools'", "'type'", "'source'", "'tool_name'", "'tool_call_id'", "'status'", "WITH ORDINALITY"} {
		if !strings.Contains(run, key) {
			t.Fatalf("run projection keeps no %s of the tool steps", key)
		}
	}
	for _, payload := range []string{"'arguments'", "'output'", "'text'", "'raw_output'"} {
		if strings.Contains(run, payload) {
			t.Fatalf("run projection keeps the steps' %s", payload)
		}
	}
	if strings.Contains(postgresSummarySelectColumns(), "tool_call_id") {
		t.Fatal("the list projection changed: it keeps tool names only")
	}
}

// postgresTopLevelColumns splits a projection at the commas outside
// parentheses and quotes.
func postgresTopLevelColumns(projection string) []string {
	var columns []string
	depth, quoted, start := 0, false, 0
	for index, char := range projection {
		switch {
		case char == '\'':
			quoted = !quoted
		case quoted:
		case char == '(':
			depth++
		case char == ')':
			depth--
		case char == ',' && depth == 0:
			columns = append(columns, projection[start:index])
			start = index + 1
		}
	}
	return append(columns, projection[start:])
}

// A harness filter matches the harness in a record's routing metadata, each
// harness a parameter, and an API client as a record without one.
func TestPostgresReplayWhereHarness(t *testing.T) {
	where, args := postgresReplayWhere(QueryFilters{SessionID: "session", Harness: HarnessAPIClient + "," + HarnessCodex})
	if !reflect.DeepEqual(args, []interface{}{"session", "", HarnessCodex}) {
		t.Fatalf("unexpected args: %#v", args)
	}
	clause := "COALESCE(routing_metadata->'agent'->>'harness', '') IN ($2, $3)"
	if !strings.Contains(where, "session_id = $1") || !strings.Contains(where, clause) {
		t.Fatalf("missing %s in %s", clause, where)
	}
	if where, _ := postgresReplayWhere(QueryFilters{SessionID: "session"}); strings.Contains(where, "harness") {
		t.Fatalf("no harness filter must leave the harness alone: %s", where)
	}
}

func TestFilterHarnessNamesPlainClients(t *testing.T) {
	for _, test := range []struct {
		agent *AgentIdentity
		want  string
	}{
		{nil, HarnessAPIClient},
		{&AgentIdentity{ID: "agent-hash"}, HarnessAPIClient},
		{&AgentIdentity{Harness: HarnessClaudeCode, ID: "agent-hash"}, HarnessClaudeCode},
	} {
		if got := FilterHarness(Record{Agent: test.agent}); got != test.want {
			t.Fatalf("FilterHarness(%+v) = %q, want %q", test.agent, got, test.want)
		}
	}
	list := HarnessAPIClient + "," + HarnessCodex
	if !HarnessListed(list, HarnessCodex) || !HarnessListed(list, HarnessAPIClient) || HarnessListed(list, HarnessClaudeCode) || HarnessListed("", HarnessAPIClient) {
		t.Fatalf("HarnessListed misreads %q", list)
	}
}
