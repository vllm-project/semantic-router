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

// The runs list's scan filters its window on the indexed timestamp in SQL and
// reads neither the provider cache nor the session policy; the metadata scan
// keeps both, in the same place, so one row decoder reads either.
func TestPostgresRunListQueryWindow(t *testing.T) {
	since := time.Date(2026, 12, 14, 2, 0, 0, 0, time.FixedZone("CST", 8*3600))
	filters := QueryFilters{HasSession: true, Since: since}
	runs, args := postgresMetadataQuery("replay", filters, true)
	for _, expression := range []string{"FROM replay WHERE", "COALESCE(session_id, '') <> ''", "timestamp >= $1", "baseline_model,\n\t\tNULL::jsonb, timestamp", "''),\n\t\tNULL::jsonb, cached_prompt_tokens"} {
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
	if strings.Count(metadata, ",") != strings.Count(runs, ",") || !strings.Contains(metadata, "provider_cache, timestamp") || !strings.Contains(metadata, "session_policy, cached_prompt_tokens") {
		t.Fatalf("the metadata scan's columns moved: %s", metadata)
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
// reads the bodies, prompt and tool definitions as empty and each tool step
// without its payload.
func TestPostgresRunColumnsLeaveTheBodiesOut(t *testing.T) {
	run := postgresRunSelectColumns()
	if got := strings.Count(run, "''"); got != 4 {
		t.Fatalf("run projection blanks %d text columns, want 4", got)
	}
	for _, key := range []string{"'type'", "'source'", "'tool_name'", "'tool_call_id'", "'status'", "WITH ORDINALITY"} {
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
