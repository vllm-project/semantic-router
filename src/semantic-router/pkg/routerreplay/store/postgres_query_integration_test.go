package store

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
)

// StorageIntegration: postgres
func TestPostgresQueryBeyondTenThousandIntegration(t *testing.T) {
	storagetest.Require(t, "postgres")
	raw := os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")
	if raw == "" {
		storagetest.Unavailable(t, "postgres", "set ROUTER_REPLAY_TEST_POSTGRES_CONFIG to run against PostgreSQL")
	}
	var cfg PostgresConfig
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		t.Fatal("invalid PostgreSQL test config")
	}
	cfg.TableName = fmt.Sprintf("replay_query_%d", time.Now().UnixNano())
	postgres, err := NewPostgresStore(&cfg, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		//nolint:gosec // generated table name is validated by NewPostgresStore
		if _, dropErr := postgres.db.Exec("DROP TABLE IF EXISTS " + cfg.TableName); dropErr != nil {
			t.Error(dropErr)
		}
		_ = postgres.Close()
	})
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	fixture := postgresMetadataFixture()
	fixture.ID, fixture.RequestID, fixture.Recipe = "record-00000", "benchmark_%_request", "evaluation"
	fixture.LifecycleState = LifecycleCompleted
	fixture.ResponseStatus, fixture.TerminalReason = 400, "request_rejected"
	fixture.SessionID = "old-session"
	fixture.RequestBody, fixture.ResponseBody = strings.Repeat("request", 32), strings.Repeat("response", 32)
	fixture.ToolTrace = &ToolTrace{ToolNames: []string{"lookup"}, Steps: []ToolTraceStep{{ToolName: "calculate", Text: strings.Repeat("large result", 16)}}}
	if _, err = postgres.Add(ctx, fixture); err != nil {
		t.Fatal(err)
	}
	// The oldest matching rows lie beyond the former 10,000-row cutoff. Equal
	// timestamps also exercise stable ID ordering across page boundaries.
	//nolint:gosec // generated table name is validated by NewPostgresStore
	query := fmt.Sprintf(`INSERT INTO %[1]s SELECT copied.*
 FROM %[1]s seed CROSS JOIN generate_series(1,12249) i
 CROSS JOIN LATERAL jsonb_populate_record(NULL::%[1]s, to_jsonb(seed) || jsonb_build_object(
 'id', 'record-' || lpad(i::text,5,'0'), 'recipe', CASE WHEN i < 12230 THEN 'evaluation' ELSE 'other' END,
 'session_id', CASE WHEN i IN (1,12249) THEN 'old-session' ELSE 'unrelated-session' END)) copied
 WHERE seed.id='record-00000'`, cfg.TableName)
	if _, err = postgres.db.ExecContext(ctx, query); err != nil {
		t.Fatal(err)
	}
	filters := QueryFilters{Recipe: "evaluation", Search: "_%_", Model: fixture.SelectedModel}
	page, err := postgres.QueryPage(ctx, filters, 5, 12225, false)
	if err != nil {
		t.Fatal(err)
	}
	if page.Total != 12230 || page.Offset != 12225 || len(page.Records) != 5 || page.Records[0].ID != "record-00004" || page.Records[4].ID != fixture.ID {
		t.Fatalf("incorrect final page: total=%d offset=%d records=%v", page.Total, page.Offset, page.Records)
	}
	for _, record := range page.Records {
		if record.RequestBody != "" || record.ResponseBody != "" || record.ToolTrace == nil || len(record.ToolTrace.Steps) != 0 || strings.Join(record.ToolTrace.ToolNames, ",") != "calculate,lookup" {
			t.Fatal("summary query fetched captured bodies or lost tool names")
		}
	}
	past, err := postgres.QueryPage(ctx, filters, 5, 99999, false)
	if err != nil || len(past.Records) != 0 || past.Offset != 12230 || past.Total != 12230 {
		t.Fatalf("past-end page=%+v err=%v", past, err)
	}
	detail, err := postgres.QueryPage(ctx, filters, 1, 12229, true)
	if err != nil || detail.Records[0].RequestBody != fixture.RequestBody || len(detail.Records[0].ToolTrace.Steps) != 1 {
		t.Fatalf("detail page failed: %v", err)
	}
	count, matching := 0, 0
	err = postgres.ScanMetadata(ctx, QueryFilters{}, func(record Record) error {
		count++
		if record.Recipe == "evaluation" {
			matching++
		}
		if record.RequestBody != "" || record.ResponseBody != "" || record.ToolTrace != nil || record.Prompt != "" {
			return errors.New("metadata scan fetched a captured payload")
		}
		// Insights reads a refusal from how the record ended.
		if record.ResponseStatus != 400 || record.TerminalReason != "request_rejected" {
			return errors.New("metadata scan left out how the record ended")
		}
		return nil
	})
	if err != nil || count != 12250 || matching != 12230 {
		t.Fatalf("scan count=%d matching=%d err=%v", count, matching, err)
	}
	// A filtered scan reads only the selected rows; the filter options still
	// come from every row.
	filtered := 0
	err = postgres.ScanMetadata(ctx, QueryFilters{Recipe: "other", SessionID: "unrelated-session"}, func(record Record) error {
		if record.Recipe != "other" || record.SessionID != "unrelated-session" {
			return errors.New("filtered scan returned an unselected record")
		}
		filtered++
		return nil
	})
	if err != nil || filtered != 19 {
		t.Fatalf("filtered scan count=%d err=%v", filtered, err)
	}
	recipes := map[string]bool{}
	if err = postgres.ScanFilterOptions(ctx, func(record Record) error {
		recipes[record.Recipe] = true
		return nil
	}); err != nil || len(recipes) != 2 || !recipes["evaluation"] || !recipes["other"] {
		t.Fatalf("filter options recipes=%v err=%v", recipes, err)
	}
	scoped, err := postgres.QueryPage(ctx, QueryFilters{SessionID: "old-session", Recipe: "evaluation", RecipeSet: true}, 100, 0, true)
	if err != nil || scoped.Total != 2 || len(scoped.Records) != 2 {
		t.Fatalf("old scoped session=%+v err=%v", scoped, err)
	}
	unscoped, err := postgres.QueryPage(ctx, QueryFilters{SessionID: "old-session"}, 100, 0, true)
	if err != nil || unscoped.Total != 3 {
		t.Fatalf("cross-recipe session total=%d err=%v", unscoped.Total, err)
	}
	// The search box matches a session id as the in-memory matcher does.
	searched, err := postgres.QueryPage(ctx, QueryFilters{Search: "OLD-SESS"}, 100, 0, false)
	if err != nil || searched.Total != 3 {
		t.Fatalf("session search total=%d err=%v", searched.Total, err)
	}
	// since compares the zone-less timestamp column in UTC: the rows' own
	// instant written in another zone keeps them, a second later drops them.
	for _, window := range []struct {
		since time.Time
		want  int
	}{{fixture.Timestamp.In(time.FixedZone("KST", 9*3600)), 3}, {fixture.Timestamp.Add(time.Second), 0}} {
		windowed, windowErr := postgres.QueryPage(ctx, QueryFilters{SessionID: "old-session", Since: window.since}, 100, 0, false)
		if windowErr != nil || windowed.Total != window.want {
			t.Fatalf("since %s total=%d err=%v", window.since, windowed.Total, windowErr)
		}
	}
	//nolint:gosec // generated table name is validated by NewPostgresStore
	if _, err = postgres.db.ExecContext(ctx, "UPDATE "+cfg.TableName+" SET recipe=NULL WHERE id=$1", "record-12249"); err != nil {
		t.Fatal(err)
	}
	legacy, err := postgres.QueryPage(ctx, QueryFilters{SessionID: "old-session", RecipeSet: true}, 100, 0, true)
	if err != nil || legacy.Total != 1 || legacy.Records[0].ID != "record-12249" {
		t.Fatalf("legacy recipe session=%+v err=%v", legacy, err)
	}
	stopped := errors.New("stop scan")
	if err = postgres.ScanMetadata(ctx, QueryFilters{}, func(Record) error { return stopped }); !errors.Is(err, stopped) {
		t.Fatalf("callback failure was hidden: %v", err)
	}
}

// A run read returns one session oldest first without its bodies, prompt or
// tool definitions, and keeps each tool step's kind, source, tool, call id
// and status but not the text, arguments or output it carried.
//
// StorageIntegration: postgres
func TestPostgresQueryRunIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	start := time.Unix(1700000000, 0).UTC()
	large := strings.Repeat("a long agent history ", 4096)
	for index, id := range []string{"turn-2", "turn-1", "elsewhere"} {
		record := postgresMetadataFixture()
		record.ID, record.RequestID = id, id
		record.SelectedModel, record.Agent = "qwen", &AgentIdentity{Harness: HarnessCodex}
		record.SessionID = "session-a"
		if id == "elsewhere" {
			record.SessionID = "session-b"
		}
		record.Timestamp = start.Add(time.Duration(2-index) * time.Second)
		record.RequestBody, record.ResponseBody, record.Prompt, record.ToolDefinitions = large, large, large, large
		record.ToolTrace = &ToolTrace{Flow: "client", ToolNames: []string{"read"}, OfferedTools: []string{"read", "bash"}, Steps: []ToolTraceStep{
			{Type: "assistant_tool_call", Source: "request", ToolName: "read", ToolCallID: "call-1", Arguments: large},
			{Type: "client_tool_result", Source: "request", ToolName: "read", ToolCallID: "call-1", Status: "failed", Output: large, Text: large},
		}}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
	}
	records, err := postgres.QueryRun(ctx, QueryFilters{SessionID: "session-a"})
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, len(records))
	for index, record := range records {
		ids[index] = record.ID
	}
	if !reflect.DeepEqual(ids, []string{"turn-1", "turn-2"}) {
		t.Fatalf("run records = %v, want the session's oldest first", ids)
	}
	record := records[0]
	if record.RequestBody != "" || record.ResponseBody != "" || record.Prompt != "" || record.ToolDefinitions != "" {
		t.Fatal("the run read returned captured bodies")
	}
	if record.SelectedModel == "" || record.Agent == nil || record.SessionID != "session-a" {
		t.Fatalf("the run read lost the metadata: %+v", record)
	}
	want := []ToolTraceStep{
		{Type: "assistant_tool_call", Source: "request", ToolName: "read", ToolCallID: "call-1"},
		{Type: "client_tool_result", Source: "request", ToolName: "read", ToolCallID: "call-1", Status: "failed"},
	}
	if record.ToolTrace == nil || !reflect.DeepEqual(record.ToolTrace.Steps, want) ||
		record.ToolTrace.Flow != "client" || !reflect.DeepEqual(record.ToolTrace.ToolNames, []string{"read"}) ||
		!reflect.DeepEqual(record.ToolTrace.OfferedTools, []string{"read", "bash"}) {
		t.Fatalf("tool trace = %+v, want the steps without their payloads and offered_tools preserved", record.ToolTrace)
	}

	// A plain API call belongs to no session: has_session leaves it out of the page and its count.
	plain := postgresMetadataFixture()
	plain.ID, plain.RequestID, plain.SessionID, plain.Timestamp = "plain", "plain", "", start.Add(time.Minute)
	if _, err = postgres.Add(ctx, plain); err != nil {
		t.Fatal(err)
	}
	page, err := postgres.QueryPage(ctx, QueryFilters{HasSession: true}, 10, 0, false)
	if err != nil || page.Total != 3 || len(page.Records) != 3 {
		t.Fatalf("sessions page total=%d records=%d err=%v, want the 3 records with a session", page.Total, len(page.Records), err)
	}
}

// A harness filter keeps the records of its harnesses, a record no harness
// sent as an API client, and a page counts every harness the other filters
// keep, in the snapshot its total comes from.
//
// StorageIntegration: postgres
func TestPostgresHarnessQueriesIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	start := time.Unix(1700000000, 0).UTC()
	records := []Record{
		{ID: "claude", Agent: &AgentIdentity{Harness: HarnessClaudeCode}},
		{ID: "codex", Agent: &AgentIdentity{Harness: HarnessCodex, ID: "subagent"}},
		{ID: "plain"},
		{ID: "unnamed-agent", Agent: &AgentIdentity{ID: "agent-hash"}},
		{ID: "codex-elsewhere", Agent: &AgentIdentity{Harness: HarnessCodex}, Recipe: "other"},
	}
	for index, record := range records {
		record.RequestID, record.Timestamp = record.ID, start.Add(time.Duration(index)*time.Second)
		if record.Recipe == "" {
			record.Recipe = "evaluation"
		}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
	}
	page, err := postgres.QueryPage(ctx, QueryFilters{Recipe: "evaluation", Harness: HarnessAPIClient + "," + HarnessCodex}, 10, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]string, len(page.Records))
	for index, record := range page.Records {
		ids[index] = record.ID
	}
	if page.Total != 3 || !reflect.DeepEqual(ids, []string{"unnamed-agent", "plain", "codex"}) {
		t.Fatalf("harness page total=%d records=%v", page.Total, ids)
	}
	want := map[string]int{HarnessClaudeCode: 1, HarnessCodex: 1, HarnessAPIClient: 2}
	if !reflect.DeepEqual(page.HarnessCounts, want) {
		t.Fatalf("harness counts = %v, want %v", page.HarnessCounts, want)
	}
	all, err := postgres.QueryPage(ctx, QueryFilters{}, 1, 0, false)
	if err != nil || all.Total != 5 || all.HarnessCounts[HarnessCodex] != 2 || len(all.Records) != 1 {
		t.Fatalf("unfiltered page=%+v err=%v", all, err)
	}
	scanned := 0
	if err = postgres.ScanMetadata(ctx, QueryFilters{Harness: HarnessClaudeCode}, func(record Record) error {
		if record.Agent == nil || record.Agent.Harness != HarnessClaudeCode {
			return fmt.Errorf("harness scan returned %s", record.RequestID)
		}
		scanned++
		return nil
	}); err != nil || scanned != 1 {
		t.Fatalf("harness scan count=%d err=%v", scanned, err)
	}
}

// The routing-memory scan fills every field the routing-memory views read as
// the metadata scan does, and SessionIDs lists the filtered sessions. The
// fallback outcome keeps only the labels the views read, and an older
// record's protocol comes from its tool trace's first step.
//
// StorageIntegration: postgres
func TestPostgresRoutingMemoryScanIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	start := time.Unix(1700000000, 0).UTC()
	// The metadata scan reads no outcome metadata, route diagnostics, tool
	// trace steps or previous response id, so those come from the records as
	// written.
	written := map[string]Record{}
	for index, session := range []string{"session-a", "session-a", "session-b", ""} {
		record := postgresMetadataFixture()
		record.ID = fmt.Sprintf("rm-%d", index)
		record.RequestID, record.SessionID, record.TurnIndex = record.ID, session, index
		record.Timestamp = start.Add(time.Duration(index) * time.Second)
		record.Agent, record.ReasoningEffort = &AgentIdentity{Harness: HarnessClaudeCode}, "high"
		record.SessionPolicy = map[string]interface{}{"utility": map[string]interface{}{"chosen": "keep", "margin": 0.3}}
		switch index {
		case 0:
			record.SessionPolicy["failover"] = map[string]interface{}{"moved": map[string]interface{}{"vendor": "anthropic", "from": "sonnet", "to": "gpt"}}
			record.Outcomes = []Outcome{{Source: OutcomeSourceFallback, Metadata: map[string]string{
				"initial_model": "sonnet", "fallback_model": "gpt", "final_status": "succeeded", "retry_same_model": "true",
				"execution_record": `{"attempts":[{"error":"upstream said no"}]}`, "billable_total_tokens": "12",
			}}}
		case 1:
			record.SelectionMethod, record.RequestKind, record.ClientProtocol = "hold_decision", RequestKindAuxiliary, ""
			record.RouteDiagnostics = &RouteDiagnostics{SessionAction: "hard_lock"}
			record.SessionPolicy = map[string]interface{}{"identity": map[string]interface{}{"source": "header"}}
			record.ToolTrace = &ToolTrace{Steps: []ToolTraceStep{{Type: "user_input", APIType: "openai.chat.v1", Text: "Fixture text."}}}
		case 2:
			record.SessionPolicy, record.PreviousResponseID, record.ParentRequestID = nil, "resp_1", "rm-0"
		}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
		written[record.ID] = record
	}
	filters := QueryFilters{HasSession: true}
	full := map[string]Record{}
	if err := postgres.ScanMetadata(ctx, filters, func(record Record) error {
		full[record.ID] = record
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	seen := 0
	if err := postgres.ScanRoutingMemory(ctx, filters, func(narrow Record) error {
		seen++
		want, ok := full[narrow.ID]
		if !ok {
			return fmt.Errorf("routing-memory scan visited %s, which the metadata scan didn't", narrow.ID)
		}
		// The narrow scan keeps the utility and failover traces, undecoded,
		// and an empty session policy for a document without either.
		var policy map[string]interface{}
		if narrow.SessionPolicy != nil {
			policy = map[string]interface{}{}
		}
		for key, value := range narrow.SessionPolicy {
			var decoded any
			if raw, isRaw := value.(json.RawMessage); !isRaw || json.Unmarshal(raw, &decoded) != nil {
				return fmt.Errorf("record %s: session policy %s %#v, want raw JSON", narrow.ID, key, value)
			}
			policy[key] = decoded
		}
		var wantPolicy map[string]interface{}
		if want.SessionPolicy != nil {
			wantPolicy = map[string]interface{}{}
			for _, key := range []string{"utility", "failover"} {
				if value, ok := want.SessionPolicy[key]; ok {
					wantPolicy[key] = value
				}
			}
		}
		var fallback, wantFallback map[string]string
		if len(narrow.Outcomes) == 1 && narrow.Outcomes[0].Source == OutcomeSourceFallback {
			fallback = narrow.Outcomes[0].Metadata
		}
		for _, outcome := range written[narrow.ID].Outcomes {
			if outcome.Source == OutcomeSourceFallback {
				wantFallback = map[string]string{}
				for _, key := range RoutingMemoryFallbackKeys {
					if value := outcome.Metadata[key]; value != "" {
						wantFallback[key] = value
					}
				}
			}
		}
		action, wantAction := "", ""
		if narrow.RouteDiagnostics != nil {
			action = narrow.RouteDiagnostics.SessionAction
		}
		if diagnostics := written[narrow.ID].RouteDiagnostics; diagnostics != nil {
			wantAction = diagnostics.SessionAction
		}
		wantProtocol := want.ClientProtocol
		if trace := written[narrow.ID].ToolTrace; wantProtocol == "" && trace != nil && len(trace.Steps) > 0 {
			wantProtocol = trace.Steps[0].APIType
		}
		got := []any{
			narrow.SessionID, narrow.TurnIndex, narrow.Timestamp, narrow.Recipe, narrow.Decision, narrow.SelectedModel,
			narrow.PromptTokens, narrow.CachedPromptTokens, narrow.CacheWriteTokens, narrow.CompletionTokens, narrow.ActualCost,
			policy, narrow.Agent, narrow.ReasoningEffort, narrow.RequestKind, narrow.SelectionMethod, action, fallback,
			narrow.ClientProtocol, narrow.PreviousResponseID, narrow.ParentRequestID, narrow.ToolTrace,
		}
		expected := []any{
			want.SessionID, want.TurnIndex, want.Timestamp, want.Recipe, want.Decision, want.SelectedModel,
			want.PromptTokens, want.CachedPromptTokens, want.CacheWriteTokens, want.CompletionTokens, want.ActualCost,
			wantPolicy, want.Agent, want.ReasoningEffort, want.RequestKind, want.SelectionMethod, wantAction, wantFallback,
			wantProtocol, written[narrow.ID].PreviousResponseID, want.ParentRequestID, (*ToolTrace)(nil),
		}
		if !reflect.DeepEqual(got, expected) {
			return fmt.Errorf("record %s: routing-memory fields %+v, want %+v", narrow.ID, got, expected)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if seen != 3 || len(full) != 3 {
		t.Fatalf("visited %d records (metadata scan %d), want the 3 with a session", seen, len(full))
	}
	ids, err := postgres.SessionIDs(ctx, filters)
	if err != nil {
		t.Fatal(err)
	}
	slices.Sort(ids)
	if !reflect.DeepEqual(ids, []string{"session-a", "session-b"}) {
		t.Fatalf("session ids = %v, want session-a and session-b", ids)
	}
}

// The runs list's scan reads a record as the metadata scan does without its
// provider cache or session policy, adds the lean tool trace, route
// diagnostics and outcomes projections, and both scans project the four guard
// booleans directly in SQL; AppendOutcome cleanly handles both SQL NULL and
// legacy 'null'::jsonb rows without prepending a phantom null element.
//
// StorageIntegration: postgres
func TestPostgresRunListIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	now := time.Now().UTC().Truncate(time.Second)
	for id, age := range map[string]time.Duration{"recent": 0, "old": 2 * time.Hour, "no-session": 0} {
		record := postgresMetadataFixture()
		record.ID, record.SelectedModel, record.Timestamp = id, "qwen", now.Add(-age)
		record.Prompt = "task of " + id
		record.Outcomes = nil
		if id == "recent" {
			record.ProviderCache = &ProviderCacheAccounting{State: "complete"}
			record.SessionPolicy = map[string]interface{}{"utility": map[string]interface{}{"chosen": "keep"}}
			record.PIIBlocked, record.PIIDetected, record.JailbreakDetected, record.HallucinationDetected = true, true, true, true
			record.ToolTrace = &ToolTrace{
				Flow: "client", ToolNames: []string{"read"}, OfferedTools: []string{"read", "bash"},
				Steps: []ToolTraceStep{
					{Type: "assistant_tool_call", Source: "request", ToolName: "read", ToolCallID: "call-1", Arguments: `{"path":"a.go"}`},
					{Type: "client_tool_result", Source: "request", ToolName: "read", ToolCallID: "call-1", Status: "failed", Output: "boom", Text: "boom"},
					{Type: "assistant_final_response", Source: "response", Text: "done"},
				},
			}
			record.RouteDiagnostics = &RouteDiagnostics{
				SessionAction: "switch", SessionReason: "complexity rose", DecisionReason: "matched",
				Looper: &LooperDiagnostics{
					Version: 1, Algorithm: "escalate",
					Attempts: []LooperAttempt{
						{Ordinal: 1, Stage: "primary", Model: "small", Status: "rejected"},
						{Ordinal: 2, Stage: "escalate", Model: "qwen", Status: "accepted", Selected: true},
					},
				},
				Annotations: map[string]interface{}{"bulky": "drop"},
			}
		}
		if id == "no-session" {
			record.SessionID = ""
		}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
	}

	// 1. Add and UpdateUsageCost must persist SQL NULL (never 'null'::jsonb) for nil optional JSONB columns,
	// and AppendOutcome after nil Add must not prepend a phantom null outcome.
	var addAllNull bool
	//nolint:gosec // tableName is validated by openPostgresReviewStore
	if err := postgres.db.QueryRowContext(ctx,
		`SELECT tool_trace IS NULL AND projection_trace IS NULL AND session_policy IS NULL AND
		        route_diagnostics IS NULL AND learning IS NULL AND outcomes IS NULL AND
		        provider_cache IS NULL AND review IS NULL AND cost_accounting IS NULL
		 FROM `+postgres.tableName+` WHERE id = $1`, "old").Scan(&addAllNull); err != nil || !addAllNull {
		t.Fatalf("Add wrote non-NULL optional JSONB column(s) for nil fields: allNull=%v err=%v", addAllNull, err)
	}
	var recentOutcomesNull bool
	//nolint:gosec // tableName is validated by openPostgresReviewStore
	if err := postgres.db.QueryRowContext(ctx, "SELECT outcomes IS NULL FROM "+postgres.tableName+" WHERE id = $1", "recent").Scan(&recentOutcomesNull); err != nil || !recentOutcomesNull {
		t.Fatalf("Add wrote non-NULL outcomes for nil slice: isNull=%v err=%v", recentOutcomesNull, err)
	}
	if err := postgres.UpdateUsageCost(ctx, "no-session", UsageCost{
		ProviderCache:  &ProviderCacheAccounting{State: "complete"},
		CostAccounting: &CostAccounting{PricingSource: PricingSourceConfigured},
	}); err != nil {
		t.Fatal(err)
	}
	if err := postgres.UpdateUsageCost(ctx, "no-session", UsageCost{}); err != nil {
		t.Fatal(err)
	}
	var usageNull bool
	//nolint:gosec // tableName is validated by openPostgresReviewStore
	if err := postgres.db.QueryRowContext(ctx,
		"SELECT provider_cache IS NULL AND cost_accounting IS NULL FROM "+postgres.tableName+" WHERE id = $1",
		"no-session").Scan(&usageNull); err != nil || !usageNull {
		t.Fatalf("UpdateUsageCost(empty) wrote non-NULL provider_cache/cost_accounting: isNull=%v err=%v", usageNull, err)
	}
	primaryOutcome := Outcome{
		Source: "primary_response", Target: "model", Verdict: "completed",
		Metadata: map[string]string{"stop_reason": "end_turn", "execution_record": `{"bulky":true}`},
	}
	if err := postgres.AppendOutcome(ctx, "recent", primaryOutcome); err != nil {
		t.Fatal(err)
	}
	gotRecent, found, err := postgres.Get(ctx, "recent")
	if err != nil || !found {
		t.Fatalf("Get(recent) found=%v err=%v", found, err)
	}
	if len(gotRecent.Outcomes) != 1 || gotRecent.Outcomes[0].Source != "primary_response" ||
		gotRecent.Outcomes[0].Metadata["stop_reason"] != "end_turn" {
		t.Fatalf("AppendOutcome after nil Add produced %+v, want single outcome with no phantom null", gotRecent.Outcomes)
	}
	fallbackOutcome := Outcome{
		Source: OutcomeSourceFallback, Target: "request", TargetRef: "qwen", Verdict: "completed", Reason: "succeeded",
		Metadata: map[string]string{"attempts": "2", "execution_record": `{"attempts":[1,2]}`},
	}
	if err = postgres.AppendOutcome(ctx, "recent", fallbackOutcome); err != nil {
		t.Fatal(err)
	}

	// 2. A legacy row forced to outcomes = 'null'::jsonb must cleanly append without a phantom null.
	//nolint:gosec // tableName is validated by openPostgresReviewStore
	if _, err = postgres.db.ExecContext(ctx, "UPDATE "+postgres.tableName+" SET outcomes = 'null'::jsonb WHERE id = $1", "old"); err != nil {
		t.Fatal(err)
	}
	if err = postgres.AppendOutcome(ctx, "old", Outcome{Source: "agent", Target: "model", Verdict: "good_fit", Reason: "ok"}); err != nil {
		t.Fatal(err)
	}
	gotOld, found, err := postgres.Get(ctx, "old")
	if err != nil || !found {
		t.Fatalf("Get(old) found=%v err=%v", found, err)
	}
	if len(gotOld.Outcomes) != 1 || gotOld.Outcomes[0].Source != "agent" || gotOld.Outcomes[0].Verdict != "good_fit" {
		t.Fatalf("AppendOutcome on legacy 'null'::jsonb produced %+v, want single outcome with no phantom null", gotOld.Outcomes)
	}

	// 3. ScanRunList returns lean ToolTrace (with OfferedTools & stripped payloads), lean RouteDiagnostics,
	// lean Outcomes (with stop_reason/attempts and without execution_record), and the 4 guard booleans,
	// while keeping ProviderCache, SessionPolicy, and Prompt empty/nil.
	var ids []string
	err = postgres.ScanRunList(ctx, QueryFilters{HasSession: true, Since: now.Add(-90 * time.Minute)}, func(record Record) error {
		ids = append(ids, record.ID)
		if record.ProviderCache != nil || record.SessionPolicy != nil || record.Prompt != "" {
			return fmt.Errorf("record %s: the runs scan read the provider cache, session policy or prompt", record.ID)
		}
		if record.SelectedModel != "qwen" || record.SessionID != "metadata-session" || !record.Timestamp.Equal(now) {
			return fmt.Errorf("record %s: the runs scan left out what the list reads: %+v", record.ID, record)
		}
		if !record.PIIBlocked || !record.PIIDetected || !record.JailbreakDetected || !record.HallucinationDetected {
			return fmt.Errorf("record %s: the runs scan lost guard booleans: pii_blocked=%v pii_detected=%v jailbreak=%v hallucination=%v",
				record.ID, record.PIIBlocked, record.PIIDetected, record.JailbreakDetected, record.HallucinationDetected)
		}
		wantSteps := []ToolTraceStep{
			{Type: "assistant_tool_call", Source: "request", ToolName: "read", ToolCallID: "call-1"},
			{Type: "client_tool_result", Source: "request", ToolName: "read", ToolCallID: "call-1", Status: "failed"},
			{Type: "assistant_final_response", Source: "response"},
		}
		if record.ToolTrace == nil || !reflect.DeepEqual(record.ToolTrace.OfferedTools, []string{"read", "bash"}) ||
			!reflect.DeepEqual(record.ToolTrace.Steps, wantSteps) {
			return fmt.Errorf("record %s: unexpected lean tool trace: %+v", record.ID, record.ToolTrace)
		}
		if record.RouteDiagnostics == nil || record.RouteDiagnostics.SessionAction != "switch" ||
			record.RouteDiagnostics.SessionReason != "complexity rose" || record.RouteDiagnostics.Looper == nil ||
			len(record.RouteDiagnostics.Looper.Attempts) != 2 || record.RouteDiagnostics.Annotations != nil {
			return fmt.Errorf("record %s: unexpected lean route diagnostics: %+v", record.ID, record.RouteDiagnostics)
		}
		if len(record.Outcomes) != 2 ||
			!reflect.DeepEqual(record.Outcomes[0].Metadata, map[string]string{"stop_reason": "end_turn"}) ||
			!reflect.DeepEqual(record.Outcomes[1].Metadata, map[string]string{"attempts": "2"}) {
			return fmt.Errorf("record %s: unexpected lean outcomes: %+v", record.ID, record.Outcomes)
		}
		return nil
	})
	if err != nil || !reflect.DeepEqual(ids, []string{"recent"}) {
		t.Fatalf("runs scan = %v, %v; want the window's record with a session", ids, err)
	}

	// 4. ScanMetadata returns the 4 guard booleans while leaving ToolTrace, RouteDiagnostics, and Outcomes nil,
	// and defensively yields false when safety_evidence is 'null'::jsonb or hallucination_detected is NULL.
	//nolint:gosec // tableName is validated by openPostgresReviewStore
	if _, err = postgres.db.ExecContext(ctx, "UPDATE "+postgres.tableName+" SET safety_evidence = 'null'::jsonb, hallucination_detected = NULL WHERE id = $1", "no-session"); err != nil {
		t.Fatal(err)
	}
	metaSeen := map[string]Record{}
	if err = postgres.ScanMetadata(ctx, QueryFilters{Since: now.Add(-90 * time.Minute)}, func(record Record) error {
		if record.ToolTrace != nil || record.RouteDiagnostics != nil || record.Outcomes != nil {
			return fmt.Errorf("record %s: metadata scan must leave tool_trace, route_diagnostics, and outcomes nil", record.ID)
		}
		metaSeen[record.ID] = record
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	recentMeta, ok := metaSeen["recent"]
	if !ok || !recentMeta.PIIBlocked || !recentMeta.PIIDetected || !recentMeta.JailbreakDetected || !recentMeta.HallucinationDetected {
		t.Fatalf("metadata scan recent guard booleans = %+v (found=%v), want all true", recentMeta, ok)
	}
	if recentMeta.ProviderCache == nil || recentMeta.SessionPolicy == nil {
		t.Fatalf("metadata scan lost provider_cache or session_policy: %+v", recentMeta)
	}
	nullSafetyMeta, ok := metaSeen["no-session"]
	if !ok || nullSafetyMeta.PIIBlocked || nullSafetyMeta.PIIDetected || nullSafetyMeta.JailbreakDetected || nullSafetyMeta.HallucinationDetected {
		t.Fatalf("metadata scan on 'null'::jsonb safety_evidence = %+v (found=%v), want all false", nullSafetyMeta, ok)
	}

	prompts, err := postgres.RecordPrompts(ctx, []string{"recent", "old", "missing"})
	if err != nil || !reflect.DeepEqual(prompts, map[string]string{"recent": "task of recent", "old": "task of old"}) {
		t.Fatalf("prompts = %v, %v", prompts, err)
	}
	if prompts, err = postgres.RecordPrompts(ctx, nil); err != nil || len(prompts) != 0 {
		t.Fatalf("no ids read %v, %v", prompts, err)
	}

	// 5. ScanRunList and ScanMetadata tolerate SQL NULL, 'null'::jsonb, '[]'::jsonb, '{}'::jsonb,
	// legacy '[null, {...}]'::jsonb outcomes, and non-boolean safety_evidence values without cast errors.
	edgeCases := []struct {
		id         string
		sqlUpdate  string
		wantLength int
	}{
		{"edge-sql-null", "tool_trace = NULL, route_diagnostics = NULL, outcomes = NULL, safety_evidence = NULL, hallucination_detected = NULL", 0},
		{"edge-json-null", "tool_trace = 'null'::jsonb, route_diagnostics = 'null'::jsonb, outcomes = 'null'::jsonb, safety_evidence = 'null'::jsonb", 0},
		{"edge-empty-array", "outcomes = '[]'::jsonb, safety_evidence = '{}'::jsonb", 0},
		{"edge-object-outcomes", `outcomes = '{}'::jsonb, safety_evidence = '{"pii_blocked":"true","pii_detected":"","jailbreak_detected":2}'::jsonb`, 0},
		{"edge-corrupt-outcomes", `outcomes = '[null, {"source":"agent","target":"model","verdict":"good_fit","reason":"ok","metadata":{"stop_reason":"end_turn","execution_record":"drop"}}]'::jsonb, safety_evidence = '{"pii_blocked":{},"pii_detected":[],"jailbreak_detected":"unknown"}'::jsonb`, 1},
	}
	for _, tc := range edgeCases {
		if _, err = postgres.Add(ctx, Record{ID: tc.id, RequestID: tc.id, SessionID: "edge-session", SelectedModel: "qwen", Timestamp: now}); err != nil {
			t.Fatal(err)
		}
		//nolint:gosec // tableName is validated by openPostgresReviewStore and sqlUpdate is a test literal
		if _, err = postgres.db.ExecContext(ctx, "UPDATE "+postgres.tableName+" SET "+tc.sqlUpdate+" WHERE id = $1", tc.id); err != nil {
			t.Fatalf("%s update: %v", tc.id, err)
		}
	}
	edgeRunSeen := map[string]Record{}
	if err = postgres.ScanRunList(ctx, QueryFilters{SessionID: "edge-session"}, func(record Record) error {
		edgeRunSeen[record.ID] = record
		return nil
	}); err != nil {
		t.Fatalf("ScanRunList on edge JSONB states failed: %v", err)
	}
	edgeMetaSeen := map[string]Record{}
	if err = postgres.ScanMetadata(ctx, QueryFilters{SessionID: "edge-session"}, func(record Record) error {
		edgeMetaSeen[record.ID] = record
		return nil
	}); err != nil {
		t.Fatalf("ScanMetadata on edge JSONB states failed: %v", err)
	}
	for _, tc := range edgeCases {
		runRec, ok := edgeRunSeen[tc.id]
		if !ok {
			t.Fatalf("ScanRunList missed edge record %s", tc.id)
		}
		if runRec.ToolTrace != nil || runRec.RouteDiagnostics != nil ||
			runRec.PIIBlocked || runRec.PIIDetected || runRec.JailbreakDetected || runRec.HallucinationDetected {
			t.Fatalf("ScanRunList %s = %+v, want nil trace/diagnostics and false guard booleans", tc.id, runRec)
		}
		if len(runRec.Outcomes) != tc.wantLength {
			t.Fatalf("ScanRunList %s outcomes = %+v, want len %d", tc.id, runRec.Outcomes, tc.wantLength)
		}
		if tc.wantLength == 1 && (runRec.Outcomes[0].Source != "agent" || !reflect.DeepEqual(runRec.Outcomes[0].Metadata, map[string]string{"stop_reason": "end_turn"})) {
			t.Fatalf("ScanRunList %s corrupt outcome cleanup = %+v", tc.id, runRec.Outcomes[0])
		}
		metaRec, ok := edgeMetaSeen[tc.id]
		if !ok || metaRec.ToolTrace != nil || metaRec.RouteDiagnostics != nil || metaRec.Outcomes != nil ||
			metaRec.PIIBlocked || metaRec.PIIDetected || metaRec.JailbreakDetected || metaRec.HallucinationDetected {
			t.Fatalf("ScanMetadata %s = %+v (found=%v), want nil lean fields and false guard booleans", tc.id, metaRec, ok)
		}
	}
}

// A list page keeps of each trace's steps the tool calls the response asked
// for, by type, source and name, as routerreplay.ListSummaryRecord does: the
// call that spawned a subagent keeps its spawn, a later call whose history
// repeats it doesn't.
//
// StorageIntegration: postgres
func TestPostgresListPageKeepsTheToolCallsTheResponseAskedForIntegration(t *testing.T) {
	postgres := openPostgresReviewStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	start := time.Now().UTC().Add(-time.Hour)
	spawn := ToolTraceStep{Type: "assistant_tool_call", ToolName: "Agent", ToolCallID: "call-1", Arguments: `{"prompt":"x"}`}
	asked, spawning := spawn, spawn
	asked.Source, spawning.Source = "request", "response"
	result := ToolTraceStep{Type: "client_tool_result", Source: "request", ToolName: "Agent", ToolCallID: "call-1", Output: "done"}
	read := ToolTraceStep{Type: "assistant_tool_call", Source: "response", ToolName: "Read", ToolCallID: "call-2"}
	for index, steps := range [][]ToolTraceStep{{spawning}, {asked, result, read}, {asked, result}} {
		record := postgresMetadataFixture()
		record.ID, record.SessionID, record.Timestamp = fmt.Sprintf("summary-%d", index), "summary", start.Add(time.Duration(index)*time.Second)
		record.ToolTrace = &ToolTrace{Flow: "client", Steps: steps}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
	}
	page, err := postgres.QueryPage(ctx, QueryFilters{SessionID: "summary"}, 10, 0, false)
	if err != nil || len(page.Records) != 3 {
		t.Fatalf("page = %+v, %v", page, err)
	}
	want := map[string][]ToolTraceStep{
		"summary-0": {{Type: "assistant_tool_call", Source: "response", ToolName: "Agent"}},
		"summary-1": {{Type: "assistant_tool_call", Source: "response", ToolName: "Read"}},
		"summary-2": nil,
	}
	for _, record := range page.Records {
		if record.ToolTrace == nil || !reflect.DeepEqual(record.ToolTrace.Steps, want[record.ID]) {
			t.Fatalf("%s: summary trace %+v, want steps %+v", record.ID, record.ToolTrace, want[record.ID])
		}
	}
}
