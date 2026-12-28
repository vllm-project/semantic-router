package store

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
)

// openPostgresRunStore opens a store on a table of its own, dropped when tb
// ends.
func openPostgresRunStore(tb testing.TB) *PostgresStore {
	tb.Helper()
	storagetest.Require(tb, "postgres")
	raw := os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")
	if raw == "" {
		storagetest.Unavailable(tb, "postgres", "set ROUTER_REPLAY_TEST_POSTGRES_CONFIG to run against PostgreSQL")
	}
	var cfg PostgresConfig
	if err := json.Unmarshal([]byte(raw), &cfg); err != nil {
		tb.Fatal("invalid PostgreSQL test config")
	}
	cfg.TableName = fmt.Sprintf("replay_run_%d", time.Now().UnixNano())
	postgres, err := NewPostgresStore(&cfg, 0, false)
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() {
		//nolint:gosec // generated table name is validated by NewPostgresStore
		if _, dropErr := postgres.db.Exec("DROP TABLE IF EXISTS " + cfg.TableName); dropErr != nil {
			tb.Error(dropErr)
		}
		_ = postgres.Close()
	})
	return postgres
}

// longRunTrace is the trace of a coding agent's call after turns earlier
// tool turns: each request repeats every earlier tool call and its result,
// then its response asks for one more tool.
func longRunTrace(turns int) *ToolTrace {
	trace := &ToolTrace{Flow: "client", ToolNames: []string{"bash"}}
	for turn := range turns {
		id := fmt.Sprintf("call-%d", turn)
		trace.Steps = append(trace.Steps,
			ToolTraceStep{Type: "assistant_tool_call", Source: "request", ToolName: "bash", ToolCallID: id, Arguments: `{"command":"go test ./..."}`},
			ToolTraceStep{Type: "client_tool_result", Source: "request", ToolName: "bash", ToolCallID: id, Status: "succeeded", Output: strings.Repeat("ok ", 40)})
	}
	trace.Steps = append(trace.Steps, ToolTraceStep{Type: "assistant_tool_call", Source: "response", ToolName: "bash", ToolCallID: fmt.Sprintf("call-%d", turns)})
	return trace
}

// seedLongRun writes one session of calls records: with tools, a coding
// agent's session whose traces grow with every call; without, a session whose
// records carry the session policy, learning and route diagnostics documents
// of a staging session (about 5, 3 and 2 KB each).
func seedLongRun(tb testing.TB, postgres *PostgresStore, calls int, tools bool) {
	tb.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	start := time.Now().UTC().Add(-time.Hour)
	utility := map[string]interface{}{}
	for index := range 60 {
		utility[fmt.Sprintf("candidate_%02d", index)] = map[string]interface{}{"score": 0.5, "cost": 0.01, "cached": true}
	}
	for index := range calls {
		record := postgresMetadataFixture()
		record.ID, record.RequestID = fmt.Sprintf("call-%05d", index), fmt.Sprintf("request-%05d", index)
		record.SessionID, record.SelectedModel, record.Timestamp = "long", "qwen", start.Add(time.Duration(index)*time.Second)
		record.Agent = &AgentIdentity{Harness: HarnessClaudeCode}
		if tools {
			record.ToolTrace = longRunTrace(index)
		} else {
			record.SessionPolicy = map[string]interface{}{"utility": utility}
			record.RouteDiagnostics = &RouteDiagnostics{SessionAction: "keep", DecisionReason: strings.Repeat("r", 2000)}
			record.Outcomes = []Outcome{{Source: "router", Target: "model", Verdict: "succeeded", Reason: strings.Repeat("o", 500)}}
		}
		if _, err := postgres.Add(ctx, record); err != nil {
			tb.Fatal(err)
		}
	}
	if !tools {
		//nolint:gosec // generated table name is validated by NewPostgresStore
		if _, err := postgres.db.ExecContext(ctx, "UPDATE "+postgres.tableName+` SET learning = jsonb_build_object('notes', repeat('l', 2800))`); err != nil {
			tb.Fatal(err)
		}
	}
}

// A long session's run read: 6,500 calls with a staging session's metadata
// documents, and 600 calls of a coding agent whose every request repeats the
// session's earlier tool turns. It needs the PostgreSQL the storage
// integration tests use.
func BenchmarkPostgresQueryRunLongSessionIntegration(b *testing.B) {
	for _, bench := range []struct {
		name  string
		calls int
		tools bool
	}{
		{"metadata documents, 6500 calls", 6500, false},
		{"growing tool history, 600 calls", 600, true},
	} {
		b.Run(bench.name, func(b *testing.B) {
			postgres := openPostgresRunStore(b)
			seedLongRun(b, postgres, bench.calls, bench.tools)
			b.ResetTimer()
			for range b.N {
				records, err := postgres.QueryRun(context.Background(), QueryFilters{SessionID: "long"})
				if err != nil || len(records) != bench.calls {
					b.Fatalf("run read %d records, %v", len(records), err)
				}
			}
		})
	}
}

// A run read keeps of each request's history only what the call adds: from
// its last group of assistant tool calls on, else from its last assistant
// turn on, else every step, and the response's steps.
//
// StorageIntegration: postgres
func TestPostgresQueryRunKeepsEachCallsNewStepsIntegration(t *testing.T) {
	postgres := openPostgresRunStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	step := func(id, source, kind string) ToolTraceStep {
		return ToolTraceStep{Type: kind, Source: source, ToolName: "bash", ToolCallID: id, Arguments: "{}", Output: "out"}
	}
	const asked, answered = "request", "response"
	const call, result, final, user = "assistant_tool_call", "client_tool_result", "assistant_final_response", "user_message"
	for _, tc := range []struct {
		name  string
		steps []ToolTraceStep
		kept  []string
	}{
		{"a coding agent's history", []ToolTraceStep{
			step("c0", asked, call), step("r0", asked, result), step("c1", asked, call), step("r1", asked, result),
			step("c2", asked, call), step("c3", asked, call), step("r2", asked, result), step("r3", asked, result),
			step("c4", answered, call),
		}, []string{"c2", "c3", "r2", "r3", "c4"}},
		{"an answer after the tools", []ToolTraceStep{
			step("u0", asked, user), step("c0", asked, call), step("r0", asked, result), step("f0", asked, final),
			step("u1", asked, user), step("f1", answered, final),
		}, []string{"c0", "r0", "f0", "u1", "f1"}},
		{"turns without tools", []ToolTraceStep{
			step("u0", asked, user), step("f0", asked, final), step("u1", asked, user), step("f1", asked, final),
			step("u2", asked, user), step("f2", answered, final),
		}, []string{"f1", "u2", "f2"}},
		{"results without a turn", []ToolTraceStep{step("r0", asked, result), step("r1", asked, result)}, []string{"r0", "r1"}},
	} {
		record := postgresMetadataFixture()
		record.ID, record.SessionID = tc.name, tc.name
		record.ToolTrace = &ToolTrace{Flow: "client", Steps: tc.steps}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
		records, err := postgres.QueryRun(ctx, QueryFilters{SessionID: tc.name})
		if err != nil || len(records) != 1 || records[0].ToolTrace == nil {
			t.Fatalf("%s: run read %v, %v", tc.name, records, err)
		}
		var kept []string
		for _, got := range records[0].ToolTrace.Steps {
			if got.Arguments != "" || got.Output != "" {
				t.Fatalf("%s: step %s kept its payload", tc.name, got.ToolCallID)
			}
			kept = append(kept, got.ToolCallID)
		}
		if strings.Join(kept, ",") != strings.Join(tc.kept, ",") {
			t.Fatalf("%s: kept steps %v, want %v", tc.name, kept, tc.kept)
		}
	}
}

// runNewSteps is what postgresRunToolTraceColumn keeps of a trace's steps,
// written in Go: the response's, and the request's from its last group of
// assistant tool calls on, else from its last assistant turn on, else every
// one.
func runNewSteps(steps []ToolTraceStep) []ToolTraceStep {
	isCall := func(step ToolTraceStep) bool { return step.Source == "request" && step.Type == "assistant_tool_call" }
	cut, lastCall, lastTurn := 0, -1, -1
	for index, step := range steps {
		if isCall(step) {
			lastCall = index
		}
		if step.Source == "request" && (step.Type == "assistant_tool_call" || step.Type == "assistant_final_response") {
			lastTurn = index
		}
	}
	switch {
	case lastCall >= 0:
		for cut = lastCall; cut > 0 && isCall(steps[cut-1]); cut-- {
		}
	case lastTurn >= 0:
		cut = lastTurn
	}
	var kept []ToolTraceStep
	for index, step := range steps {
		if step.Source != "request" || index >= cut {
			kept = append(kept, step)
		}
	}
	return kept
}

// The run projection keeps exactly the steps runNewSteps does, over random
// traces of every step kind and source.
//
// StorageIntegration: postgres
func TestPostgresQueryRunKeepsTheNewStepsOfRandomTracesIntegration(t *testing.T) {
	postgres := openPostgresRunStore(t)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	random := rand.New(rand.NewSource(8994))
	kinds := []string{"assistant_tool_call", "client_tool_result", "assistant_final_response", "user_message"}
	sources := []string{"request", "request", "request", "response", ""}
	start := time.Now().UTC().Add(-time.Hour)
	want := map[string][]string{}
	for trial := range 300 {
		var steps []ToolTraceStep
		for index := range random.Intn(20) {
			steps = append(steps, ToolTraceStep{
				Type: kinds[random.Intn(len(kinds))], Source: sources[random.Intn(len(sources))], ToolCallID: fmt.Sprintf("s%d", index),
			})
		}
		record := postgresMetadataFixture()
		record.ID, record.SessionID, record.Timestamp = fmt.Sprintf("trace-%03d", trial), "random", start.Add(time.Duration(trial)*time.Second)
		record.ToolTrace = &ToolTrace{Flow: "client", Steps: steps}
		if _, err := postgres.Add(ctx, record); err != nil {
			t.Fatal(err)
		}
		for _, step := range runNewSteps(steps) {
			want[record.ID] = append(want[record.ID], step.ToolCallID)
		}
	}
	records, err := postgres.QueryRun(ctx, QueryFilters{SessionID: "random"})
	if err != nil || len(records) != 300 {
		t.Fatalf("run read %d records, %v", len(records), err)
	}
	for _, record := range records {
		var got []string
		if record.ToolTrace != nil {
			for _, step := range record.ToolTrace.Steps {
				got = append(got, step.ToolCallID)
			}
		}
		if strings.Join(got, ",") != strings.Join(want[record.ID], ",") {
			t.Fatalf("%s: kept %v, want %v", record.ID, got, want[record.ID])
		}
	}
}
