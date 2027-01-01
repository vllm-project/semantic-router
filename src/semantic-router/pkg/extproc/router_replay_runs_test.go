package extproc

import (
	"context"
	"encoding/json"
	"sort"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/redaction"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

func replayRunStep(source, kind, toolCallID, status string) routerreplay.ToolTraceStep {
	return routerreplay.ToolTraceStep{Source: source, Type: kind, ToolCallID: toolCallID, Status: status}
}

// newReplayRunRouter holds one agent run: a main agent that calls a tool, a
// subagent it spawns, a subagent that one spawns, a Looper hop the first call
// made, and the main agent's answer after a failed tool on another model.
// Another session's call is not part of it.
func newReplayRunRouter(t *testing.T) (*OpenAIRouter, map[string]string) {
	t.Helper()
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(20, 0))
	recorder.SetCapturePolicy(true, true, 0)
	router := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}
	start := time.Date(2026, 11, 16, 9, 0, 0, 0, time.UTC)
	usd := "USD"
	cost := func(value float64) *float64 { return &value }
	tokens := func(value int) *int { return &value }
	ids := make(map[string]string)
	for _, record := range []routerreplay.RoutingRecord{
		{
			ID: "main-1", RequestID: "req-1", SessionID: "run-1", Timestamp: start, DurationMS: 1000,
			OriginalModel: "vllm-sr/auto", SelectedModel: "small", Decision: "code",
			Prompt: "<system-reminder>\nworkspace notes\n</system-reminder>\nfix the build",
			Agent:  &store.AgentIdentity{Harness: store.HarnessCodex}, LifecycleState: routerreplay.LifecycleCompleted,
			ResponseStatus: 200, PromptTokens: tokens(100), CompletionTokens: tokens(10), ActualCost: cost(0.002), Currency: &usd,
			Signals:   routerreplay.Signal{Keyword: []string{"build"}},
			ToolTrace: &routerreplay.ToolTrace{Steps: []routerreplay.ToolTraceStep{replayRunStep("response", replayToolStepAssistantToolCall, "call-1", "")}},
		},
		{
			ID: "hop-1", RequestID: "hop-req", ParentRequestID: "req-1", SessionID: "run-1", Timestamp: start.Add(-500 * time.Millisecond), DurationMS: 300,
			SelectedModel: "small", LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			CostAccounting: &store.CostAccounting{UnpricedReason: store.UnpricedCountedInParent},
		},
		{
			ID: "sub-1", RequestID: "req-2", SessionID: "run-1", Timestamp: start.Add(2 * time.Second), DurationMS: 500,
			OriginalModel: "vllm-sr/auto", SelectedModel: "small", LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			Agent:      &store.AgentIdentity{Harness: store.HarnessCodex, ID: "agenthash-a", Kind: "collab_spawn"},
			ActualCost: cost(0.001), Currency: &usd,
		},
		{
			ID: "sub-2", RequestID: "req-3", SessionID: "run-1", Timestamp: start.Add(3 * time.Second), DurationMS: 500,
			OriginalModel: "vllm-sr/auto", SelectedModel: "small", LifecycleState: routerreplay.LifecycleFailed, ResponseStatus: 502,
			Agent: &store.AgentIdentity{Harness: store.HarnessCodex, ID: "agenthash-b", ParentID: "agenthash-a", Kind: "collab_spawn"},
		},
		{
			ID: "main-2", RequestID: "req-4", SessionID: "run-1", Timestamp: start.Add(5 * time.Second), DurationMS: 2000,
			OriginalModel: "vllm-sr/auto", SelectedModel: "large", LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			Agent:            &store.AgentIdentity{Harness: store.HarnessCodex},
			RouteDiagnostics: &routerreplay.RouteDiagnostics{SessionAction: "switch", SessionReason: "complexity rose"},
			ActualCost:       cost(0.01), Currency: &usd,
			ToolTrace: &routerreplay.ToolTrace{Steps: []routerreplay.ToolTraceStep{
				replayRunStep("request", replayToolStepAssistantToolCall, "call-1", ""),
				replayRunStep("request", replayToolStepClientToolResult, "call-1", "failed"),
				replayRunStep("response", replayToolStepAssistantFinalResponse, "", ""),
			}},
			Outcomes: []routerreplay.Outcome{
				{Source: primaryResponseOutcomeSource, Target: "model", Verdict: "completed"},
				{Source: "agent", Target: "model", Verdict: "good_fit", Reason: "tests pass"},
			},
		},
		{ID: "other", SessionID: "run-2", Timestamp: start.Add(time.Second), SelectedModel: "small", LifecycleState: routerreplay.LifecycleCompleted},
	} {
		id, err := router.ReplayRecorder.AddRecord(record)
		require.NoError(t, err)
		ids[record.ID] = id
	}
	return router, ids
}

// The run read returns one session as a tree: its agents, each naming the
// agent that spawned it, and its calls in time order with the Looper hop
// under the call that made it, the model switch, the failures, the final
// answer and the outcome the agent reported.
func TestReplayRunReturnsTheAgentTree(t *testing.T) {
	router, ids := newReplayRunRouter(t)
	var run routerreplay.RunResponse
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/replays/run?session_id=run-1", &run))

	summary := run.Run
	require.Equal(t, "run-1", summary.SessionID)
	require.Equal(t, store.HarnessCodex, summary.Harness)
	require.Equal(t, "fix the build", summary.Prompt)
	require.Equal(t, 4, summary.Calls)
	// The Looper hop started half a second before the record of its call.
	require.Equal(t, int64(7500), summary.DurationMS)
	agents := make([][4]string, 0, len(summary.Agents))
	for _, agent := range summary.Agents {
		agents = append(agents, [4]string{agent.Label, agent.Parent, agent.Kind, agent.SpawnedAfterRecordID})
	}
	require.Equal(t, [][4]string{
		{"main", "", "", ""},
		{"subagent 1", "main", "collab_spawn", ids["main-1"]},
		{"subagent 2", "subagent 1", "collab_spawn", ids["sub-1"]},
	}, agents)

	lanes := make([]string, 0, len(run.Calls))
	for _, call := range run.Calls {
		lanes = append(lanes, call.Agent+"/"+call.Model)
	}
	require.Equal(t, []string{"main/small", "subagent 1/small", "subagent 2/small", "main/large"}, lanes)
	require.Len(t, run.Calls[0].Hops, 1)
	require.Equal(t, ids["hop-1"], run.Calls[0].Hops[0].RecordID)
	require.Equal(t, []string{"keyword:build"}, run.Calls[0].Signals)
	require.Equal(t, []string{routerreplay.RunMarkerSubagentStart, routerreplay.RunMarkerFailure}, run.Calls[2].Markers)
	last := run.Calls[3]
	require.Equal(t, "small", last.PreviousModel)
	require.Equal(t, []string{routerreplay.RunMarkerSwitch, routerreplay.RunMarkerToolLoop, routerreplay.RunMarkerToolFailure}, last.Markers)
	require.Equal(t, "complexity rose", last.Reason)
	require.True(t, last.FinalAnswer)
	require.Len(t, last.Outcomes, 1)

	require.Equal(t, routerreplay.RunOutcome{
		Status: routerreplay.RunStatusAnswered, FinalAnswerRecordID: ids["main-2"], ToolResults: 1, ToolFailures: 1,
		Reported: []routerreplay.RunOutcomeAt{{RecordID: ids["main-2"], Outcome: last.Outcomes[0]}},
	}, summary.Outcome)
	require.Equal(t, map[string]int{"failure": 1, "subagent_start": 2, "switch": 1, "tool_failure": 1, "tool_loop": 1}, summary.Events)
	require.Len(t, summary.Cost.ByCurrency, 1)
	require.InDelta(t, 0.013, summary.Cost.ByCurrency[0].Total, 1e-9)
	// The Looper call counts its hop, which answered it, and the failed call
	// counts no model.
	require.Equal(t, []routerreplay.AggregateValue{{Name: "small", Value: 2}, {Name: "large", Value: 1}}, summary.Models)

	var missing map[string]interface{}
	require.Equal(t, 404, replayAPIJSON(t, router, "/api/v1/observability/replays/run?session_id=nobody", &missing))
	require.Equal(t, 400, replayAPIJSON(t, router, "/api/v1/observability/replays/run", &missing))
}

// replayRunsEver lists the runs of fixtures older than the default window.
const replayRunsEver = routerReplayRunsPath + "?since=3650d"

// The runs list holds one summary per session, latest activity first, and
// pages them.
func TestReplayRunsListsOneSummaryPerSession(t *testing.T) {
	router, _ := newReplayRunRouter(t)
	var runs routerreplay.RunListResponse
	require.Equal(t, 200, replayAPIJSON(t, router, replayRunsEver, &runs))
	require.Equal(t, 2, runs.Total)
	require.Equal(t, []string{"run-1", "run-2"}, []string{runs.Data[0].SessionID, runs.Data[1].SessionID})
	require.Equal(t, 4, runs.Data[0].Calls)
	require.Equal(t, "fix the build", runs.Data[0].Prompt)
	require.Equal(t, routerreplay.RunStatusAnswered, runs.Data[0].Outcome.Status)

	require.Equal(t, 200, replayAPIJSON(t, router, replayRunsEver+"&limit=1&offset=1", &runs))
	require.Equal(t, 1, runs.Count)
	require.False(t, runs.HasMore)
	require.Equal(t, "run-2", runs.Data[0].SessionID)
}

// Without replay.detail a run keeps its tree, labels, markers and counts,
// and loses what its records would: the prompt, the agent hashes, the
// protection reason and the reported outcome's text.
func TestReplayRunRedactsWhatItsRecordsWould(t *testing.T) {
	router, ids := newReplayRunRouter(t)
	for _, path := range []string{"/api/v1/observability/replays/run?session_id=run-1", replayRunsEver} {
		response := router.handleRouterReplayAPI(context.Background(), "GET", path).GetImmediateResponse()
		redacted, changed, err := redaction.RedactResponseBody(response.Body)
		require.NoError(t, err)
		require.True(t, changed, path)
		body := string(redacted)
		for _, private := range []string{"fix the build", "agenthash-a", "agenthash-b", "complexity rose", "tests pass"} {
			require.NotContains(t, body, private, path)
		}
		require.Contains(t, body, `"label":"subagent 2"`, path)
		require.Contains(t, body, `"parent":"subagent 1"`, path)
	}
	var record map[string]interface{}
	response := router.handleRouterReplayAPI(context.Background(), "GET", "/api/v1/observability/replays/"+ids["sub-2"]).GetImmediateResponse()
	require.NotNil(t, response)
	redacted, _, err := redaction.RedactResponseBody(response.Body)
	require.NoError(t, err)
	require.NoError(t, json.Unmarshal(redacted, &record))
	if agent, ok := record["agent"].(map[string]interface{}); ok {
		require.Empty(t, agent["id"])
		require.Empty(t, agent["parent_id"])
	}
}

// newNamedRunRouter holds a Claude Code run whose title request came before
// its first turn and that the user renamed later, and the lone thread Codex
// starts for a title.
func newNamedRunRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	recorder := routerreplay.NewRecorder(store.NewMemoryStore(20, 0))
	recorder.SetCapturePolicy(true, true, 0)
	router := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: recorder}
	start := time.Date(2026, 11, 16, 9, 0, 0, 0, time.UTC)
	claude := &store.AgentIdentity{Harness: store.HarnessClaudeCode}
	for _, record := range []routerreplay.RoutingRecord{
		{
			ID: "title", SessionID: "cc-run", Timestamp: start, RequestKind: store.RequestKindSessionTitle, Agent: claude,
			Prompt: "<session>\nfix average\n</session>", SessionName: "Average helper", SelectedModel: "small",
			LifecycleState: routerreplay.LifecycleCompleted,
		},
		{
			ID: "turn-1", SessionID: "cc-run", Timestamp: start.Add(50 * time.Millisecond), Agent: claude,
			Prompt: "fix average", SelectedModel: "large", LifecycleState: routerreplay.LifecycleCompleted,
		},
		{
			ID: "turn-2", SessionID: "cc-run", Timestamp: start.Add(time.Minute), Agent: claude,
			SessionName: "Renamed by the user", SelectedModel: "large", LifecycleState: routerreplay.LifecycleCompleted,
		},
		{
			ID: "codex-title", SessionID: "title-thread", Timestamp: start.Add(2 * time.Minute), RequestKind: store.RequestKindSessionTitle,
			Agent: &store.AgentIdentity{Harness: store.HarnessCodex}, SelectedModel: "large", LifecycleState: routerreplay.LifecycleCompleted,
		},
	} {
		_, err := router.ReplayRecorder.AddRecord(record)
		require.NoError(t, err)
	}
	return router
}

// A run takes the name its harness last gave the session and keeps the
// first turn's prompt as the task; the title request is not the task, and a
// session that only asked for a title is no agent run.
func TestReplayRunTakesTheSessionName(t *testing.T) {
	router := newNamedRunRouter(t)
	var run routerreplay.RunResponse
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/replays/run?session_id=cc-run", &run))
	require.Equal(t, "Renamed by the user", run.Run.Name)
	require.Equal(t, "fix average", run.Run.Prompt)
	require.Empty(t, run.Calls[1].Markers, "a side request's model is not the one the agent switched from")

	var runs routerreplay.RunListResponse
	require.Equal(t, 200, replayAPIJSON(t, router, replayRunsEver, &runs))
	require.Equal(t, 1, runs.Total)
	require.Equal(t, "cc-run", runs.Data[0].SessionID)
	require.Equal(t, "Renamed by the user", runs.Data[0].Name)
	require.Equal(t, "fix average", runs.Data[0].Prompt)

	for _, path := range []string{"/api/v1/observability/replays/run?session_id=cc-run", replayRunsEver} {
		response := router.handleRouterReplayAPI(context.Background(), "GET", path).GetImmediateResponse()
		redacted, _, err := redaction.RedactResponseBody(response.Body)
		require.NoError(t, err)
		require.NotContains(t, string(redacted), "Renamed by the user", path)
	}
}

// projectedPostgresParityStore mimics PostgresStore's ScanMetadata, ScanRunList,
// and QueryRun projections over a shared in-memory fixture store.
type projectedPostgresParityStore struct {
	*runListReaderStore
	metadataScans int
	runListScans  int
	runReads      int
}

func (s *projectedPostgresParityStore) QueryPage(context.Context, store.QueryFilters, int, int, bool) (store.RecordPage, error) {
	return store.RecordPage{}, nil
}

func (s *projectedPostgresParityStore) ScanFilterOptions(context.Context, func(store.Record) error) error {
	return nil
}

func (s *projectedPostgresParityStore) ScanMetadata(ctx context.Context, filters store.QueryFilters, visit func(store.Record) error) error {
	s.metadataScans++
	return s.scan(ctx, filters, false, visit)
}

func (s *projectedPostgresParityStore) ScanRunList(ctx context.Context, filters store.QueryFilters, visit func(store.Record) error) error {
	s.runListScans++
	return s.scan(ctx, filters, true, visit)
}

func (s *projectedPostgresParityStore) scan(ctx context.Context, filters store.QueryFilters, runList bool, visit func(store.Record) error) error {
	all, err := s.List(ctx)
	if err != nil {
		return err
	}
	for _, record := range all {
		if (!filters.Since.IsZero() && record.Timestamp.Before(filters.Since)) || (filters.HasSession && record.SessionID == "") {
			continue
		}
		if err := visit(projectPostgresMetadataRecord(record, runList)); err != nil {
			return err
		}
	}
	return nil
}

func (s *projectedPostgresParityStore) QueryRun(ctx context.Context, filters store.QueryFilters) ([]store.Record, error) {
	s.runReads++
	all, err := s.List(ctx)
	if err != nil {
		return nil, err
	}
	var records []store.Record
	for _, record := range all {
		if filters.SessionID != "" && record.SessionID != filters.SessionID {
			continue
		}
		record.RequestBody, record.ResponseBody, record.Prompt, record.ToolDefinitions = "", "", "", ""
		record.ProjectionTrace, record.Projections, record.ProjectionScores = nil, nil, nil
		record.SignalConfidences, record.SignalValues, record.SessionPolicy = nil, nil, nil
		record.Learning, record.HallucinationSpans, record.HallucinationSpanDetails, record.ProviderCache = nil, nil, nil, nil
		record.ToolTrace = projectPostgresRunToolTrace(record.ToolTrace)
		record.RouteDiagnostics = projectPostgresRunRouteDiagnostics(record.RouteDiagnostics)
		records = append(records, record)
	}
	sort.SliceStable(records, func(i, j int) bool {
		if records[i].Timestamp.Equal(records[j].Timestamp) {
			return records[i].ID < records[j].ID
		}
		return records[i].Timestamp.Before(records[j].Timestamp)
	})
	return records, nil
}

func projectPostgresRunToolTrace(src *store.ToolTrace) *store.ToolTrace {
	if src == nil {
		return nil
	}
	trace := &store.ToolTrace{
		Flow: src.Flow, Stage: src.Stage,
		ToolNames: append([]string(nil), src.ToolNames...), OfferedTools: append([]string(nil), src.OfferedTools...),
		StepsTruncated: src.StepsTruncated, DroppedStepCount: src.DroppedStepCount,
	}
	for _, step := range src.Steps {
		trace.Steps = append(trace.Steps, store.ToolTraceStep{
			Type: step.Type, Source: step.Source, ToolName: step.ToolName, ToolCallID: step.ToolCallID, Status: step.Status,
		})
	}
	return trace
}

func projectPostgresRunRouteDiagnostics(src *store.RouteDiagnostics) *store.RouteDiagnostics {
	if src == nil {
		return nil
	}
	return &store.RouteDiagnostics{
		Looper: src.Looper, SessionAction: src.SessionAction, SessionReason: src.SessionReason,
		HardLockReason: src.HardLockReason, DecisionReason: src.DecisionReason,
	}
}

// projectPostgresMetadataRecord mirrors postgresMetadataQuery/scanMetadata.
func projectPostgresMetadataRecord(src store.Record, runList bool) store.Record {
	projected := store.Record{
		ID: src.ID, RequestID: src.RequestID, Recipe: src.Recipe, Decision: src.Decision,
		OriginalModel: src.OriginalModel, SelectedModel: src.SelectedModel, SessionID: src.SessionID, TurnIndex: src.TurnIndex,
		FromCache: src.FromCache, Streaming: src.Streaming, LifecycleState: src.LifecycleState, Signals: src.Signals,
		PromptTokens: src.PromptTokens, CachedPromptTokens: src.CachedPromptTokens, CacheWriteTokens: src.CacheWriteTokens,
		CompletionTokens: src.CompletionTokens, TotalTokens: src.TotalTokens,
		ActualCost: src.ActualCost, BaselineCost: src.BaselineCost, CostSavings: src.CostSavings, Currency: src.Currency, BaselineModel: src.BaselineModel,
		Timestamp: src.Timestamp, DurationMS: src.DurationMS, RequestKind: src.RequestKind, TurnID: src.TurnID, ParentTurnID: src.ParentTurnID,
		CostAccounting: src.CostAccounting, ConfidenceScore: src.ConfidenceScore, ConfidenceScoreAvailable: src.ConfidenceScoreAvailable,
		SelectionMethod: src.SelectionMethod, CacheHitKind: src.CacheHitKind, CacheSource: src.CacheSource,
		CacheEntryAgeSeconds: src.CacheEntryAgeSeconds, CacheTTLSeconds: src.CacheTTLSeconds,
		Agent: src.Agent, ParentRequestID: src.ParentRequestID, SessionName: src.SessionName, SessionNameFromPrompt: src.SessionNameFromPrompt,
		ReasoningEffort: src.ReasoningEffort, ReasoningEffortSource: src.ReasoningEffortSource, LadderMove: src.LadderMove,
		ImageCount: src.ImageCount, HistoryImageCount: src.HistoryImageCount, RequestedModel: src.RequestedModel, ClientProtocol: src.ClientProtocol,
		ResponseStatus: src.ResponseStatus, TerminalReason: src.TerminalReason,
		PIIBlocked: src.PIIBlocked, PIIDetected: src.PIIDetected, JailbreakDetected: src.JailbreakDetected, HallucinationDetected: src.HallucinationDetected,
	}
	if !runList {
		projected.ProviderCache, projected.SessionPolicy = src.ProviderCache, src.SessionPolicy
		return projected
	}
	projected.ToolTrace = projectPostgresRunToolTrace(src.ToolTrace)
	projected.RouteDiagnostics = projectPostgresRunRouteDiagnostics(src.RouteDiagnostics)
	if len(src.Outcomes) > 0 {
		outcomes := make([]store.Outcome, 0, len(src.Outcomes))
		for _, outcome := range src.Outcomes {
			lean := store.Outcome{
				Timestamp: outcome.Timestamp, Source: outcome.Source, Target: outcome.Target, TargetRef: outcome.TargetRef,
				Verdict: outcome.Verdict, Reason: outcome.Reason, Score: outcome.Score, IdempotencyKey: outcome.IdempotencyKey,
			}
			for _, key := range []string{primaryResponseStopReason, "attempts"} {
				if val, ok := outcome.Metadata[key]; ok {
					if lean.Metadata == nil {
						lean.Metadata = map[string]string{}
					}
					lean.Metadata[key] = val
				}
			}
			outcomes = append(outcomes, lean)
		}
		projected.Outcomes = outcomes
	}
	return projected
}

// Cross-store parity: a store emitting Postgres ScanRunList, QueryRun, and
// ScanMetadata's lean projections matches MemoryStore on /replays/runs,
// /replays/run, and /replays/aggregate, including answered status, tool counts,
// reported outcomes, guard/fallback/escalation/tool markers, offered_tools,
// narrowed route_diagnostics, and refused_records vs unpriced_records accounting.
func TestReplayRunsAndAggregateMatchProjectedPostgresScan(t *testing.T) {
	start := time.Date(2026, 11, 16, 9, 0, 0, 0, time.UTC)
	usd := "USD"
	cost := func(value float64) *float64 { return &value }
	tokens := func(value int) *int { return &value }
	codex := &store.AgentIdentity{Harness: store.HarnessCodex}
	claude := &store.AgentIdentity{Harness: store.HarnessClaudeCode}

	records := []routerreplay.RoutingRecord{
		{
			ID: "tools-1", RequestID: "req-tools-1", SessionID: "run-tools", Timestamp: start, DurationMS: 400,
			Recipe: "balance", Decision: "code", OriginalModel: "vllm-sr/auto", SelectedModel: "small",
			Prompt: "fix the failing build", Agent: codex,
			LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			PromptTokens: tokens(120), CompletionTokens: tokens(30), TotalTokens: tokens(150),
			ActualCost: cost(0.002), Currency: &usd,
			ToolTrace: &routerreplay.ToolTrace{
				Flow: "client", ToolNames: []string{"read"}, OfferedTools: []string{"read", "bash"},
				Steps: []routerreplay.ToolTraceStep{
					{Source: "response", Type: replayToolStepAssistantToolCall, ToolName: "read", ToolCallID: "call-1"},
				},
			},
		},
		{
			ID: "tools-2", RequestID: "req-tools-2", SessionID: "run-tools", Timestamp: start.Add(2 * time.Second), DurationMS: 800,
			Recipe: "balance", Decision: "code", OriginalModel: "vllm-sr/auto", SelectedModel: "fallback-bad",
			Agent: codex, LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			HallucinationDetected: true,
			PromptTokens:          tokens(200), CompletionTokens: tokens(40), TotalTokens: tokens(240),
			ActualCost: cost(0.01), Currency: &usd,
			RouteDiagnostics: &routerreplay.RouteDiagnostics{
				SessionAction: "switch", SessionReason: "complexity rose",
				Looper: &routerreplay.LooperDiagnostics{
					Version: 1, Algorithm: config.DecisionAlgorithmEscalate, FinalAttemptOrdinal: 2,
					Attempts: []routerreplay.LooperAttempt{
						{Ordinal: 1, Stage: "primary", Model: "small", Status: "rejected"},
						{Ordinal: 2, Stage: "escalate", Model: "large", Status: "accepted", Selected: true, Reason: "low confidence"},
					},
				},
				Annotations: map[string]interface{}{"bulky": "stripped"},
			},
			ToolTrace: &routerreplay.ToolTrace{
				Flow: "client", ToolNames: []string{"read"}, OfferedTools: []string{"read", "bash"},
				Steps: []routerreplay.ToolTraceStep{
					{Source: "request", Type: replayToolStepAssistantToolCall, ToolName: "read", ToolCallID: "call-1"},
					{Source: "request", Type: replayToolStepClientToolResult, ToolName: "read", ToolCallID: "call-1", Status: "failed", Output: "exit 1", Text: "exit 1"},
					{Source: "response", Type: replayToolStepAssistantFinalResponse, Text: "all fixed"},
				},
			},
			Outcomes: []routerreplay.Outcome{
				{
					Source: fallbackOutcomeSource, Target: "request", TargetRef: "large", Verdict: "completed", Reason: "succeeded",
					Metadata: map[string]string{"attempts": "2", "execution_record": `{"attempts":[{"error":"502"}]}`},
				},
				{Source: "agent", Target: "model", Verdict: "good_fit", Reason: "tests pass", Score: 0.9},
			},
		},
		{
			ID: "guard-pii", RequestID: "req-guard-pii", SessionID: "run-no-trace", Timestamp: start.Add(5 * time.Second), DurationMS: 20,
			Recipe: "balance", Decision: "guard", OriginalModel: "vllm-sr/auto", SelectedModel: "",
			Prompt: "check my ssn", Agent: claude,
			LifecycleState: routerreplay.LifecycleFailed, ResponseStatus: 400,
			PIIEnabled: true, PIIDetected: true, PIIBlocked: true,
		},
		{
			ID: "guard-jb", RequestID: "req-guard-jb", SessionID: "run-no-trace", Timestamp: start.Add(6 * time.Second), DurationMS: 25,
			Recipe: "balance", Decision: "guard", OriginalModel: "vllm-sr/auto", SelectedModel: "small",
			SelectionMethod: "fast_response", Agent: claude,
			LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			JailbreakEnabled: true, JailbreakDetected: true,
		},
		{
			ID: "unpriced-call", RequestID: "req-unpriced", SessionID: "run-no-trace", Timestamp: start.Add(7 * time.Second), DurationMS: 100,
			Recipe: "balance", Decision: "chat", OriginalModel: "vllm-sr/auto", SelectedModel: "small",
			Agent: claude, LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
		},
		{
			ID: "no-trace-answer", RequestID: "req-no-trace-answer", SessionID: "run-no-trace", Timestamp: start.Add(8 * time.Second), DurationMS: 150,
			Recipe: "balance", Decision: "chat", OriginalModel: "vllm-sr/auto", SelectedModel: "large",
			Agent: claude, LifecycleState: routerreplay.LifecycleCompleted, ResponseStatus: 200,
			PromptTokens: tokens(80), CompletionTokens: tokens(20), TotalTokens: tokens(100),
			ActualCost: cost(0.005), Currency: &usd,
			Outcomes: []routerreplay.Outcome{
				{
					Source: primaryResponseOutcomeSource, Target: "model", Verdict: "completed",
					Metadata: map[string]string{primaryResponseStopReason: string(llmprotocol.StopEndTurn), "response_excerpt": "bulky excerpt"},
				},
			},
		},
	}

	memStore := store.NewMemoryStore(30, 0)
	memRecorder := routerreplay.NewRecorder(memStore)
	memRecorder.SetCapturePolicy(true, true, 0)
	memRouter := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: memRecorder}

	parityStore := &projectedPostgresParityStore{runListReaderStore: &runListReaderStore{MemoryStore: memStore}}
	parityRecorder := routerreplay.NewRecorder(parityStore)
	parityRecorder.SetCapturePolicy(true, true, 0)
	parityRouter := &OpenAIRouter{ReplayStoreShared: true, ReplayRecorder: parityRecorder}

	for _, record := range records {
		_, err := memRecorder.AddRecord(record)
		require.NoError(t, err)
	}

	var wantRuns, gotRuns routerreplay.RunListResponse
	require.Equal(t, 200, replayAPIJSON(t, memRouter, replayRunsEver, &wantRuns))
	require.Equal(t, 200, replayAPIJSON(t, parityRouter, replayRunsEver, &gotRuns))
	require.Positive(t, parityStore.runListScans)
	require.NotEmpty(t, parityStore.promptReads)
	wantRuns.RefreshedAt, gotRuns.RefreshedAt, wantRuns.Since, gotRuns.Since = "", "", "", ""
	roundRunTotals(wantRuns.Data)
	roundRunTotals(gotRuns.Data)
	require.Equal(t, wantRuns, gotRuns)

	bySession := map[string]routerreplay.RunSummary{}
	for _, run := range gotRuns.Data {
		bySession[run.SessionID] = run
	}
	toolsRun := bySession["run-tools"]
	require.Equal(t, routerreplay.RunStatusAnswered, toolsRun.Outcome.Status)
	require.Equal(t, 1, toolsRun.Outcome.ToolResults)
	require.Equal(t, 1, toolsRun.Outcome.ToolFailures)
	require.Len(t, toolsRun.Outcome.Reported, 1)
	require.Equal(t, []string{"read", "bash"}, toolsRun.Agents[0].OfferedTools)
	require.Equal(t, map[string]int{
		routerreplay.RunMarkerEscalation:  1,
		routerreplay.RunMarkerFallback:    1,
		routerreplay.RunMarkerGuard:       1,
		routerreplay.RunMarkerSwitch:      1,
		routerreplay.RunMarkerToolFailure: 1,
		routerreplay.RunMarkerToolLoop:    1,
	}, toolsRun.Events)

	noTraceRun := bySession["run-no-trace"]
	require.Equal(t, routerreplay.RunStatusAnswered, noTraceRun.Outcome.Status)
	require.Equal(t, 2, noTraceRun.Events[routerreplay.RunMarkerGuard])
	require.Equal(t, 2, noTraceRun.Events[routerreplay.RunMarkerBlock])

	for _, sessionID := range []string{"run-tools", "run-no-trace"} {
		var wantRun, gotRun routerreplay.RunResponse
		path := "/api/v1/observability/replays/run?session_id=" + sessionID
		require.Equal(t, 200, replayAPIJSON(t, memRouter, path, &wantRun), sessionID)
		require.Equal(t, 200, replayAPIJSON(t, parityRouter, path, &gotRun), sessionID)
		require.Equal(t, wantRun, gotRun, sessionID)
		if sessionID == "run-tools" {
			require.Equal(t, []string{"read", "bash"}, gotRun.Run.Agents[0].OfferedTools)
			require.Equal(t, "complexity rose; escalate: low confidence", gotRun.Calls[1].Reason)
			require.Len(t, gotRun.Calls[1].Outcomes, 1)
			require.Contains(t, gotRun.Calls[1].Markers, routerreplay.RunMarkerGuard)
		}
	}
	require.Equal(t, 2, parityStore.runReads)

	var wantAgg, gotAgg routerreplay.AggregateResponse
	require.Equal(t, 200, replayAPIJSON(t, memRouter, "/api/v1/observability/replays/aggregate", &wantAgg))
	require.Equal(t, 200, replayAPIJSON(t, parityRouter, "/api/v1/observability/replays/aggregate", &gotAgg))
	require.Positive(t, parityStore.metadataScans)
	require.Equal(t, wantAgg, gotAgg)
	require.Equal(t, 2, gotAgg.Summary.Coverage.RefusedRecords)
	require.Equal(t, 1, gotAgg.Summary.Coverage.UnpricedRecords)
}
