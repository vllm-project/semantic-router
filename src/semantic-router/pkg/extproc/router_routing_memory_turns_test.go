package extproc

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// A session's view names its client's protocol, and each turn what failed
// over in it, the tool requests protection held, and why the policy scored
// no action: as its trace recorded it, the session's first instruction on an
// older trace, or what led a turn its first record has no trace for. A
// subagent's call and a title request run inside the main agent's turn.
func TestTheRoutingMemoryNamesFailoversHoldsAndUnscoredTurns(t *testing.T) {
	start := time.Now().Add(-10 * time.Minute).UTC()
	var records []routerreplay.RoutingRecord
	add := func(turn int, policy map[string]interface{}, edit func(*routerreplay.RoutingRecord)) {
		record := routerreplay.RoutingRecord{
			ID: fmt.Sprintf("r%d", len(records)), SessionID: "s", TurnIndex: turn, Timestamp: start.Add(time.Duration(len(records)) * time.Second),
			Recipe: "agent", Decision: "work", SelectedModel: "sonnet", SessionPolicy: policy,
		}
		if edit != nil {
			edit(&record)
		}
		records = append(records, record)
	}
	unscored := func(instr int, reason string) map[string]interface{} {
		return routingMemoryTraceMap(t, sessionpolicy.Trace{Version: 1, Mode: "observe", Instruction: instr, UnscoredReason: reason})
	}
	scored := routingMemoryTraceMap(t, sessionpolicy.Trace{
		Version: 1, Mode: "observe", Instruction: 2, Chosen: "keep", Actions: map[string]sessionpolicy.Terms{"keep": {U: 0.4}},
	})
	var failover map[string]interface{}
	require.NoError(t, json.Unmarshal([]byte(`{"moved":{"vendor":"anthropic","from":"sonnet","to":"gpt"},"reordered":true}`), &failover))
	scored["failover"] = failover

	add(0, unscored(1, sessionpolicy.UnscoredFirstInstruction), func(r *routerreplay.RoutingRecord) { r.ClientProtocol = string(llmprotocol.AnthropicMessagesV1) })
	add(0, map[string]interface{}{}, func(r *routerreplay.RoutingRecord) { r.SelectionMethod = selectionMethodHoldDecision })
	add(1, scored, func(r *routerreplay.RoutingRecord) {
		r.Outcomes = []routerreplay.Outcome{{Source: routerreplay.OutcomeSourceFallback, Metadata: map[string]string{
			"initial_model": "sonnet", "fallback_model": "gpt", "final_status": "succeeded", "retry_same_model": "true",
			"anchor_model": "sonnet", "anchor_effort": "high", "execution_record": `{"attempts":[]}`,
		}}}
	})
	add(2, unscored(3, sessionpolicy.UnscoredNoHeldStep), nil)
	add(3, unscored(4, ""), nil)
	add(4, map[string]interface{}{}, func(r *routerreplay.RoutingRecord) { r.SelectionMethod = selectionMethodHoldDecision })
	add(5, map[string]interface{}{}, func(r *routerreplay.RoutingRecord) { r.Agent = &store.AgentIdentity{ID: "0a1b2c3d"} })
	add(6, map[string]interface{}{}, func(r *routerreplay.RoutingRecord) { r.RequestKind = store.RequestKindSessionTitle })
	add(7, nil, nil)

	view := (&OpenAIRouter{}).buildRoutingMemoryView("s", records)
	require.Equal(t, string(llmprotocol.AnthropicMessagesV1), view.Summary.ClientProtocol)
	require.Len(t, view.Turns, 6)
	reasons := make([]string, len(view.Turns))
	held := make([]int, len(view.Turns))
	for index, turn := range view.Turns {
		reasons[index], held[index] = turn.UnscoredReason, turn.HeldRequests
		if index != 1 {
			require.Nil(t, turn.Failover, "turn %d", index+1)
		}
	}
	require.Equal(t, []string{
		sessionpolicy.UnscoredFirstInstruction, "", sessionpolicy.UnscoredNoHeldStep, "",
		routingMemoryUnscoredToolTurn, routingMemoryUnscoredPolicyOff,
	}, reasons)
	require.Equal(t, []int{1, 0, 0, 0, 1, 0}, held)
	require.Equal(t, 3, view.Turns[4].Requests, "the subagent's call and the title request count in the turn they ran in")
	require.Equal(t, &routerreplay.RoutingMemoryTurnFailover{
		Moved:            &routerreplay.RoutingMemoryFailoverMove{Vendor: "anthropic", From: "sonnet", To: "gpt"},
		FallbackRequests: 1, ServedBy: "gpt", RetriedSameModel: true,
		Anchor: &routerreplay.RoutingMemoryStep{Model: "sonnet", Effort: "high"},
	}, view.Turns[1].Failover)

	encoded, err := json.Marshal(view)
	require.NoError(t, err)
	require.NotContains(t, string(encoded), "attempts", "the view carries no execution record")
}

// A climb is one switch: a subagent's calls, a compaction, a title request
// and a Looper hop on other models run inside the main agent's turns, which
// alone are the session's turns, steps and switches.
func TestTheRoutingMemoryCountsOnlyTheMainAgentsTurns(t *testing.T) {
	start := time.Now().Add(-10 * time.Minute).UTC()
	var records []routerreplay.RoutingRecord
	add := func(turn int, model string, edit func(*routerreplay.RoutingRecord)) {
		record := routerreplay.RoutingRecord{
			ID: fmt.Sprintf("r%02d", len(records)), SessionID: "s", TurnIndex: turn, Timestamp: start.Add(time.Duration(len(records)) * time.Second),
			SelectedModel: model, Agent: &store.AgentIdentity{Harness: store.HarnessClaudeCode},
		}
		if edit != nil {
			edit(&record)
		}
		records = append(records, record)
	}
	subagent := func(r *routerreplay.RoutingRecord) {
		r.Agent = &store.AgentIdentity{Harness: store.HarnessClaudeCode, ID: "5f1e", RequestClass: config.AgentRequestClassSubagent}
	}
	add(0, "haiku", func(r *routerreplay.RoutingRecord) { r.RequestKind = store.RequestKindSessionTitle })
	add(1, "sonnet", nil)
	add(1, "sonnet", nil)
	add(0, "haiku", subagent)
	add(1, "haiku", subagent)
	add(1, "sonnet", nil)
	add(2, "haiku", func(r *routerreplay.RoutingRecord) { r.RequestKind = store.RequestKindCompaction })
	add(2, "haiku", func(r *routerreplay.RoutingRecord) {
		r.Agent = &store.AgentIdentity{Harness: store.HarnessClaudeCode, RequestClass: config.AgentRequestClassCompaction}
	})
	add(2, "opus", nil)
	add(2, "gpt", func(r *routerreplay.RoutingRecord) { r.ParentRequestID = "r08" })
	add(0, "haiku", subagent)
	add(2, "opus", nil)

	view := (&OpenAIRouter{}).buildRoutingMemoryView("s", records)
	steps := make([]string, 0, len(view.Turns))
	requests := make([]int, 0, len(view.Turns))
	for _, turn := range view.Turns {
		steps, requests = append(steps, turn.Step.Model), append(requests, turn.Requests)
	}
	require.Equal(t, []string{"sonnet", "opus"}, steps)
	require.Equal(t, []int{8, 4}, requests, "every call counts in the turn it ran in, the title request in the first")
	require.Equal(t, "r01", view.Turns[0].ReplayIDs[0], "a turn starts with its main agent's call")
	require.Equal(t, 1, view.Summary.Switches)
	require.Zero(t, view.Summary.Flaps)
	require.Equal(t, 2, view.Summary.Turns)
	require.Equal(t, 12, view.Summary.Requests)
}

// A window that holds no call of the main agent's turns, only a subagent's
// and a title request, still shows them, each with why no action was scored.
func TestTheRoutingMemoryShowsASessionWithoutMainTurns(t *testing.T) {
	start := time.Now().Add(-10 * time.Minute).UTC()
	records := []routerreplay.RoutingRecord{
		{ID: "sub", SessionID: "s", TurnIndex: 0, Timestamp: start, SelectedModel: "haiku", Agent: &store.AgentIdentity{ID: "0a1b2c3d"}},
		{ID: "title", SessionID: "s", TurnIndex: 1, Timestamp: start.Add(time.Second), SelectedModel: "haiku", RequestKind: store.RequestKindSessionTitle},
	}
	view := (&OpenAIRouter{}).buildRoutingMemoryView("s", records)
	require.Len(t, view.Turns, 2)
	require.Equal(t, routingMemoryUnscoredSubagent, view.Turns[0].UnscoredReason)
	require.Equal(t, routingMemoryUnscoredSideRequest, view.Turns[1].UnscoredReason)
}

// The serving Router records why the policy scored no action: the session's
// first instruction has no step to score from, and the next one, once the
// session holds a step, is scored and names no reason.
func TestThePolicyRecordsWhyItScoredNothing(t *testing.T) {
	router, _ := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"}, [2]string{"continues", "positive"})
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	first := answered(t, router, t.Name(), messages, 30000, 0)
	require.NotNil(t, first.ctx.routingMemory.trace)
	require.Equal(t, sessionpolicy.UnscoredFirstInstruction, first.ctx.routingMemory.trace.UnscoredReason)
	utility, ok := sessionPolicyMapForReplay(first.ctx)["utility"].(map[string]interface{})
	require.True(t, ok)
	require.Equal(t, sessionpolicy.UnscoredFirstInstruction, utility["unscored_reason"], "Replay's trace carries the reason")

	messages = append(messages, agentAssistantText("Here is the plan."), agentUserText("Now add the tests."))
	second := answered(t, router, t.Name(), messages, 32000, 29000)
	require.NotEmpty(t, second.ctx.routingMemory.trace.Actions)
	require.Empty(t, second.ctx.routingMemory.trace.UnscoredReason)
}

// A retry that answered on the routed model is no fallback, and a chain
// that failed served nothing.
func TestARetryOnTheRoutedModelIsNoFallback(t *testing.T) {
	record := func(metadata map[string]string) []routerreplay.RoutingRecord {
		return []routerreplay.RoutingRecord{{Outcomes: []routerreplay.Outcome{{Source: routerreplay.OutcomeSourceFallback, Metadata: metadata}}}}
	}
	retried := routingMemoryFailover(record(map[string]string{
		"initial_model": "sonnet", "fallback_model": "sonnet", "final_status": "succeeded", "retry_same_model": "true",
	}))
	require.Equal(t, &routerreplay.RoutingMemoryTurnFailover{RetriedSameModel: true}, retried)
	require.Nil(t, routingMemoryFailover(record(map[string]string{"initial_model": "sonnet", "fallback_model": "gpt", "final_status": "failed"})))
}

// A session recorded before the Router named the client's protocol takes the
// one its tool trace's first step names, else Responses when a request
// continues an earlier response; with neither, it has none.
func TestTheRoutingMemoryReadsAnOlderSessionsProtocol(t *testing.T) {
	traced := routerreplay.RoutingRecord{ToolTrace: &routerreplay.ToolTrace{Steps: []routerreplay.ToolTraceStep{{APIType: string(llmprotocol.OpenAIChatV1)}}}}
	chained := routerreplay.RoutingRecord{PreviousResponseID: "resp_1"}
	require.Equal(t, string(llmprotocol.OpenAIChatV1), routingMemoryClientProtocol([]routerreplay.RoutingRecord{chained, traced}))
	require.Equal(t, string(llmprotocol.OpenAIResponsesV1), routingMemoryClientProtocol([]routerreplay.RoutingRecord{{}, chained}))
	require.Empty(t, routingMemoryClientProtocol([]routerreplay.RoutingRecord{{}}))
}

// A Replay record names the protocol its client called with.
func TestAReplayRecordNamesItsClientsProtocol(t *testing.T) {
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		ctx := &RequestContext{SourceFormat: format, RequestID: "protocol", TraceContext: t.Context()}
		require.Equal(t, string(format), buildReplayRoutingRecord(ctx, "vllm-sr/auto", "worker", "route").ClientProtocol)
	}
}

// Each run names its session's ref in the routing-memory API, in the list
// and in the run.
func TestAReplayRunLinksItsRoutingMemory(t *testing.T) {
	router, _ := newDisplayRunRouter(t)
	var run routerreplay.RunResponse
	require.Equal(t, 200, replayAPIJSON(t, router, "/api/v1/observability/replays/run?session_id=cc-display", &run))
	require.Equal(t, routingMemorySessionRef("cc-display"), run.Run.RoutingMemoryRef)
	var runs routerreplay.RunListResponse
	require.Equal(t, 200, replayAPIJSON(t, router, replayRunsEver, &runs))
	require.NotEmpty(t, runs.Data)
	for _, summary := range runs.Data {
		require.Equal(t, routingMemorySessionRef(summary.SessionID), summary.RoutingMemoryRef)
	}
}

// A response-cache hit made no provider call: its turn costs nothing, reads
// and saves nothing from a provider's prompt cache and is no counterfactual
// regret, though it stays one of the turn's requests. The turn after it is
// priced as before.
func TestTheRoutingMemoryCountsNoSpendForAResponseCacheHit(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"sonnet": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 1, CachedInputPer1M: extprocFloat64Ptr(0.1), CompletionPer1M: 1000}},
	}}}}
	tokens := func(n int) *int { return &n }
	free, start := 0.0, time.Now().Add(-time.Minute).UTC()
	records := []routerreplay.RoutingRecord{
		{
			ID: "hit", SessionID: "s", TurnIndex: 0, Timestamp: start, Recipe: "agent", Decision: "work", SelectedModel: "sonnet",
			FromCache: true, ActualCost: &free, PromptTokens: tokens(1000), CachedPromptTokens: tokens(500), CompletionTokens: tokens(1000),
		},
		{
			ID: "paid", SessionID: "s", TurnIndex: 1, Timestamp: start.Add(time.Second), Recipe: "agent", Decision: "work", SelectedModel: "sonnet",
			PromptTokens: tokens(1000), CompletionTokens: tokens(1),
		},
	}

	view := router.buildRoutingMemoryView("s", records)

	require.Len(t, view.Turns, 2)
	hit := view.Turns[0]
	require.Zero(t, hit.Cost.Total)
	require.Zero(t, hit.Counterfactual.AlwaysKeep.Cost)
	require.Equal(t, 1, hit.Requests)
	require.InDelta(t, 0.002, view.Turns[1].Cost.Total, 1e-12)
	require.InDelta(t, 0.002, view.Summary.CostUSD.Actual, 1e-12)
	require.Zero(t, view.Summary.Cache.ReadTokens)
	require.Zero(t, view.Summary.Cache.SavingsUSD)
}
