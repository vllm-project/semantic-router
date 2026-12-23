package extproc

import (
	"context"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// withSessionPolicy turns on the session policy, which keeps each agent
// session's routing memory.
func withSessionPolicy(cfg string) string {
	return strings.Replace(cfg, "protection: {enabled: true, scope: session}",
		"protection: {enabled: true, scope: session, session_policy: {enabled: true}}", 1)
}

// An instruction's record times its stages. The routing stages ran before the
// record was written, in order: the memory load, the signals, the decision,
// the selection, and the session policy, which observe mode scores after it.
// The upstream call starts at the dispatch, after the record, and its first
// byte comes before the memory update. The session's next instruction finds
// the memory.
func TestReplayTimesTheStagesOfARequest(t *testing.T) {
	h := newServedModelHarness(t, withSessionPolicy)
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: t.Name()}
	body := `{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":"PLAINMSG plan the cache"}]}`
	first := h.send(t, "/v1/messages", body, session)
	require.Equal(t, http.StatusOK, first.status)
	timings := first.record.RouteDiagnostics.StageTimings
	require.NotNil(t, timings)

	routed := []*routerreplay.StageTiming{timings.MemoryLoad, timings.Signals, timings.Decision, timings.Selection, timings.SessionPolicy}
	for i, stage := range routed {
		require.NotNil(t, stage, "routing stage %d", i)
		require.GreaterOrEqual(t, stage.DurationMS, 0.0)
		require.LessOrEqual(t, stage.StartMS+stage.DurationMS, 0.0, "routing stage %d ends before the record's timestamp", i)
		if i > 0 {
			require.LessOrEqual(t, routed[i-1].StartMS, stage.StartMS, "routing stage %d starts after stage %d", i, i-1)
		}
	}
	require.Less(t, timings.MemoryLoad.StartMS, 0.0)
	require.Equal(t, routerreplay.MemoryLoadMiss, timings.MemoryLoad.Outcome)

	upstream := timings.Upstream
	require.NotNil(t, upstream)
	require.GreaterOrEqual(t, upstream.StartMS, 0.0, "the request is dispatched after its record is written")
	require.NotNil(t, upstream.FirstByteMS)
	require.GreaterOrEqual(t, *upstream.FirstByteMS, upstream.StartMS)
	require.GreaterOrEqual(t, upstream.StartMS+upstream.DurationMS, *upstream.FirstByteMS)
	require.Nil(t, upstream.FirstTokenMS, "a buffered answer has no first token")
	require.NotNil(t, timings.MemoryUpdate)
	require.Equal(t, routerreplay.MemoryUpdateStored, timings.MemoryUpdate.Outcome)
	require.GreaterOrEqual(t, timings.MemoryUpdate.StartMS, *upstream.FirstByteMS)

	next := h.send(t, "/v1/messages",
		`{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":"PLAINMSG plan the cache"},`+
			`{"role":"assistant","content":"Here is the plan."},{"role":"user","content":"PLAINMSG add the tests"}]}`, session)
	require.Equal(t, routerreplay.MemoryLoadHit, next.record.RouteDiagnostics.StageTimings.MemoryLoad.Outcome)
}

// A streamed answer's upstream call records its first token, after its
// first byte.
func TestReplayTimesAStreamsFirstToken(t *testing.T) {
	h := newServedModelHarness(t, func(cfg string) string {
		return strings.Replace(cfg, "modelRefs: [{model: plain-msg}]", "modelRefs: [{model: stream-model}]", 1)
	})
	streamed := h.send(t, "/v1/chat/completions", `{"model":"vllm-sr/auto","stream":true,"messages":[{"role":"user","content":"PLAINMSG stream it"}]}`)
	require.Equal(t, http.StatusOK, streamed.status)
	require.Equal(t, []string{"stream-model"}, streamed.called)
	upstream := streamed.record.RouteDiagnostics.StageTimings.Upstream
	require.NotNil(t, upstream)
	require.NotNil(t, upstream.FirstByteMS)
	require.NotNil(t, upstream.FirstTokenMS)
	require.NotNil(t, upstream.FirstEventMS)
	require.NotNil(t, upstream.FirstAnswerMS)
	require.GreaterOrEqual(t, *upstream.FirstAnswerMS, *upstream.FirstEventMS)
	require.Nil(t, upstream.FirstReasoningMS)
	require.GreaterOrEqual(t, *upstream.FirstTokenMS, *upstream.FirstByteMS)
	require.GreaterOrEqual(t, upstream.StartMS+upstream.DurationMS, *upstream.FirstTokenMS)
}

func TestCanceledBeforeFirstStreamPartKeepsServedLimits(t *testing.T) {
	ctx := &RequestContext{Headers: map[string]string{}, ProcessingStartTime: time.Now(), IsStreamingResponse: true}
	r := startAnsweredReplay(t, ctx)
	ctx.dispatchLimits = generationLimits([]byte(`{"max_tokens":100}`), llmprotocol.OpenAIChatV1)
	ctx.markDispatched()
	ctx.markFirstByte()
	_ = r.handleProcessReceiveError(ctx, context.Canceled)
	rec, ok := r.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Nil(t, rec.CompletionTokens)
	require.Nil(t, rec.ActualCost)
	require.NotNil(t, rec.CostAccounting)
	require.NotNil(t, rec.CostAccounting.Generation)
	require.EqualValues(t, 100, rec.CostAccounting.Generation.OutputLimit)
	require.Nil(t, rec.RouteDiagnostics.StageTimings.Upstream.FirstEventMS)
}

func TestCanceledReasoningKeepsLimitsAndMilestonesWithoutUsage(t *testing.T) {
	ctx := &RequestContext{
		Headers: map[string]string{}, ProcessingStartTime: time.Now(),
		IsStreamingResponse: true, SemanticStreamState: &semanticResponseStreamState{
			usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
			items: make(map[int]*semanticStreamItem),
		},
	}
	r := startAnsweredReplay(t, ctx)
	ctx.dispatchLimits = generationLimits([]byte(`{"max_tokens":100,"thinking_token_budget":40}`), llmprotocol.OpenAIChatV1)
	ctx.markDispatched()
	ctx.markFirstByte()
	observeProtocolStream(ctx, []llmprotocol.Event{{Type: llmprotocol.EventReasoningDelta, Delta: "thought"}}, nil)
	h := contentHold{quiet: time.Now().Add(-2 * holdKeepaliveInterval)}
	require.Equal(t, holdKeepalive, clientStreamBytes(h.pass(ctx, heldStreamPart([]byte("held")), nil, false), nil))
	_ = r.handleProcessReceiveError(ctx, context.Canceled)
	rec, ok := r.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, "client_canceled", rec.TerminalReason)
	require.Nil(t, rec.CompletionTokens)
	require.Nil(t, rec.ActualCost)
	require.NotNil(t, rec.CostAccounting)
	require.Equal(t, store.UnpricedNoUsage, rec.CostAccounting.UnpricedReason)
	g := rec.CostAccounting.Generation
	require.NotNil(t, g)
	require.EqualValues(t, 100, g.OutputLimit)
	require.Equal(t, 40, *g.ReasoningBudget)
	require.Nil(t, g.Truncated)
	require.Nil(t, g.NoAnswer)
	require.Nil(t, g.ReasoningBudgetReached)
	up := rec.RouteDiagnostics.StageTimings.Upstream
	require.NotNil(t, up.FirstReasoningMS)
	require.Nil(t, up.FirstAnswerMS)
	require.Nil(t, up.FirstToolItemMS)
	require.Nil(t, up.FirstLiveReleaseMS)
	require.Equal(t, 1, up.HoldKeepalives)
}

func TestReplayTimesToolDeltaReleaseAndCompletionSeparately(t *testing.T) {
	ctx := &RequestContext{ProcessingStartTime: time.Now(), SemanticStreamState: &semanticResponseStreamState{
		items: make(map[int]*semanticStreamItem),
	}}
	ctx.markDispatched()
	h := &contentHold{}
	observeProtocolStream(ctx, []llmprotocol.Event{{Type: llmprotocol.EventReasoningDelta, Delta: "reason"}}, nil)
	h.pass(ctx, heldStreamPart([]byte("held")), nil, false)
	require.Zero(t, ctx.stages.firstLiveRelease)
	observeProtocolStream(ctx, []llmprotocol.Event{{Type: llmprotocol.EventToolCallDelta, ToolCall: &llmprotocol.ToolCall{Name: "lookup"}}}, nil)
	require.Positive(t, ctx.stages.firstAnswer)
	require.Zero(t, ctx.stages.firstToolItem)
	part := h.pass(ctx, heldStreamPart([]byte("call")), nil, false)
	require.Equal(t, "heldcall", string(clientStreamBytes(part, nil)))
	require.GreaterOrEqual(t, ctx.stages.firstLiveRelease, ctx.stages.firstAnswer)
	observeProtocolStream(ctx, []llmprotocol.Event{{Type: llmprotocol.EventOutputItemCompleted}}, nil)
	require.GreaterOrEqual(t, ctx.stages.firstToolItem, ctx.stages.firstLiveRelease)
}

// Timing a stage, the dispatch and the first byte allocates nothing.
func TestTimingAStageAllocatesNothing(t *testing.T) {
	ctx := &RequestContext{ProcessingStartTime: time.Now()}
	started := time.Now()
	allocs := testing.AllocsPerRun(100, func() {
		ctx.timeStage(stageSignals, started, "")
		ctx.timeStage(stageMemoryLoad, started, routerreplay.MemoryLoadHit)
		ctx.markDispatched()
		ctx.markFirstByte()
	})
	require.Zero(t, allocs)
}

// An instruction names the recipe's question nothing reads as not needed; a
// tool turn that holds its instruction's decision skipped every question.
func TestReplayNamesTheQuestionsARequestSkipped(t *testing.T) {
	spare := strings.Replace(sessionQuestion(t, "feedback.yaml", "feedback"), "- name: feedback\n", "- name: spare\n", 1)
	document := strings.Replace(sessionMemoryConfig(t, "{enabled: true}"), "    decisions:\n", spare+"    decisions:\n", 1)
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(&scriptedSessionAnswers{script: [][2]string{{"new", "neutral"}}})
	router := &OpenAIRouter{Config: cfg, Classifier: classifier}

	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	instruction := routeAgentTurn(t, router, t.Name(), messages)
	require.Equal(t, map[string]string{"spare": classification.QuestionNotNeeded}, router.replaySkippedQuestions(instruction.ctx))

	messages = append(messages, agentToolCall("t1", "Read"), agentToolResult("t1", "the file"))
	toolTurn := routeAgentTurn(t, router, t.Name(), messages)
	require.NotNil(t, toolTurn.ctx.toolTurnHold, "the tool turn holds its instruction's decision")
	require.Equal(t, map[string]string{
		"continuity": classification.QuestionToolTurn, "feedback": classification.QuestionToolTurn, "spare": classification.QuestionNotNeeded,
	}, router.replaySkippedQuestions(toolTurn.ctx))
}
