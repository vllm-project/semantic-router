package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// conversationHold holds tool turns under scope conversation.
const conversationHold = "{enabled: true, scope: conversation, hold_decision_on_tool_turns: true}"

// harnessClient is how an agent's Chat Completions calls name it: the
// headers that come with them, the system prompt they open with, and any
// other members of their body.
type harnessClient struct {
	headers map[string]string
	system  string
	body    map[string]any
}

var (
	openCodeClient = harnessClient{
		headers: map[string]string{"user-agent": "opencode/1.18.10 ai-sdk/provider-utils/3.0.20", "x-session-id": "ses_compacted", "x-vsr-session-id": "ses_compacted"},
		system:  "You are opencode, an interactive CLI tool that helps users with software engineering tasks.",
	}
	openClawClient = harnessClient{
		headers: map[string]string{"user-agent": "openai/js 6.10.0", "x-vsr-session-id": "openclaw-harness-compacted"},
		system:  "<!-- openclaw:attempt:STABLE -->\nYou are a personal assistant running inside OpenClaw.",
	}
	claudeCodeClient = harnessClient{
		headers: map[string]string{"x-claude-code-session-id": "cc-compacted", "x-vsr-session-id": "cc-compacted"},
		system:  "You are Claude Code, Anthropic's official CLI for Claude.",
	}
)

// routeHarnessTurn routes a harness's Chat Completions call as live routing
// does, then commits the session decision as a dispatched request does.
func routeHarnessTurn(t *testing.T, router *OpenAIRouter, client harnessClient, messages []map[string]any) agentTurn {
	t.Helper()
	all := append([]map[string]any{{"role": "system", "content": client.system}}, messages...)
	payload := map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": all}
	for name, value := range client.body {
		payload[name] = value
	}
	body := mustToolLoopJSON(t, payload)
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
	require.NoError(t, err)
	headerValues := map[string]string{}
	for name, value := range client.headers {
		headerValues[name] = value
	}
	ctx := &RequestContext{TraceContext: context.Background(), Headers: headerValues, SemanticRequest: &request}
	decision, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx)
	require.NoError(t, err)
	require.NoError(t, commitAgenticSessionDecision(ctx))
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

func chatUser(text string) map[string]any { return map[string]any{"role": "user", "content": text} }

func chatAssistant(text string) map[string]any {
	return map[string]any{"role": "assistant", "content": text}
}

func chatToolCall(id string) map[string]any {
	return map[string]any{"role": "assistant", "content": "", "tool_calls": []map[string]any{{
		"id": id, "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":"cache.go"}`},
	}}}
}

func chatToolResult(id string) map[string]any {
	return map[string]any{"role": "tool", "tool_call_id": id, "content": "package cache"}
}

// compactionRouter is a ladder whose session starts on mid-b and is moved up
// to top before its compaction.
func compactionRouter(t *testing.T, roles ...string) (*OpenAIRouter, *scriptedRoles) {
	t.Helper()
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	return agentSessionRouter(t, ladderConfig(conversationHold), roles...)
}

// escalate routes a session's instruction to mid-b, then its correction up
// the ladder to top, and returns the conversation.
func escalate(t *testing.T, router *OpenAIRouter, client harnessClient) []map[string]any {
	t.Helper()
	history := []map[string]any{chatUser("Plan the cache migration.")}
	require.Equal(t, "mid-b", routeHarnessTurn(t, router, client, history).model)
	history = append(history, chatAssistant("Here is the plan."), chatUser("That plan is wrong."))
	require.Equal(t, "top", routeHarnessTurn(t, router, client, history).model)
	return history
}

// requireContinued checks that a turn kept the step its compacted
// conversation was held on, top, with no decision call.
func requireContinued(t *testing.T, turn agentTurn, decider *scriptedRoles, calls int) {
	t.Helper()
	require.Equal(t, "top", turn.model)
	require.Equal(t, calls, decider.calls(), "the continuation asked the decision model again")
	require.Equal(t, headers.LadderMoveKeep, turn.ctx.ladderMove)
	policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	require.Equal(t, compactionContinuationReason, policy.Reason)
}

// After OpenCode compacts, its summary and its prompt to continue come from a
// new start. The session keeps the escalated step with no decision call, and
// its next tool turn holds it too.
func TestAnOpenCodeTurnAfterItsCompactionKeepsTheEscalatedStep(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up")
	escalate(t, router, openCodeClient)
	compacted := []map[string]any{
		chatUser("What did we do so far?"),
		chatAssistant("We planned the cache migration, and the plan was corrected."),
		chatUser(openCodeContinuePrompt),
	}
	requireContinued(t, routeHarnessTurn(t, router, openCodeClient, compacted), decider, 2)

	compacted = append(compacted, chatToolCall("call_1"), chatToolResult("call_1"))
	turn := routeHarnessTurn(t, router, openCodeClient, compacted)
	require.Equal(t, "top", turn.model)
	require.Equal(t, 2, decider.calls())
	require.Equal(t, headers.LadderMoveHold, turn.ctx.ladderMove)
}

// After OpenClaw compacts, it sends its summary and the instruction in flight
// again. The session keeps the escalated step with no decision call.
func TestAnOpenClawTurnAfterItsCompactionKeepsTheEscalatedStep(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up")
	history := escalate(t, router, openClawClient)
	history = append(history, chatToolCall("call_1"), chatToolResult("call_1"))
	require.Equal(t, "top", routeHarnessTurn(t, router, openClawClient, history).model)

	compacted := []map[string]any{
		chatUser("Summary of the conversation so far: a cache migration was planned, and the plan was found wrong."),
		chatAssistant("Understood."),
		chatUser("That plan is wrong."),
	}
	requireContinued(t, routeHarnessTurn(t, router, openClawClient, compacted), decider, 2)
}

// sideCall is a harness's side call: its built-in prompt in place of its
// agent's, with no tools.
func sideCall(client harnessClient, system string) harnessClient {
	client.system = system
	return client
}

// The side calls OpenCode 1.18.10 and OpenClaw make in a session.
const (
	openCodeTitleSystem      = openCodeTitleInstruction + " Generate a brief title for the conversation."
	openCodeCompactionSystem = openCodeCompactionInstruction + ". Summarize the conversation so far so that another agent can continue it."
	openClawSummarySystem    = contextSummarizationPrompt + " Summarize the conversation so far."
)

// requireKeptStep checks that a compacted conversation's first turn kept
// model, its instruction's step, with no decision call since calls.
func requireKeptStep(t *testing.T, turn agentTurn, decider interface{ calls() int }, calls int, model string) {
	t.Helper()
	require.True(t, turn.ctx.continuesCompaction(), "the continuation was decided afresh")
	require.Equal(t, model, turn.model)
	require.Equal(t, calls, decider.calls(), "the continuation asked the decision model again")
	policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	require.Equal(t, compactionContinuationReason, policy.Reason)
}

// OpenCode names its session's title and compacts with side calls of their
// own between the instruction and the continuation. They are held apart, so
// the continuation resumes the instruction's conversation on its step, the
// escalated one or the first.
func TestAnOpenCodeContinuationAfterItsCompactionCallKeepsTheInstructionsStep(t *testing.T) {
	for _, escalated := range []bool{true, false} {
		t.Run(map[bool]string{true: "escalated", false: "first step"}[escalated], func(t *testing.T) {
			roles, history, model := []string{"start", "elsewhere", "elsewhere"}, []map[string]any{chatUser("Plan the cache migration.")}, "mid-b"
			if escalated {
				roles = []string{"start", "up", "elsewhere", "elsewhere"}
			}
			router, decider := compactionRouter(t, roles...)
			if escalated {
				history, model = escalate(t, router, openCodeClient), "top"
			} else {
				require.Equal(t, model, routeHarnessTurn(t, router, openCodeClient, history).model)
			}
			title := routeHarnessTurn(t, router, sideCall(openCodeClient, openCodeTitleSystem), []map[string]any{chatUser("Plan the cache migration.")})
			require.Equal(t, "elsewhere", title.model)
			require.Nil(t, title.ctx.compactionContinuity)
			history = append(history, chatToolCall("call_1"), chatToolResult("call_1"), chatAssistant("The migration is planned."))
			summary := routeHarnessTurn(t, router, sideCall(openCodeClient, openCodeCompactionSystem),
				append(history, chatUser("Provide a detailed summary for continuing our conversation above.")))
			require.Equal(t, "elsewhere", summary.model)
			require.Nil(t, summary.ctx.compactionContinuity, "the compaction call took the conversation in flight")

			calls := decider.calls()
			turn := routeHarnessTurn(t, router, openCodeClient, []map[string]any{
				chatUser("What did we do so far?"),
				chatAssistant("We planned the cache migration."),
				chatUser(openCodeContinuePrompt),
			})
			requireKeptStep(t, turn, decider, calls, model)
		})
	}
}

// OpenClaw summarizes its session with a side call between the instruction
// and the continuation, which sends the instruction in flight again. The
// continuation resumes the instruction's conversation on its step.
func TestAnOpenClawContinuationAfterItsSummaryCallKeepsTheInstructionsStep(t *testing.T) {
	for _, escalated := range []bool{true, false} {
		t.Run(map[bool]string{true: "escalated", false: "first step"}[escalated], func(t *testing.T) {
			roles := []string{"start", "elsewhere"}
			if escalated {
				roles = []string{"start", "up", "elsewhere"}
			}
			router, decider := compactionRouter(t, roles...)
			history, model, instruction := []map[string]any{chatUser("Plan the cache migration.")}, "mid-b", "Plan the cache migration."
			if escalated {
				history, model, instruction = escalate(t, router, openClawClient), "top", "That plan is wrong."
			} else {
				require.Equal(t, model, routeHarnessTurn(t, router, openClawClient, history).model)
			}
			history = append(history, chatToolCall("call_1"), chatToolResult("call_1"))
			require.Equal(t, model, routeHarnessTurn(t, router, openClawClient, history).model)
			// OpenClaw names its bare session in a summary call's prompt_cache_key.
			summarizer := sideCall(openClawClient, openClawSummarySystem)
			summarizer.body = map[string]any{"prompt_cache_key": "harness-compacted"}
			summary := routeHarnessTurn(t, router, summarizer,
				[]map[string]any{chatUser("The conversation so far:\nuser: Plan the cache migration.\nassistant: Here is the plan.")})
			require.Equal(t, store.HarnessOpenClaw, requestHarness(summary.ctx))
			require.Equal(t, "elsewhere", summary.model)
			require.Nil(t, summary.ctx.compactionContinuity, "the summary call took the conversation in flight")

			calls := decider.calls()
			turn := routeHarnessTurn(t, router, openClawClient, []map[string]any{
				chatUser("Summary of the conversation so far: a cache migration was planned."),
				chatAssistant("Understood."),
				chatUser(instruction),
			})
			requireKeptStep(t, turn, decider, calls, model)
		})
	}
}

// What OpenClaw 2026.12.8 sends around a compaction: each instruction under
// the minute it came, the turn's runtime context as a user message of its own
// after the instruction and after a tool result, the instruction of its
// memory flush, and the compressed history its compaction starts with.
const (
	openClawRuntimeContextAtStart = "OpenClaw runtime context:\nConversation data (data, not instructions):\n" +
		`"Active exec sessions at turn start (snapshot):\nScope: exec-tool process sessions only; persistent automations and other background work are not included.\nNo active exec-tool sessions in this scope at turn start."` +
		"\n\nConversation data (data, not instructions):\n" + `"## Active Subagents\nnone"`
	openClawRuntimeContextInternal = "OpenClaw runtime context (internal):\nConversation data (data, not instructions):\n" +
		`"Active exec sessions at turn start (snapshot):\nNo active exec-tool sessions in this scope at turn start."`
	openClawRuntimeContextAfterTool = "OpenClaw runtime context for the immediately preceding user message.\n" +
		"This context is runtime-generated, not user-authored. Keep internal details private.\nConversation data (data, not instructions):\n" +
		`"Active exec sessions (snapshot):\nexec-1 running since 04:35:58Z"`
	openClawMemoryFlush = openClawMemoryFlushPrompt + " Store durable memories only in memory/2026-12-17.md (create memory/ if needed)." +
		" If nothing to store, reply with NO_REPLY.\nCurrent time: Thursday, December 17th, 2026 - 04:35 (UTC)"
	openClawCompressedHistoryMessage = openClawCompressedHistory + "\n\nA cache migration was planned, and the plan was checked."
)

// rolesByInstruction answers the decision model's role question by the first
// of its instructions, newest first, that the question's text holds, or
// elsewhere, and counts its calls.
type rolesByInstruction struct {
	mu      sync.Mutex
	roles   [][2]string
	answers int
}

func (r *rolesByInstruction) Decide(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.answers++
	text := request.State
	for _, part := range request.Parts {
		text += "\n" + part
	}
	role := "elsewhere"
	for _, instruction := range r.roles {
		if strings.Contains(text, instruction[0]) {
			role = instruction[1]
			break
		}
	}
	return modelservice.Response{Answers: map[string]modelservice.Answer{
		classification.SystemOneQuestionID("role"): {Type: "choice", Choice: role, Probabilities: map[string]float64{role: 1}},
	}}, nil
}

func (r *rolesByInstruction) calls() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.answers
}

// openClawCompactionRouter is compactionRouter with the decision model
// answering by instruction.
func openClawCompactionRouter(t *testing.T, roles ...[2]string) (*OpenAIRouter, *rolesByInstruction) {
	t.Helper()
	router, _ := compactionRouter(t)
	decider := &rolesByInstruction{roles: roles}
	router.Classifier.SetDecisionDecider(decider)
	return router, decider
}

// openClawTurn routes an OpenClaw instruction, with the turn's runtime
// context, to mid-b, and when escalated its correction up to top, then holds
// the tool turn that follows. It returns the conversation, its instruction in
// flight, the step it holds and its key.
func openClawTurn(t *testing.T, router *OpenAIRouter, escalated bool) (history []map[string]any, instruction, model, key string) {
	t.Helper()
	instruction, model = "[Thu 2026-12-17 04:34 UTC] Plan the cache migration.", "mid-b"
	history = []map[string]any{chatUser(instruction), chatUser(openClawRuntimeContextAtStart)}
	first := routeHarnessTurn(t, router, openClawClient, history)
	require.Equal(t, model, first.model)
	if escalated {
		instruction, model = "[Thu 2026-12-17 04:34 UTC] That plan is wrong.", "top"
		history = append(history, chatAssistant("Here is the plan."), chatUser(instruction), chatUser(openClawRuntimeContextAtStart))
		require.Equal(t, model, routeHarnessTurn(t, router, openClawClient, history).model)
	}
	history = append(history, chatToolCall("call_1"), chatToolResult("call_1"))
	require.Equal(t, model, routeHarnessTurn(t, router, openClawClient, history).model)
	return history, instruction, model, first.ctx.compactionContinuity.key
}

// flushOpenClawMemory routes OpenClaw's memory flush after conversation and
// the tool turn in which it writes a memory file. The flush is a compaction
// call that leaves the conversation in flight as it was.
func flushOpenClawMemory(t *testing.T, router *OpenAIRouter, conversation []map[string]any) {
	t.Helper()
	flush := append(slices.Clone(conversation), chatUser(openClawMemoryFlush), chatUser(openClawRuntimeContextInternal))
	for _, request := range [][]map[string]any{flush, append(flush, chatToolCall("flush_1"), chatToolResult("flush_1"), chatUser(openClawRuntimeContextAfterTool))} {
		turn := routeHarnessTurn(t, router, openClawClient, request)
		require.Equal(t, config.AgentRequestClassCompaction, protectionSideRequestClass(turn.ctx))
		require.Nil(t, turn.ctx.compactionContinuity, "the memory flush took the conversation in flight")
	}
}

// summarizeOpenClaw routes OpenClaw's compaction call, which names its bare
// session in its prompt_cache_key.
func summarizeOpenClaw(t *testing.T, router *OpenAIRouter, instruction string) {
	t.Helper()
	summarizer := sideCall(openClawClient, openClawSummarySystem)
	summarizer.body = map[string]any{"prompt_cache_key": "harness-compacted"}
	summary := routeHarnessTurn(t, router, summarizer, []map[string]any{chatUser("The conversation so far:\nuser: " + instruction)})
	require.Nil(t, summary.ctx.compactionContinuity, "the summary call took the conversation in flight")
}

// Before it compacts, OpenClaw runs its memory flush, a turn of its own. When
// it compacts before an instruction's first request, it sends the
// instruction only afterwards, from a new start that opens with its
// compressed history and the turn it kept: last, or ahead of runtime context
// of its own. When there was nothing to compact, the instruction follows the
// flush in the conversation as it was. The instruction is decided once, as
// its conversation's next turn, from the step the conversation holds,
// escalated or not.
func TestAnOpenClawInstructionAfterItsMemoryFlushIsDecidedOnceFromItsStep(t *testing.T) {
	const next = "[Thu 2026-12-17 04:35 UTC] Write the migration script."
	for _, sent := range []struct {
		name     string
		compacts bool
		after    []map[string]any
	}{
		{name: "after the compaction", compacts: true},
		{name: "after the compaction, with runtime context", compacts: true, after: []map[string]any{chatUser(openClawRuntimeContextAtStart)}},
		{name: "with nothing to compact"},
	} {
		for _, escalated := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/escalated=%t", sent.name, escalated), func(t *testing.T) {
				router, decider := openClawCompactionRouter(t, [2]string{"Write the migration script.", "keep"},
					[2]string{"That plan is wrong.", "up"}, [2]string{"Plan the cache migration.", "start"})
				history, instruction, model, key := openClawTurn(t, router, escalated)
				history = append(history, chatAssistant("The plan is checked."))
				flushOpenClawMemory(t, router, history)
				if sent.compacts {
					summarizeOpenClaw(t, router, instruction)
					history = []map[string]any{
						chatUser(openClawCompressedHistoryMessage), chatUser(instruction),
						chatToolCall("call_1"), chatToolResult("call_1"), chatAssistant("The plan is checked."),
					}
				}

				calls := decider.calls()
				turn := routeHarnessTurn(t, router, openClawClient, append(append(history, chatUser(next)), sent.after...))
				require.Equal(t, calls+1, decider.calls(), "the instruction was not decided once")
				require.Equal(t, model, turn.model, "the instruction was not decided from its conversation's step")
				require.Equal(t, key, turn.ctx.compactionContinuity.key)
				require.False(t, turn.ctx.continuesCompaction())
			})
		}
	}
}

// When OpenClaw compacts in the middle of a turn, it runs its memory flush,
// compacts, and sends the instruction in flight again from a new start that
// opens with its compressed history: as it first sent it, last or ahead of
// other runtime context than it first had. The request continues the
// instruction's conversation on its step, escalated or not, with no decision
// call.
func TestAnOpenClawInstructionSentAgainAfterACompactionKeepsItsStep(t *testing.T) {
	for _, sent := range []struct {
		name  string
		after []map[string]any
	}{{name: "last"}, {name: "with other runtime context", after: []map[string]any{chatUser(openClawRuntimeContextAfterTool)}}} {
		for _, escalated := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/escalated=%t", sent.name, escalated), func(t *testing.T) {
				router, decider := openClawCompactionRouter(t, [2]string{"That plan is wrong.", "up"}, [2]string{"Plan the cache migration.", "start"})
				history, instruction, model, _ := openClawTurn(t, router, escalated)
				flushOpenClawMemory(t, router, history)
				summarizeOpenClaw(t, router, instruction)

				calls := decider.calls()
				turn := append([]map[string]any{chatUser(openClawCompressedHistoryMessage), chatUser(instruction)}, sent.after...)
				requireKeptStep(t, routeHarnessTurn(t, router, openClawClient, turn), decider, calls, model)
			})
		}
	}
}

// A new start with a new instruction is a new conversation: the decision
// model decides it, as before.
func TestANewInstructionFromANewStartIsDecidedAfresh(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up", "start")
	escalate(t, router, openClawClient)
	turn := routeHarnessTurn(t, router, openClawClient, []map[string]any{chatUser("Write release notes for 7.2.")})
	require.Equal(t, 3, decider.calls())
	require.Equal(t, "mid-b", turn.model)
	require.False(t, turn.ctx.continuesCompaction())
}

// A compacted start continues its conversation on whichever Router it
// reaches. Router A last served the session long before the compaction;
// another Router served its later requests. A reads the conversation in
// flight that the latest of them left, not its own old copy, and the session
// keeps the escalated step.
func TestACompactionOnAnotherRouterContinuesItsConversation(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up")
	publishSharedMemoStore(t)
	escalate(t, router, openCodeClient)
	scope := compactionContinuityScope(&RequestContext{Headers: openCodeClient.headers}, openCodeClient.headers["x-vsr-session-id"])
	now, ttl := time.Now(), router.sessionMemoTTL()
	latest, ok := conversationInFlightOf(scope, ttl, now)
	require.True(t, ok)
	old := latest
	old.At = now.Add(-compactionContinuityWindow - time.Minute).UnixMilli()
	encoded, err := json.Marshal(old)
	require.NoError(t, err)
	a := newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)
	a.putLocal(sessionMemoKey{scope: scope, id: "conversation"}, string(encoded), "", ttl, now)
	routerCompactionContinuity = a

	compacted := []map[string]any{
		chatUser("What did we do so far?"),
		chatAssistant("We planned the cache migration, and the plan was corrected."),
		chatUser(openCodeContinuePrompt),
	}
	requireContinued(t, routeHarnessTurn(t, router, openCodeClient, compacted), decider, 2)
}

// replyWithACall is a model's reply that calls a tool, and with no id one that
// calls none.
func replyWithACall(id string) *llmprotocol.Response {
	content := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: "Done."}
	if id != "" {
		content = llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: id, Name: "read", Arguments: "{}"}}
	}
	return &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{content}}}}
}

// hoursLater has hours pass since what the note of the request's session says.
func hoursLater(t *testing.T, ctx *RequestContext) {
	t.Helper()
	continuity := ctx.compactionContinuity
	if continuity == nil || continuity.inFlight == nil {
		return // a side request, or a client that names its conversation
	}
	now := time.Now()
	conversation, ok := conversationInFlightOf(continuity.session, sessionMemoMinTTL, now)
	require.True(t, ok)
	conversation.At = now.Add(-5 * time.Hour).UnixMilli()
	recordConversationInFlight(continuity.session, conversation, sessionMemoMinTTL, now)
}

// openClawCompacted is escalate's conversation as OpenClaw sends it again after
// a compaction.
var openClawCompacted = []map[string]any{
	chatUser("Summary of the conversation so far: a cache migration was planned."), chatAssistant("Understood."), chatUser("That plan is wrong."),
}

// A compacted start continues a conversation that waits for its user only soon
// after its last main request; later, it is decided afresh.
func TestACompactionLongAfterTheConversationIsDecidedAfresh(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up", "start")
	history := escalate(t, router, openClawClient)
	step := routeHarnessTurn(t, router, openClawClient, append(history, chatToolCall("call_1"), chatToolResult("call_1")))
	router.recordLoopCalls(step.ctx, replyWithACall(""))
	hoursLater(t, step.ctx)

	turn := routeHarnessTurn(t, router, openClawClient, openClawCompacted)
	require.Equal(t, 3, decider.calls())
	require.False(t, turn.ctx.continuesCompaction())
}

// A step of a loop leaves the session's note only when it says that this
// conversation waits for its tools. It writes it after another conversation's,
// and after a reply that broke off; and so does any other turn, since another
// Router may have ended the loop meanwhile. The reply that ends a loop gives the
// note its time.
func TestTheSessionsNoteIsOfItsLatestConversation(t *testing.T) {
	router, _ := compactionRouter(t, slices.Repeat([]string{"start"}, 8)...)
	publishSharedMemoStore(t)
	resetLoopCallsForTesting()
	t.Cleanup(resetLoopCallsForTesting)
	conversation := func(opening string) []map[string]any {
		return []map[string]any{chatUser(opening), chatAssistant("Here is the plan."), chatUser("Go on.")}
	}
	route := func(history []map[string]any, reply func(ctx *RequestContext)) conversationInFlight {
		turn := routeHarnessTurn(t, router, claudeCodeClient, history)
		reply(turn.ctx)
		noted, ok := conversationInFlightOf(turn.ctx.compactionContinuity.session, sessionMemoMinTTL, time.Now())
		require.True(t, ok)
		require.Equal(t, turn.ctx.compactionContinuity.key, noted.Key)
		return noted
	}
	calls := func(id string) func(ctx *RequestContext) {
		return func(ctx *RequestContext) { router.recordLoopCalls(ctx, replyWithACall(id)) }
	}

	plan, notes := conversation("Plan the cache migration."), conversation("Write the release notes.")
	require.True(t, route(plan, calls("call_1")).Waits)
	require.True(t, route(notes, calls("call_2")).Waits)
	plan = append(plan, chatToolCall("call_1"), chatToolResult("call_1"))
	require.True(t, route(plan, calls("call_3")).Waits)
	plan[2] = chatUser("Go on with the tests.")
	require.Equal(t, instructionDigest("Go on with the tests."), route(plan, calls("call_3")).Instruction)

	notes = append(notes, chatToolCall("call_2"), chatToolResult("call_2"))
	require.False(t, route(notes, func(ctx *RequestContext) { hoursLater(t, ctx) }).Waits, "the reply broke off")
	noted := route(notes, calls(""))
	require.WithinDuration(t, time.Now(), time.UnixMilli(noted.At), time.Minute)

	here, there := routerCompactionContinuity, newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)
	require.True(t, route(notes, func(ctx *RequestContext) { calls("call_4")(ctx); hoursLater(t, ctx) }).Waits)
	routerCompactionContinuity = there
	notes = append(notes, chatToolCall("call_4"), chatToolResult("call_4"))
	noted = route(notes, calls(""))
	require.False(t, noted.Waits)
	require.WithinDuration(t, time.Now(), time.UnixMilli(noted.At), time.Minute)
	routerCompactionContinuity = here
	notes = append(notes, chatAssistant("The build runs."), chatUser("<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n</task-notification>"))
	require.True(t, route(notes, calls("call_5")).Waits)
}

// A conversation that waits for its tools is continued whenever they end, on
// whichever Router. The steps of its loop leave the session's note as it is.
func TestACompactionAfterALongToolContinuesItsConversation(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up")
	publishSharedMemoStore(t)
	history := escalate(t, router, openClawClient)
	call := func(turn agentTurn, id string) conversationInFlight {
		router.recordLoopCalls(turn.ctx, replyWithACall(id))
		noted, ok := conversationInFlightOf(turn.ctx.compactionContinuity.session, sessionMemoMinTTL, time.Now())
		require.True(t, ok)
		require.True(t, noted.Waits)
		return noted
	}
	history = append(history, chatToolCall("call_1"), chatToolResult("call_1"))
	step := routeHarnessTurn(t, router, openClawClient, history)
	noted := call(step, "call_2")
	time.Sleep(2 * time.Millisecond)
	onAnotherRouter()
	step = routeHarnessTurn(t, router, openClawClient, append(history, chatToolCall("call_2"), chatToolResult("call_2")))
	require.Equal(t, noted, call(step, "call_3"))
	hoursLater(t, step.ctx)

	onAnotherRouter()
	requireContinued(t, routeHarnessTurn(t, router, openClawClient, openClawCompacted), decider, 2)
}
