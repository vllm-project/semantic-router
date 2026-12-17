package extproc

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// conversationHold holds tool turns under scope conversation, as AutoMix runs
// protection.
const conversationHold = "{enabled: true, scope: conversation, hold_decision_on_tool_turns: true}"

// harnessClient is how an agent's Chat Completions calls name it: the
// headers AutoMix forwards with them, the system prompt they open with, and
// any other members of their body.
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
	codexClient = harnessClient{
		headers: map[string]string{"session-id": "codex-compacted", "thread-id": "codex-thread", "x-vsr-session-id": "codex-compacted"},
		system:  "You are Codex, a coding agent.",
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
	openClawSummarySystem    = openClawCompactionPrompt + " Summarize the conversation so far."
)

// requireKeptStep checks that a compacted conversation's first turn kept
// model, its instruction's step, with no decision call since calls.
func requireKeptStep(t *testing.T, turn agentTurn, decider *scriptedRoles, calls int, model string) {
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

// A compacted start continues a conversation only soon after its last main
// request; later, it is decided afresh.
func TestACompactionLongAfterTheConversationIsDecidedAfresh(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up", "start")
	escalate(t, router, openClawClient)
	scope := compactionContinuityScope(&RequestContext{Headers: openClawClient.headers}, openClawClient.headers["x-vsr-session-id"])
	now, ttl := time.Now(), router.sessionMemoTTL()
	conversation, ok := conversationInFlightOf(scope, ttl, now)
	require.True(t, ok)
	conversation.At = now.Add(-compactionContinuityWindow - time.Minute).UnixMilli()
	recordConversationInFlight(scope, conversation, ttl, now)

	turn := routeHarnessTurn(t, router, openClawClient, []map[string]any{
		chatUser("Summary of the conversation so far: a cache migration was planned."), chatAssistant("Understood."), chatUser("That plan is wrong."),
	})
	require.Equal(t, 3, decider.calls())
	require.False(t, turn.ctx.continuesCompaction())
}

// Claude Code and Codex are routed after a compaction as before: Claude
// Code's new start is decided afresh, and Codex keeps its thread's
// conversation, whose tool turns hold.
func TestClaudeCodeAndCodexAreUnchangedAfterACompaction(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up", "keep")
	escalate(t, router, claudeCodeClient)
	turn := routeHarnessTurn(t, router, claudeCodeClient, []map[string]any{
		chatUser("This session is being continued from a previous conversation that ran out of context."),
		chatAssistant("Understood."),
		chatUser("That plan is wrong."),
	})
	require.Equal(t, 3, decider.calls(), "Claude Code's new start is decided afresh")
	require.Nil(t, turn.ctx.compactionContinuity)

	router, decider = compactionRouter(t, "start", "up")
	escalate(t, router, codexClient)
	turn = routeHarnessTurn(t, router, codexClient, []map[string]any{
		chatUser("Another language model started to solve this problem and produced a summary of its thinking process."),
		chatUser("That plan is wrong."), chatToolCall("call_1"), chatToolResult("call_1"),
	})
	require.Equal(t, 2, decider.calls())
	require.Equal(t, "top", turn.model, "Codex's thread keeps its conversation's step")
	require.Equal(t, headers.LadderMoveHold, turn.ctx.ladderMove)
	require.Nil(t, turn.ctx.compactionContinuity)
}
