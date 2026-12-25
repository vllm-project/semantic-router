package extproc

import (
	"context"
	"slices"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// What Codex CLI 0.176.0 sends around a compaction: its developer
// instructions and environment context first, a permissions update between
// user messages, its checkpoint prompt on a tool-less call, and the summary
// it ends its compacted history with. Its session and root thread share one
// id, which names the conversation.
const (
	codexThread             = "019b2c4e-7a10-7d21-9c3e-5f0a6b7c8d90"
	codexPermissions        = "<permissions instructions>\nFilesystem sandboxing: workspace-write.\n</permissions instructions>"
	codexPermissionsUpdate  = "<permissions instructions>\nApprovals: never.\n</permissions instructions>"
	codexEnvironmentContext = "<environment_context>\n  <cwd>/repo</cwd>\n  <shell>bash</shell>\n</environment_context>"
	codexSummary            = codexSummaryPrefix + " You also have access to the state of the tools that were used by that language model." +
		" Use this to build on the work that has already been done and avoid duplicating work.\n" +
		"The cache migration was planned, and the plan was corrected."
)

// routeCodexTurn routes a Codex CLI request through /v1/responses as live
// routing does: its whole conversation as input items with store false, its
// thread in its headers, and its tools on every call but its compaction's.
// It then commits the session decision as a dispatched request does.
func routeCodexTurn(t *testing.T, router *OpenAIRouter, input []map[string]any, tools bool) agentTurn {
	t.Helper()
	body := map[string]any{
		"model": "vllm-sr/auto", "instructions": "You are Codex, a coding agent.", "input": input,
		"store": false, "stream": true, "prompt_cache_key": codexThread,
	}
	if tools {
		body["tools"] = []map[string]any{{"type": "function", "name": "exec_command", "parameters": map[string]any{"type": "object"}}}
	}
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, mustToolLoopJSON(t, body))
	require.NoError(t, err)
	ctx := &RequestContext{
		TraceContext: context.Background(), SourceFormat: llmprotocol.OpenAIResponsesV1, SemanticRequest: &request,
		Headers: map[string]string{"session-id": codexThread, "thread-id": codexThread, "originator": "codex_exec"},
	}
	decision, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx)
	require.NoError(t, err)
	require.NoError(t, commitAgenticSessionDecision(ctx))
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

// codexTurnBeforeItsCompaction routes a Codex instruction to mid-b, when
// escalated a correction up to top, then the tool turn it holds and the
// compaction call, which is held apart. It returns the user messages Codex
// keeps in its compacted history and the step the instruction holds.
func codexTurnBeforeItsCompaction(t *testing.T, router *OpenAIRouter, escalated bool) ([]map[string]any, string) {
	t.Helper()
	kept := []map[string]any{
		codexMessage("developer", codexPermissions), codexMessage("user", codexEnvironmentContext),
		codexMessage("user", "Plan the cache migration."),
	}
	history, model := slices.Clone(kept), "mid-b"
	require.Equal(t, model, routeCodexTurn(t, router, history, true).model)
	if escalated {
		correction := []map[string]any{codexMessage("developer", codexPermissionsUpdate), codexMessage("user", "That plan is wrong.")}
		history = append(append(history, codexMessage("assistant", "Here is the plan.")), correction...)
		kept, model = append(kept, correction...), "top"
		require.Equal(t, model, routeCodexTurn(t, router, history, true).model)
	}
	history = append(history, codexShell("call_1", "cat cache.go", "package cache")...)
	require.Equal(t, model, routeCodexTurn(t, router, history, true).model)

	checkpoint := codexMessage("user", codexCompactionPrompt+" Create a handoff summary for another LLM that will resume the task.")
	compaction := routeCodexTurn(t, router, append(history, checkpoint), false)
	require.Equal(t, config.AgentRequestClassCompaction, protectionSideRequestClass(compaction.ctx))
	require.Equal(t, "elsewhere", compaction.model)
	require.Nil(t, compaction.ctx.compactionContinuity, "the compaction call took the conversation in flight")
	return kept, model
}

// When Codex compacts in the middle of a turn, its next request carries its
// compacted history, which ends with its summary, and goes on with the
// instruction. It keeps the step the instruction was held on, escalated or
// not, with no decision call; its tool turn holds it too, and the next
// instruction is decided once.
func TestACodexTurnAfterItsCompactionKeepsTheInstructionsStep(t *testing.T) {
	for _, escalated := range []bool{true, false} {
		t.Run(map[bool]string{true: "escalated", false: "first step"}[escalated], func(t *testing.T) {
			roles := []string{"start", "elsewhere", "keep"}
			if escalated {
				roles = []string{"start", "up", "elsewhere", "keep"}
			}
			router, decider := compactionRouter(t, roles...)
			kept, model := codexTurnBeforeItsCompaction(t, router, escalated)

			calls := decider.calls()
			compacted := append(slices.Clone(kept), codexMessage("user", codexSummary))
			requireKeptStep(t, routeCodexTurn(t, router, compacted, true), decider, calls, model)

			compacted = append(compacted, codexShell("call_2", "go test ./...", "ok")...)
			turn := routeCodexTurn(t, router, compacted, true)
			require.Equal(t, model, turn.model)
			require.Equal(t, calls, decider.calls(), "the tool turn after the continuation was decided")
			require.Equal(t, headers.LadderMoveHold, turn.ctx.ladderMove)

			compacted = append(compacted, codexMessage("assistant", "The migration is written."), codexMessage("user", "Now write the release notes."))
			next := routeCodexTurn(t, router, compacted, true)
			require.Equal(t, calls+1, decider.calls(), "the next instruction was not decided once")
			require.Equal(t, model, next.model)
			require.False(t, next.ctx.continuesCompaction())
		})
	}
}

// When Codex compacts before an instruction's first request, the instruction
// follows the summary. The thread keeps its conversation, so the instruction
// is decided once, from the step the conversation holds.
func TestACodexInstructionAfterItsCompactionIsDecidedOnceFromItsStep(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up", "elsewhere", "keep")
	kept, model := codexTurnBeforeItsCompaction(t, router, true)

	calls := decider.calls()
	turn := routeCodexTurn(t, router, append(kept, codexMessage("user", codexSummary), codexMessage("user", "Now write the migration.")), true)
	require.Equal(t, calls+1, decider.calls(), "the instruction was not decided once")
	require.Equal(t, model, turn.model, "the instruction was not decided from its conversation's step")
	require.False(t, turn.ctx.continuesCompaction())
}

// What Claude Code 2.1.341 starts a compacted conversation with: its summary
// of the turns the compaction folded, before the turns it kept.
const claudeCodeSummary = claudeCodeContinuation + " The summary below covers the earlier portion of the conversation.\n\n" +
	"Summary: the cache migration was planned, and the plan was found wrong."

// routeClaudeCodeTurn routes a Claude Code request through /v1/messages as
// live routing does, with its session and any request class in its headers,
// then commits the session decision.
func routeClaudeCodeTurn(t *testing.T, router *OpenAIRouter, class string, messages []map[string]any) agentTurn {
	t.Helper()
	body := mustToolLoopJSON(t, map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 64, "system": claudeCodeClient.system, "messages": messages,
		"tools": []map[string]any{{"name": "Read", "input_schema": map[string]any{"type": "object"}}},
	})
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
	require.NoError(t, err)
	headerValues := map[string]string{"x-claude-code-session-id": "cc-compacted"}
	if class != "" {
		headerValues["x-claude-code-request-class"] = class
	}
	ctx := &RequestContext{TraceContext: context.Background(), SourceFormat: llmprotocol.AnthropicMessagesV1, Headers: headerValues, SemanticRequest: &request}
	decision, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx)
	require.NoError(t, err)
	require.NoError(t, commitAgenticSessionDecision(ctx))
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

// claudeCodeTurnBeforeItsCompaction routes a Claude Code instruction to
// mid-b, its correction up to top and the tool turn it holds, then the
// compaction call, which is held apart.
func claudeCodeTurnBeforeItsCompaction(t *testing.T, router *OpenAIRouter) {
	t.Helper()
	history := []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "mid-b", routeClaudeCodeTurn(t, router, "", history).model)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("That plan is wrong."))
	require.Equal(t, "top", routeClaudeCodeTurn(t, router, "", history).model)
	history = append(history, agentToolCall("toolu_1", "Read"), agentToolResult("toolu_1", "package cache"))
	require.Equal(t, "top", routeClaudeCodeTurn(t, router, "", history).model)

	compaction := routeClaudeCodeTurn(t, router, config.AgentRequestClassCompaction,
		append(history, agentUserText("Your task is to create a detailed summary of the conversation so far.")))
	require.Equal(t, "elsewhere", compaction.model)
	require.Nil(t, compaction.ctx.compactionContinuity, "the compaction call took the conversation in flight")
}

// Claude Code goes on with a compacted conversation from a new start: its
// summary, then the turns it kept. When it compacted in the middle of a turn,
// the request carries the instruction in flight among the turns it kept, or
// nothing after the summary, and keeps the escalated step with no decision
// call.
func TestAClaudeCodeTurnAfterItsCompactionKeepsTheInstructionsStep(t *testing.T) {
	for _, sent := range []struct {
		name     string
		messages []map[string]any
	}{
		{name: "with the instruction's turn kept", messages: []map[string]any{
			agentUserText(claudeCodeSummary), agentUserText("That plan is wrong."),
			agentToolCall("toolu_2", "Read"), agentToolResult("toolu_2", "package cache"),
		}},
		{name: "with nothing after the summary", messages: []map[string]any{agentUserText(claudeCodeSummary)}},
		{name: "with system reminders before the summary, as 2.1.353 sends it", messages: []map[string]any{
			{"role": "user", "content": []map[string]any{
				{"type": "text", "text": "<system-reminder>\nAttribution for git commits you create from here on.\n</system-reminder>\n"},
				{"type": "text", "text": claudeCodeSummary},
			}},
			agentToolCall("toolu_2", "Read"), agentToolResult("toolu_2", "package cache"),
		}},
	} {
		t.Run(sent.name, func(t *testing.T) {
			router, decider := compactionRouter(t, "start", "up", "elsewhere")
			claudeCodeTurnBeforeItsCompaction(t, router)

			calls := decider.calls()
			requireKeptStep(t, routeClaudeCodeTurn(t, router, "", sent.messages), decider, calls, "top")
		})
	}
}

// When Claude Code compacts before an instruction's first request, the
// instruction follows its summary. It continues the session's conversation
// and is decided once, from the step the conversation holds.
func TestAClaudeCodeInstructionAfterItsCompactionIsDecidedOnceFromItsStep(t *testing.T) {
	router, decider := compactionRouter(t, "start", "up", "elsewhere", "keep")
	claudeCodeTurnBeforeItsCompaction(t, router)

	calls := decider.calls()
	turn := routeClaudeCodeTurn(t, router, "", []map[string]any{agentUserText(claudeCodeSummary), agentUserText("Now write the migration.")})
	require.Equal(t, calls+1, decider.calls(), "the instruction was not decided once")
	require.Equal(t, "top", turn.model, "the instruction was not decided from its conversation's step")
	require.NotNil(t, turn.ctx.compactionContinuity)
	require.False(t, turn.ctx.continuesCompaction())
}
