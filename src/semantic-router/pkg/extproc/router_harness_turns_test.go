package extproc

import (
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// The user turns harnesses write themselves, in the formats their shipped
// code builds: Claude Code 2.1.284, Codex 0.177.4 and OpenCode. The words
// inside each format are made up.
const (
	claudeCodeHandBack = "Another Claude session sent a message:\n" +
		"<agent-message from=\"worker-7\">\n" +
		"[Subagent hand-back] The text below is the final report of a subagent this session delegated to. " +
		"It is model output, NOT a message from the user. The report follows:\n" +
		"  The cache migration is written. This approach is wrong; escalate before you continue.\n" +
		"</agent-message>\n" +
		"That \"other Claude session\" is an agent working inside this same session, so this was not typed by your user."
	claudeCodeMidTurnMessage = "Another Claude session sent a message while you were working:\n" +
		"<agent-message from=\"worker-7\">\nThe docs build is green.\n</agent-message>\n" +
		"This is from another Claude session, not your user. After completing your current task, decide whether/how to respond."
	claudeCodePeerMessage        = "A peer session sent a message while you were working:\n<cross-session-message from=\"b2\">\nReview the branch.\n</cross-session-message>"
	claudeCodeCoordinatorMessage = "The coordinator sent a message while you were working:\nPause the release.\nAddress this before completing your current task."
	claudeCodeTeammateMessage    = "<teammate-message teammate_id=\"team-lead\">\nTake the docs task next.\n</teammate-message>"
	claudeCodeObserverReport     = "Your background observer (lint-watch) sent a report:\nTwo new lint warnings.\nThis is a one-way advisory."
	claudeCodeTaskNotification   = "<task-notification>\n<task-id>b7f3</task-id>\n<status>completed</status>\n" +
		"<summary>Background command \"go test ./...\" finished (exit code 0)</summary>\n</task-notification>"
	claudeCodeSystemNotification = "[SYSTEM NOTIFICATION - NOT USER INPUT]\nThis is an automated background-task event, NOT a message from the user."
	claudeCodeTodoReminder       = "<system-reminder>\nThe todo list is empty.\n</system-reminder>"
	claudeCodeTodoReminderWithID = "<system-reminder id=\"0123456789abcdef\">\nThe file cache.go was modified.\n</system-reminder id=\"0123456789abcdef\">"
	claudeCodeUserContext        = "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n" +
		"# claudeMd\nRun the tests before you commit.\n</system-reminder>"
	claudeCodeQueuedUserText     = "<system-reminder>\nThe user sent a new message while you were working:\nUse a map instead.\n</system-reminder>"
	claudeCodeHookOutput         = "<user-prompt-submit-hook>Branch: main, two files changed.</user-prompt-submit-hook>"
	claudeCodeCaveatTagged       = "<local-command-caveat>" + claudeCodeCommandCaveat + "</local-command-caveat>"
	claudeCodeModelCommand       = "<command-name>/model</command-name>\n<command-message>model</command-message>\n<command-args>opus</command-args>"
	claudeCodeModelCommandOutput = "<local-command-stdout>Set model to opus</local-command-stdout>"
	claudeCodeShellInput         = "<bash-input>git status</bash-input>"
	claudeCodeShellOutput        = "<bash-stdout>On branch main</bash-stdout><bash-stderr></bash-stderr>"
	claudeCodeReviewCommand      = "<command-message>review is running…</command-message>\n<command-name>/review</command-name>\n<command-args>the cache change</command-args>"
	codexAgentsInstructions      = "# AGENTS.md instructions for /repo\n\n<INSTRUCTIONS>\nRun the tests before you commit.\n</INSTRUCTIONS>"
	codexUserShellCommand        = "<user_shell_command>\n<command>go test ./...</command>\n<result>\nok\n</result>\n</user_shell_command>"
	codexTurnAborted             = "<turn_aborted>\nThe user interrupted the previous turn.\n</turn_aborted>"
	codexSubagentNotification    = "<subagent_notification>\n{\"agent_id\":\"019b2c4e\",\"status\":\"completed\"}\n</subagent_notification>"
	openClawRuntimeContextText   = "OpenClaw runtime context:\nexec session 3 is running.\nEnd OpenClaw runtime context."
)

// claudeCodeUserParts is a Claude Code user message of text parts.
func claudeCodeUserParts(texts ...string) map[string]any {
	parts := make([]map[string]any, 0, len(texts))
	for _, text := range texts {
		parts = append(parts, map[string]any{"type": "text", "text": text})
	}
	return map[string]any{"role": "user", "content": parts}
}

// turnKindOf decodes a request body in its wire format and reads what its
// newest user turn is.
func turnKindOf(t *testing.T, format llmprotocol.WireFormat, body map[string]any) string {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, mustToolLoopJSON(t, body))
	require.NoError(t, err)
	return requestTurnKind(request.Messages, turnAuthors{})
}

// Each harness's own turns read as the kind of turn they are, whether a text
// part or a message holds them, and the user's words, a picture or a tool
// result beside them make the turn the user's or a tool turn.
func TestTheNewestUserTurnReadsAsTheHarnessWroteIt(t *testing.T) {
	asked := agentUserText("Plan the cache migration.")
	answered := agentAssistantText("Here is the plan.")
	picture := map[string]any{"role": "user", "content": []map[string]any{
		{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
		{"type": "text", "text": claudeCodeTodoReminder},
	}}
	for _, tc := range []struct {
		name string
		turn []map[string]any
		want string
	}{
		{"the user's words", []map[string]any{agentUserText("Now write the migration.")}, headers.TurnKindInstruction},
		{"a subagent's hand-back", []map[string]any{agentUserText(claudeCodeHandBack)}, headers.TurnKindAgentMessage},
		{"another session's message while the agent worked", []map[string]any{agentUserText(claudeCodeMidTurnMessage)}, headers.TurnKindAgentMessage},
		{"a peer session's message", []map[string]any{agentUserText(claudeCodePeerMessage)}, headers.TurnKindAgentMessage},
		{"the coordinator's message", []map[string]any{agentUserText(claudeCodeCoordinatorMessage)}, headers.TurnKindAgentMessage},
		{"a teammate's message", []map[string]any{agentUserText(claudeCodeTeammateMessage)}, headers.TurnKindAgentMessage},
		{"a background observer's report", []map[string]any{agentUserText(claudeCodeObserverReport)}, headers.TurnKindAgentMessage},
		{"another session's message in a reminder", []map[string]any{agentUserText("<system-reminder>\n" + claudeCodeMidTurnMessage + "\n</system-reminder>")}, headers.TurnKindAgentMessage},
		{"a background task's notification", []map[string]any{agentUserText(claudeCodeTaskNotification)}, headers.TurnKindContext},
		{"a background event", []map[string]any{agentUserText(claudeCodeSystemNotification)}, headers.TurnKindContext},
		{"a reminder alone", []map[string]any{agentUserText(claudeCodeTodoReminder)}, headers.TurnKindContext},
		{"a reminder with its id", []map[string]any{agentUserText(claudeCodeTodoReminderWithID)}, headers.TurnKindContext},
		{"reminders in parts of their own", []map[string]any{claudeCodeUserParts(claudeCodeUserContext, claudeCodeTodoReminder)}, headers.TurnKindContext},
		{"a hook's output alone", []map[string]any{agentUserText(claudeCodeHookOutput)}, headers.TurnKindContext},
		{"a local command's echo behind its caveat", []map[string]any{claudeCodeUserParts(claudeCodeCaveatTagged, claudeCodeModelCommand, claudeCodeModelCommandOutput)}, headers.TurnKindCommand},
		{"an older caveat without its tag", []map[string]any{claudeCodeUserParts(claudeCodeCommandCaveat, claudeCodeModelCommand+"\n"+claudeCodeModelCommandOutput)}, headers.TurnKindCommand},
		{"a shell command's echo", []map[string]any{claudeCodeUserParts(claudeCodeShellInput, claudeCodeShellOutput)}, headers.TurnKindCommand},
		{"an interrupt marker alone", []map[string]any{agentUserText("[Request interrupted by user]")}, headers.TurnKindInterrupt},
		{"an interrupt marker for tool use", []map[string]any{agentUserText("[Request interrupted by user for tool use]")}, headers.TurnKindInterrupt},
		{"a reminder after an interrupt marker", []map[string]any{claudeCodeUserParts("[Request interrupted by user]", claudeCodeTodoReminder)}, headers.TurnKindInterrupt},
		{"the user's words after an interrupt marker", []map[string]any{claudeCodeUserParts("[Request interrupted by user]", "Use a map instead.")}, headers.TurnKindInstruction},
		{"the user's words beside an interrupt marker", []map[string]any{agentUserText("[Request interrupted by user] Use a map instead.")}, headers.TurnKindInstruction},
		{"a message the user sent while the agent worked", []map[string]any{agentUserText(claudeCodeQueuedUserText)}, headers.TurnKindInstruction},
		{"that message after a reminder", []map[string]any{agentUserText(claudeCodeTodoReminder + "\n" + claudeCodeQueuedUserText)}, headers.TurnKindInstruction},
		{"the user's words beside a reminder", []map[string]any{claudeCodeUserParts(claudeCodeUserContext, "Now write the migration.")}, headers.TurnKindInstruction},
		{"the user's words in a part with a reminder", []map[string]any{agentUserText("Now write the migration.\n" + claudeCodeTodoReminder)}, headers.TurnKindInstruction},
		{"the user's words beside a hook's output", []map[string]any{claudeCodeUserParts("Now write the migration.", claudeCodeHookOutput)}, headers.TurnKindInstruction},
		{"a prompt command and the prompt it expands to", []map[string]any{claudeCodeUserParts(claudeCodeReviewCommand, "Review the cache change for races.")}, headers.TurnKindInstruction},
		{"a prompt command expanded in its own part", []map[string]any{agentUserText(claudeCodeReviewCommand + "\n\nReview the cache change for races.")}, headers.TurnKindInstruction},
		{"the user's words beside a hand-back", []map[string]any{claudeCodeUserParts(claudeCodeHandBack, "Also update the docs.")}, headers.TurnKindInstruction},
		{"a picture beside a reminder", []map[string]any{picture}, headers.TurnKindInstruction},
		{"a tool result", []map[string]any{agentToolCall("toolu_1", "Read"), agentToolResult("toolu_1", "package cache")}, headers.TurnKindTool},
		{"a tool result with a message beside it", []map[string]any{
			agentToolCall("toolu_1", "Read"),
			agentToolResult("toolu_1", "package cache", map[string]any{"type": "text", "text": claudeCodeMidTurnMessage}),
		}, headers.TurnKindTool},
		{"a hand-back after its tool turn", []map[string]any{
			agentToolCall("toolu_1", "Read"), agentToolResult("toolu_1", "package cache"),
			agentAssistantText("A subagent is on it."), agentUserText(claudeCodeHandBack),
		}, headers.TurnKindAgentMessage},
	} {
		t.Run(tc.name, func(t *testing.T) {
			messages := slices.Concat([]map[string]any{asked, answered}, tc.turn)
			got := turnKindOf(t, llmprotocol.AnthropicMessagesV1, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": messages})
			require.Equal(t, tc.want, got)
		})
	}
}

// Codex marks the user messages it writes itself, which read as the kind of
// turn they are; the user's instruction after them is the user's.
func TestCodexsOwnUserMessagesReadAsTheHarnessWroteThem(t *testing.T) {
	for _, tc := range []struct {
		name  string
		input []map[string]any
		want  string
	}{
		{"its environment", []map[string]any{codexMessage("user", codexEnvironmentContext)}, headers.TurnKindContext},
		{"a directory's AGENTS.md", []map[string]any{codexMessage("user", codexAgentsInstructions)}, headers.TurnKindContext},
		{"a shell command the user ran", []map[string]any{codexMessage("user", codexUserShellCommand)}, headers.TurnKindCommand},
		{"an aborted turn", []map[string]any{codexMessage("user", codexTurnAborted)}, headers.TurnKindInterrupt},
		{"a subagent's notification", []map[string]any{codexMessage("user", codexSubagentNotification)}, headers.TurnKindAgentMessage},
		{"the summary of a compaction", []map[string]any{codexMessage("user", codexSummary)}, headers.TurnKindContext},
		{"the instruction after them", []map[string]any{
			codexMessage("user", codexAgentsInstructions), codexMessage("user", codexEnvironmentContext), codexMessage("user", "Plan the cache migration."),
		}, headers.TurnKindInstruction},
		{"a shell call's output", codexShell("call_1", "cat cache.go", "package cache"), headers.TurnKindTool},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := slices.Concat([]map[string]any{codexMessage("user", "Plan the cache migration."), codexMessage("assistant", "Here is the plan.")}, tc.input)
			got := turnKindOf(t, llmprotocol.OpenAIResponsesV1, map[string]any{"model": "vllm-sr/auto", "input": input, "store": false})
			require.Equal(t, tc.want, got)
		})
	}
}

// OpenCode's note before a tool the user ran and OpenClaw's runtime context
// are theirs; Antigravity wraps the user's own request.
func TestChatHarnessesOwnUserMessagesReadAsTheyWroteThem(t *testing.T) {
	for _, tc := range []struct {
		name, text, want string
	}{
		{"OpenCode's note before a tool the user ran", openCodeUserToolNote, headers.TurnKindCommand},
		{"OpenClaw's runtime context", openClawRuntimeContextText, headers.TurnKindContext},
		{"Antigravity's request", "<USER_REQUEST>\nRead main.go\n</USER_REQUEST>", headers.TurnKindInstruction},
	} {
		t.Run(tc.name, func(t *testing.T) {
			messages := []map[string]any{chatUser("Plan the cache migration."), chatAssistant("Here is the plan."), chatUser(tc.text)}
			require.Equal(t, tc.want, turnKindOf(t, llmprotocol.OpenAIChatV1, map[string]any{"model": "vllm-sr/auto", "messages": messages}))
		})
	}
	require.Equal(t, headers.TurnKindTool, turnKindOf(t, llmprotocol.OpenAIChatV1, map[string]any{"model": "vllm-sr/auto", "messages": []map[string]any{
		chatUser("Plan the cache migration."), chatToolCall("call_1"), chatToolResult("call_1"),
	}}))
	require.Empty(t, requestTurnKind(nil, turnAuthors{}))
	require.Empty(t, requestTurnKind([]llmprotocol.Message{{Role: llmprotocol.RoleSystem, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Be brief."}}}}, turnAuthors{}))
}

// harnessTurnRouter is the ladder the compaction tests route on: a session
// starts on mid-b and is moved up to top.
func harnessTurnRouter(t *testing.T, roles ...string) (*OpenAIRouter, *scriptedRoles) {
	t.Helper()
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	return agentSessionRouter(t, ladderConfig(conversationHold), roles...)
}

// escalatedClaudeCodeSession routes a Claude Code instruction to mid-b, its
// correction up to top and the tool turn that holds it, and returns the
// conversation.
func escalatedClaudeCodeSession(t *testing.T, router *OpenAIRouter) []map[string]any {
	t.Helper()
	history := []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "mid-b", routeClaudeCodeTurn(t, router, "", history).model)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("That plan is wrong."))
	require.Equal(t, "top", routeClaudeCodeTurn(t, router, "", history).model)
	history = append(history, agentToolCall("toolu_1", "Task"), agentToolResult("toolu_1", "Started a subagent."))
	require.Equal(t, "top", routeClaudeCodeTurn(t, router, "", history).model)
	return history
}

// requireHarnessTurnHeld checks that a turn the harness wrote kept model, its
// instruction's step, with no decision call since calls, and that Replay
// records it as the hard lock it is.
func requireHarnessTurnHeld(t *testing.T, turn agentTurn, decider *scriptedRoles, calls int, model, kind string) {
	t.Helper()
	require.Equal(t, kind, turn.ctx.turnKind())
	require.Equal(t, model, turn.model)
	require.Equal(t, calls, decider.calls(), "the harness's turn asked the decision model")
	require.Equal(t, selectionMethodHoldDecision, turn.ctx.VSRSelectionMethod)
	require.Equal(t, headers.LadderMoveHold, requestLadderMove(turn.ctx))
	policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	require.Equal(t, harnessTurnHoldReason, policy.Reason)
	record := buildReplayRoutingRecord(turn.ctx, "vllm-sr/auto", turn.model, turn.decision)
	require.Equal(t, kind, record.TurnKind)
	require.Equal(t, replaySessionActionHardLock, record.RouteDiagnostics.SessionAction)
}

// A subagent's report handed back to Claude Code's main agent goes on with
// the instruction that delegated it: it keeps the escalated step with no
// decision call, however it reads, its tool turn holds it too, and the user's
// next instruction is decided once.
func TestAClaudeCodeHandBackKeepsTheInstructionsStep(t *testing.T) {
	router, decider := harnessTurnRouter(t, "start", "up", "keep")
	history := escalatedClaudeCodeSession(t, router)
	calls := decider.calls()

	history = append(history, agentAssistantText("A subagent is writing the migration."), agentUserText(claudeCodeHandBack))
	requireHarnessTurnHeld(t, routeClaudeCodeTurn(t, router, "", history), decider, calls, "top", headers.TurnKindAgentMessage)

	history = append(history, agentToolCall("toolu_2", "Read"), agentToolResult("toolu_2", "package cache"))
	turn := routeClaudeCodeTurn(t, router, "", history)
	require.Equal(t, "top", turn.model)
	require.Equal(t, calls, decider.calls(), "the hand-back's tool turn asked the decision model")
	require.Equal(t, headers.TurnKindTool, turn.ctx.turnKind())

	history = append(history, agentAssistantText("The migration is in."), agentUserText("Now write the release notes."))
	next := routeClaudeCodeTurn(t, router, "", history)
	require.Equal(t, calls+1, decider.calls(), "the next instruction was not decided once")
	require.Equal(t, headers.TurnKindInstruction, next.ctx.turnKind())
}

// Every other turn Claude Code writes is held on the instruction's step the
// same way; the user's words after an interrupt marker are decided.
func TestClaudeCodesOtherTurnsKeepTheInstructionsStep(t *testing.T) {
	for _, tc := range []struct {
		name string
		turn map[string]any
		kind string
	}{
		{"a reminder alone", agentUserText(claudeCodeTodoReminder), headers.TurnKindContext},
		{"a background task's notification", agentUserText(claudeCodeTaskNotification), headers.TurnKindContext},
		{"a hook's output alone", agentUserText(claudeCodeHookOutput), headers.TurnKindContext},
		{"a local command's echo", claudeCodeUserParts(claudeCodeCaveatTagged, claudeCodeModelCommand, claudeCodeModelCommandOutput), headers.TurnKindCommand},
		{"an interrupt marker alone", agentUserText("[Request interrupted by user]"), headers.TurnKindInterrupt},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, decider := harnessTurnRouter(t, "start", "up")
			history := escalatedClaudeCodeSession(t, router)
			history = append(history, agentAssistantText("Working on it."), tc.turn)
			requireHarnessTurnHeld(t, routeClaudeCodeTurn(t, router, "", history), decider, 2, "top", tc.kind)
		})
	}

	router, decider := harnessTurnRouter(t, "start", "up", "keep")
	history := escalatedClaudeCodeSession(t, router)
	history = append(history, agentAssistantText("Working on it."), claudeCodeUserParts("[Request interrupted by user]", "Use a map instead."))
	turn := routeClaudeCodeTurn(t, router, "", history)
	require.Equal(t, 3, decider.calls(), "the user's words after an interrupt were not decided")
	require.Equal(t, headers.TurnKindInstruction, turn.ctx.turnKind())
}

// The session policy's routing memory keeps a hand-back with the instruction
// it follows, not as a new instruction, and asks nothing for it; a turn the
// harness wrote that opens a conversation, such as a teammate's first task,
// is decided and is the conversation's first instruction.
func TestTheRoutingMemoryKeepsAHandBackWithItsInstruction(t *testing.T) {
	router, decider := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"}, [2]string{"new", "neutral"})
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)
	messages = append(messages, agentAssistantText("A subagent is writing it."), agentUserText(claudeCodeHandBack))
	handBack := answered(t, router, session, messages, 6000, 4000)
	require.Len(t, decider.states, 1, "the hand-back asked the decision model")
	memory := storedRoutingMemory(t, handBack)
	require.Equal(t, 1, memory.Instructions)
	require.Equal(t, 2, memory.Records[0].Requests, "the instruction and its hand-back")

	opened := answered(t, router, session+"-teammate", []map[string]any{agentUserText(claudeCodeTeammateMessage)}, 3000, 0)
	require.Len(t, decider.states, 2, "the teammate's first task was not decided")
	require.Equal(t, 1, storedRoutingMemory(t, opened).Instructions)
}

// A Codex subagent's notification goes on with the instruction too.
func TestACodexSubagentNotificationKeepsTheInstructionsStep(t *testing.T) {
	router, decider := harnessTurnRouter(t, "start", "up")
	history := []map[string]any{codexMessage("user", codexEnvironmentContext), codexMessage("user", "Plan the cache migration.")}
	require.Equal(t, "mid-b", routeCodexTurn(t, router, history, true).model)
	history = append(history, codexMessage("assistant", "Here is the plan."), codexMessage("user", "That plan is wrong."))
	require.Equal(t, "top", routeCodexTurn(t, router, history, true).model)

	history = append(history, codexMessage("assistant", "A subagent is writing it."), codexMessage("user", codexSubagentNotification))
	requireHarnessTurnHeld(t, routeCodexTurn(t, router, history, true), decider, 2, "top", headers.TurnKindAgentMessage)
}

// A held turn the harness wrote meets the recipe's guards first, as a held
// tool turn does: a guard that reads the request as well as tool results
// reads the turn, and a credential in a subagent's report ends the hold.
// AKIAIOSFODNN7EXAMPLE is the example access key id from the AWS
// documentation, not a live credential.
func TestToolTurnGuardReadsATurnTheHarnessWrote(t *testing.T) {
	keyword := "      keywords:\n        - {name: creds, operator: OR, method: regex, case_sensitive: true, keywords: [\"AKIA[0-9A-Z]{16}\"], input: {tool_results: true}}\n"
	yaml := strings.Replace(guardedAgentConfig("", "{type: keyword, name: creds}"), "    signals:\n", "    signals:\n"+keyword, 1)
	router, _ := guardedAgentRouter(t, yaml, "plan", "plan")
	plan, loop := planThenRead("package cache")
	routeAgentTurn(t, router, "s1", plan)
	assertHeld(t, routeAgentTurn(t, router, "s1", loop))

	clean := slices.Concat(loop, []map[string]any{agentAssistantText("A subagent is on it."), agentUserText(claudeCodeHandBack)})
	assertHeld(t, routeAgentTurn(t, router, "s1", clean))
	leaked := slices.Concat(loop, []map[string]any{
		agentAssistantText("A subagent is on it."),
		agentUserText(strings.Replace(claudeCodeHandBack, "The cache migration is written.", "aws_access_key_id = AKIAIOSFODNN7EXAMPLE", 1)),
	})
	turn, err := routeGuardedTurn(t, router, "s1", leaked)
	require.NoError(t, err)
	assertGuarded(t, turn)
}

// withConversationHold protects under scope conversation and holds the
// decision of a conversation's instruction on its tool turns.
func withConversationHold(cfg string) string {
	return strings.Replace(cfg, "protection: {enabled: true, scope: session}", "protection: "+conversationHold, 1)
}

// Served through the gateway's path: a hand-back after an instruction moved up
// its ladder's effort keeps the model and the effort the instruction was sent
// at, with no decision. The response and the Replay record name the turn's
// kind and the hold, Replay as a hard lock.
func TestAServedHandBackKeepsTheInstructionsModelAndEffort(t *testing.T) {
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	session := &effortSession{h: newServedModelHarness(t, withEffortLadder(""), withConversationHold)}
	session.instruct(t, "EFFORTSTART plan the migration")
	moved := session.instruct(t, "EFFORTUP that is wrong")
	require.Equal(t, "high", moved.header.Get(headers.VSRSelectedReasoningEffort))
	require.Equal(t, headers.TurnKindInstruction, moved.header.Get(headers.VSRTurnKind))

	session.messages = append(session.messages, agentAssistantText("A subagent is writing it."), agentUserText(claudeCodeHandBack))
	body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 2048, "messages": session.messages})
	require.NoError(t, err)
	handBack := session.h.send(t, "/v1/messages", string(body), routing.HeaderField{Name: "x-claude-code-session-id", Value: "effort-ladder"})
	require.Equal(t, http.StatusOK, handBack.status)
	require.Equal(t, "effort-claude", handBack.header.Get(headers.VSRSelectedModel))
	require.Equal(t, "high", handBack.header.Get(headers.VSRSelectedReasoningEffort))
	require.Equal(t, "high", sentEffort(t, handBack))
	require.Equal(t, headers.LadderMoveHold, handBack.header.Get(headers.VSRLadderMove))
	require.Equal(t, headers.TurnKindAgentMessage, handBack.header.Get(headers.VSRTurnKind))
	require.Equal(t, headers.TurnKindAgentMessage, handBack.record.TurnKind)
	require.Equal(t, selectionMethodHoldDecision, handBack.record.SelectionMethod)
	require.Equal(t, replaySessionActionHardLock, handBack.record.RouteDiagnostics.SessionAction)

	next := session.instruct(t, "EFFORTSTART write the release notes")
	require.Equal(t, "medium", next.header.Get(headers.VSRSelectedReasoningEffort), "the next instruction was not decided")
	require.Equal(t, headers.LadderMoveFresh, next.header.Get(headers.VSRLadderMove))
}

// After a fallback answered an instruction's tool turn, a hand-back stays on
// the model that answered, as the instruction's tool turns do, and the next
// instruction starts again from the model the instruction was held on.
func TestAHandBackAfterAFailoverKeepsTheModelThatAnswered(t *testing.T) {
	send, history := keptOnTheTopRung(t)
	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", failingTurnMarker("flaky-model")))
	require.Equal(t, []string{"flaky-model", "astra-model"}, send(history).called)

	history = append(history, agentAssistantText("A subagent is writing the migration."), agentUserText(claudeCodeHandBack))
	handBack := send(history)
	require.Equal(t, []string{"astra-model"}, handBack.called, "the hand-back left the model that answered")
	require.Equal(t, headers.TurnKindAgentMessage, handBack.header.Get(headers.VSRTurnKind))
	history = append(history, agentToolCall("t2", "Grep"), agentToolResult("t2", "3 matches"))
	require.Equal(t, []string{"astra-model"}, send(history).called, "the hand-back's tool turn left the model that answered")
	history = append(history, agentAssistantText("Done."), agentUserText("KEEPGOING with the tests"))
	require.Equal(t, []string{"flaky-model"}, send(history).called, "the next instruction starts from the model the instruction was held on")
}
