package extproc

import (
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// The shapes below, but for a reminder with its id, are those Claude Code
// 2.1.354 sent to a recording server when a message reached it during a tool
// call, or after the user interrupted one. The words are made up.
const (
	claudeCodeTokensReminder = "<system-reminder>\n<total_tokens>14999998 tokens left</total_tokens>\n</system-reminder>"
	claudeCodeInterruptedUse = "[Request interrupted by user for tool use]\n"
	claudeCodeRejectedUse    = "The user doesn't want to proceed with this tool use. The tool use was rejected."
)

// queuedReminder delivers words the user sent while the agent worked.
func queuedReminder(words string) string {
	return "<system-reminder>\nThe user sent a new message while you were working:\n" + words + "\n\n" +
		"This is how Claude Code surfaces messages the user sends mid-turn — within the running turn, often alongside the next tool result, " +
		"rather than as a separate conversation turn. Address the message above as you continue this turn.\n</system-reminder>"
}

// queuedToolResult is a tool result that ends with words the user sent while
// the tool ran.
func queuedToolResult(id, output, words string) map[string]any {
	return agentToolResult(id, output+"\n\n"+queuedReminder(words)+"\n\n"+claudeCodeTokensReminder)
}

// interruptedToolResult is the result of a tool call the user interrupted,
// with what the user then wrote.
func interruptedToolResult(id, words string) map[string]any {
	return agentToolResult(id, claudeCodeRejectedUse, textPart(claudeCodeInterruptedUse), textPart(words))
}

func textPart(text string) map[string]any { return map[string]any{"type": "text", "text": text} }

var (
	picturePart = map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
	twoReads    = map[string]any{"role": "assistant", "content": []map[string]any{
		{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": map[string]any{"path": "cache.go"}},
		{"type": "tool_use", "id": "toolu_2", "name": "Read", "input": map[string]any{"path": "cache_test.go"}},
	}}
)

func decodedMessagesRequest(t *testing.T, messages []map[string]any) *llmprotocol.Request {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1,
		mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": messages}))
	require.NoError(t, err)
	return &request
}

// Wherever Claude Code sends the user's own message with tool results, routing
// reads what it reads when a client sends the same words in a user message
// after them: the words are the current user text, for the guards too, and open
// a turn. The request itself is left as it was sent.
func TestTheUsersMessageAmongToolResultsIsReadAsTheUsers(t *testing.T) {
	const words = "Use a map instead."
	asked, read := agentUserText("Plan the cache migration."), agentToolCall("toolu_1", "Read")
	result := agentToolResult("toolu_1", "package cache")
	for _, tc := range []struct {
		name      string
		delivered []map[string]any
		read      string
	}{
		{"after the tool's output", []map[string]any{read, queuedToolResult("toolu_1", "package cache", words)}, words},
		{"after a picture the tool read", []map[string]any{read, {"role": "user", "content": []map[string]any{{
			"type": "tool_result", "tool_use_id": "toolu_1",
			"content": []map[string]any{picturePart, textPart(queuedReminder(words) + "\n"), textPart(claudeCodeTokensReminder)},
		}}}}, words},
		{"two messages in the last of two results", []map[string]any{twoReads, {"role": "user", "content": []map[string]any{
			{"type": "tool_result", "tool_use_id": "toolu_1", "content": "package cache"},
			{
				"type": "tool_result", "tool_use_id": "toolu_2",
				"content": "package cache\n\n" + queuedReminder(words) + "\n\n" + queuedReminder("And test it.") + "\n\n" + claudeCodeTokensReminder,
			},
		}}}, words + " And test it."},
		{"beside the tool result, with a picture", []map[string]any{read, agentToolResult("toolu_1", "package cache",
			textPart(queuedReminder(words)), picturePart, textPart(claudeCodeTokensReminder))}, words + " " + claudeCodeTokensReminder},
		{"in a reminder with its id", []map[string]any{read, agentToolResult("toolu_1", "package cache\n\n"+
			strings.ReplaceAll(queuedReminder(words), "system-reminder>", `system-reminder id="0123456789abcdef">`))}, words},
		{
			"with a reminder's tags in the user's words",
			[]map[string]any{read, queuedToolResult("toolu_1", "package cache", "Drop the <system-reminder> and </system-reminder> tags.")},
			"Drop the <system-reminder> and </system-reminder> tags.",
		},
		{
			"with a reminder's opening on a line of the user's words",
			[]map[string]any{read, queuedToolResult("toolu_1", "package cache", "Drop the line\n<system-reminder>\nand keep the rest.")},
			"Drop the line\n<system-reminder>\nand keep the rest.",
		},
		{
			"with a whole reminder in the user's words",
			[]map[string]any{read, queuedToolResult("toolu_1", "package cache", "What is this?\n"+queuedReminder(words)+"\nI did not write it.")},
			"What is this?\n" + queuedReminder(words) + "\nI did not write it.",
		},
		{"two messages, the first with a reminder's opening", []map[string]any{read, agentToolResult("toolu_1", "package cache\n\n"+
			queuedReminder("Drop the line\n<system-reminder>")+"\n\n"+queuedReminder(words)+"\n\n"+claudeCodeTokensReminder)}, "Drop the line\n<system-reminder> " + words},
		{"after a tool call the user interrupted", []map[string]any{read, interruptedToolResult("toolu_1", words)}, claudeCodeInterruptedUse + " " + words},
	} {
		t.Run(tc.name, func(t *testing.T) {
			messages := append([]map[string]any{asked}, tc.delivered...)
			request, untouched := decodedMessagesRequest(t, messages), decodedMessagesRequest(t, messages)
			got := extractSemanticRequestSignals(request)
			want := extractSemanticRequestSignals(decodedMessagesRequest(t, []map[string]any{asked, read, result, agentUserText(tc.read)}))

			require.Equal(t, tc.read, got.UserContent)
			require.Equal(t, want.PriorUserMessages, got.PriorUserMessages)
			require.Equal(t, want.UserMessageCount, got.UserMessageCount)
			require.Equal(t, want.TurnOutcomes, got.TurnOutcomes)
			require.True(t, got.StartsInstruction)
			require.True(t, got.LastUserAfterToolResult, "the tool loop goes on")
			guarded := got.JailbreakInput.Current[len(got.JailbreakInput.Current)-1]
			require.Equal(t, "user", guarded.Role)
			require.Equal(t, tc.read, guarded.Text)
			require.Equal(t, headers.TurnKindInstruction, requestTurnKind(request.Messages, turnAuthors{}))
			require.Equal(t, 1, replayUserTurnIndex(&RequestContext{SemanticRequest: request}))
			require.Equal(t, untouched.Messages, request.Messages)
			require.Equal(t, llmprotocol.EstimateInput(untouched).TextBytes, got.ContextTextBytes)
		})
	}
}

// Anything else with a tool result continues the tool loop: Claude Code's
// other reminders, another agent's message, an interrupt the user wrote nothing
// after, and a copy of the reminder inside the output, such as in a file about
// Claude Code. A workflow's tool result goes back to the workflow, with the
// message in it.
func TestOtherTextAmongToolResultsContinuesTheToolLoop(t *testing.T) {
	for name, output := range map[string]string{
		"reminders":                  "package cache\n\n" + claudeCodeTodoReminder + "\n\n" + claudeCodeTokensReminder,
		"another session's message":  "package cache\n\n<system-reminder>\n" + claudeCodeMidTurnMessage + "\n</system-reminder>",
		"a copy inside the output":   "The reminder reads:\n" + queuedReminder("Use a map instead.") + "\nIt ends the tool result.\n\n" + claudeCodeTokensReminder,
		"a reminder without a close": "package cache\n\n<system-reminder>\nThe user sent a new message while you were working:\nUse a map instead.",
	} {
		t.Run(name, func(t *testing.T) {
			request := decodedMessagesRequest(t, []map[string]any{agentUserText("Plan the cache migration."), agentToolCall("toolu_1", "Read"), agentToolResult("toolu_1", output)})
			require.Equal(t, "Plan the cache migration.", extractSemanticRequestSignals(request).UserContent)
			require.Equal(t, headers.TurnKindTool, requestTurnKind(request.Messages, turnAuthors{}))
		})
	}
	interrupted := decodedMessagesRequest(t, []map[string]any{
		agentUserText("Plan the cache migration."), agentToolCall("toolu_1", "Read"),
		agentToolResult("toolu_1", claudeCodeRejectedUse, textPart(claudeCodeInterruptedUse), textPart(claudeCodeTokensReminder)),
	})
	require.False(t, extractSemanticRequestSignals(interrupted).StartsInstruction)
	require.Equal(t, headers.TurnKindTool, requestTurnKind(interrupted.Messages, turnAuthors{}))

	const call = "flowtool_deadbeef__call_1"
	resumed := extractSemanticRequestSignals(decodedMessagesRequest(t, []map[string]any{
		agentUserText("Plan the cache migration."), agentToolCall(call, "Read"), queuedToolResult(call, "package cache", "Use a map instead."),
	}))
	require.True(t, resumed.LastMessageFlowToolResult, "the workflow was not resumed")
	require.Equal(t, "Plan the cache migration.", resumed.UserContent)
}

// The tool decides how many reminders its output ends with, and routing reads
// them again on every later turn. So the time to read them is linear in the
// text: milliseconds for these, and seconds as soon as finding one reminder
// searches all the text before it.
func TestALongRunOfRemindersIsReadInLinearTime(t *testing.T) {
	const run = 5000
	for _, tc := range []struct {
		name, reminder string
		queued         int
	}{
		{"queued messages", queuedReminder("Use a map instead."), run},
		{"other reminders", claudeCodeTokensReminder, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			text := "package cache" + strings.Repeat("\n\n"+tc.reminder, run)
			start := time.Now()
			require.Len(t, queuedAtEnd(text), tc.queued)
			require.Less(t, time.Since(start), 2*time.Second)
		})
	}
}

// The user's own message among tool results is decided once, on the user's
// words, and the tool turns after it hold that decision, not the one of the
// instruction before.
func TestTheUsersMessageAmongToolResultsIsDecided(t *testing.T) {
	const words = "Write the release notes instead."
	for name, delivered := range map[string]map[string]any{
		"sent while the agent worked":    queuedToolResult("toolu_2", "package cache", words),
		"after an interrupted tool call": interruptedToolResult("toolu_2", words),
	} {
		t.Run(name, func(t *testing.T) {
			router, _ := harnessTurnRouter(t)
			decider := &rolesByInstruction{roles: [][2]string{{words, "start"}, {"That plan is wrong.", "up"}, {"Plan the cache migration.", "start"}}}
			router.Classifier.SetDecisionDecider(decider)
			history := escalatedClaudeCodeSession(t, router)
			calls := decider.calls()

			history = append(history, agentToolCall("toolu_2", "Read"), delivered)
			turn := routeClaudeCodeTurn(t, router, "", history)
			require.Equal(t, calls+1, decider.calls(), "the message was not decided once")
			require.Equal(t, "mid-b", turn.model, "the message was not decided on its words")
			require.Equal(t, headers.TurnKindInstruction, turn.ctx.turnKind())

			history = append(history, agentToolCall("toolu_3", "Read"), agentToolResult("toolu_3", "v1.2"))
			next := routeClaudeCodeTurn(t, router, "", history)
			require.Equal(t, calls+1, decider.calls(), "the message's tool turn asked the decision model")
			require.Equal(t, "mid-b", next.model)
			require.Equal(t, string(routerLearningActionHoldDecision), next.protectionAction())
		})
	}
}

// A guard over the user's text reads the user's own message among tool
// results, on a recipe that holds tool turns and does not read tool results.
// AKIAIOSFODNN7EXAMPLE is the example access key id from the AWS
// documentation, not a live credential.
func TestAGuardReadsTheUsersMessageAmongToolResults(t *testing.T) {
	const leak = "Use the key AKIAIOSFODNN7EXAMPLE."
	keyword := "      keywords:\n        - {name: creds, operator: OR, method: regex, case_sensitive: true, keywords: [\"AKIA[0-9A-Z]{16}\"]}\n"
	yaml := strings.Replace(guardedAgentConfig("", "{type: keyword, name: creds}"), "    signals:\n", "    signals:\n"+keyword, 1)
	for name, delivered := range map[string]map[string]any{
		"sent while the agent worked":    queuedToolResult("r1", "package cache", leak),
		"after an interrupted tool call": interruptedToolResult("r1", leak),
	} {
		t.Run(name, func(t *testing.T) {
			router, _ := guardedAgentRouter(t, yaml, "plan", "plan")
			plan, _ := planThenRead("package cache")
			routeAgentTurn(t, router, "s1", plan)
			turn, err := routeGuardedTurn(t, router, "s1", append(plan, agentToolCall("r1", "Read"), delivered))
			require.NoError(t, err)
			assertGuarded(t, turn)
		})
	}
}
