package extproc

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// The main agent's message to a subagent as Claude Code 2.1.284 delivers it
// in the subagent's conversation, and a teammate's message to another
// teammate. The words are made up.
const (
	claudeCodeLeadMessage   = "The coordinator sent a message while you were working:\nEFFORTSTART also cover the tests.\nAddress this before completing your current task."
	claudeCodePeerTeammate  = "<teammate-message teammate_id=\"researcher\" summary=\"found it\">\nThe bug is in Evict.\n</teammate-message>"
	claudeCodeLeadTeammate2 = "<teammate-message teammate_id=\"team-lead\" color=\"blue\" summary=\"next\">\nTake the docs task next.\n</teammate-message>"
)

// In a subagent's conversation the main agent plays the user's part: its
// later messages are the subagent's instructions, however Claude Code frames
// them, while a nested subagent's hand-back, a peer's message and the
// harness's own turns stay the harness's. The main conversation reads the
// same texts as before.
func TestTheMainAgentsMessagesAreASubagentsInstructions(t *testing.T) {
	asked := agentUserText("Find every caller of Evict.")
	answered := agentAssistantText("Found three.")
	for _, tc := range []struct {
		name           string
		turn           map[string]any
		main, subagent string
	}{
		{"the task prompt", agentUserText("Find every caller of Evict."), headers.TurnKindInstruction, headers.TurnKindInstruction},
		{"the main agent's message", agentUserText(claudeCodeLeadMessage), headers.TurnKindAgentMessage, headers.TurnKindInstruction},
		{"the main agent's message in a reminder", agentUserText("<system-reminder>\n" + claudeCodeLeadMessage + "\n</system-reminder>"), headers.TurnKindAgentMessage, headers.TurnKindInstruction},
		{"the main agent's message beside a reminder", claudeCodeUserParts(claudeCodeTodoReminder, claudeCodeLeadMessage), headers.TurnKindAgentMessage, headers.TurnKindInstruction},
		{"the team lead's message", agentUserText(claudeCodeTeammateMessage), headers.TurnKindAgentMessage, headers.TurnKindInstruction},
		{"the team lead's message with its summary", agentUserText(claudeCodeLeadTeammate2), headers.TurnKindAgentMessage, headers.TurnKindInstruction},
		{"a teammate's message", agentUserText(claudeCodePeerTeammate), headers.TurnKindAgentMessage, headers.TurnKindAgentMessage},
		{"a nested subagent's hand-back", agentUserText(claudeCodeHandBack), headers.TurnKindAgentMessage, headers.TurnKindAgentMessage},
		{"another session's message", agentUserText(claudeCodeMidTurnMessage), headers.TurnKindAgentMessage, headers.TurnKindAgentMessage},
		{"a peer session's message", agentUserText(claudeCodePeerMessage), headers.TurnKindAgentMessage, headers.TurnKindAgentMessage},
		{"a reminder alone", agentUserText(claudeCodeTodoReminder), headers.TurnKindContext, headers.TurnKindContext},
		{"a background task's notification", agentUserText(claudeCodeTaskNotification), headers.TurnKindContext, headers.TurnKindContext},
		{"a tool result", agentToolResult("toolu_1", "package cache"), headers.TurnKindTool, headers.TurnKindTool},
	} {
		t.Run(tc.name, func(t *testing.T) {
			messages := []map[string]any{asked, answered, tc.turn}
			if tc.main == headers.TurnKindTool {
				messages = []map[string]any{asked, agentToolCall("toolu_1", "Read"), tc.turn}
			}
			body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": messages})
			request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
			require.NoError(t, err)
			require.Equal(t, tc.main, requestTurnKind(request.Messages, turnAuthors{}), "in the main conversation")
			require.Equal(t, tc.subagent, requestTurnKind(request.Messages, turnAuthors{subagent: true}), "in a subagent's conversation")
		})
	}
}

// A request is a subagent's when protection reads an agent for it: Claude
// Code's agent id with or without its type, a Codex child thread, an OpenCode
// child session. Each routes in a session of its own: the session and its
// agent, apart from the main conversation's. A Codex root thread, whose id is
// the session's, is the main conversation.
func TestEachSubagentRoutesInASessionOfItsOwn(t *testing.T) {
	recipe := &config.RoutingRecipe{Name: "agent"}
	request := func(session string, header map[string]string) *RequestContext {
		ctx := &RequestContext{Headers: header, SessionID: session}
		ctx.Routing.SelectRecipe(recipe)
		return ctx
	}
	main := sessiontelemetry.RoutingSessionKey("agent", "s1")
	for _, tc := range []struct {
		name   string
		header map[string]string
		agent  string
	}{
		{"a Claude Code main agent", map[string]string{headers.XClaudeCodeSessionID: "s1"}, ""},
		{"a Claude Code subagent", map[string]string{headers.XClaudeCodeSessionID: "s1", headers.XClaudeCodeAgentID: "a1"}, "a1"},
		{"a typed Claude Code subagent", map[string]string{headers.XClaudeCodeSessionID: "s1", headers.XClaudeCodeAgentID: "a2", headers.XClaudeCodeAgentType: "Explore"}, "a2"},
		{"a Codex root thread", map[string]string{headers.CodexSessionID: "s1", headers.CodexThreadID: "s1"}, ""},
		{"a Codex child thread", map[string]string{headers.CodexSessionID: "s1", headers.CodexThreadID: "t7", headers.XOpenAISubagent: "collab_spawn"}, "t7"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := request("s1", tc.header)
			require.Equal(t, tc.agent, ctx.requestAgentID())
			want := main
			if tc.agent != "" {
				want = sessiontelemetry.RoutingSessionKey("agent", "s1", "agent", tc.agent)
			}
			require.Equal(t, want, routingSessionStateKey(ctx))
			for _, class := range []string{config.AgentRequestClassCompaction, config.AgentRequestClassAuxiliary} {
				ctx.requestClassHint = class
				parts := []string{"s1"}
				if tc.agent != "" {
					parts = append(parts, "agent", tc.agent)
				}
				side := sessiontelemetry.RoutingSessionKey("agent", append(parts, "class", class)...)
				require.Equal(t, side, routingSessionStateKey(ctx))
				require.NotEqual(t, want, side)
			}
		})
	}

	child := request("child-session", map[string]string{headers.UserAgent: "opencode/1.19.0", headers.XSessionID: "child-session", headers.XParentSessionID: "parent-session"})
	require.Equal(t, "child-session", child.requestAgentID())
	require.Equal(t, sessiontelemetry.RoutingSessionKey("agent", "child-session", "agent", "child-session"), routingSessionStateKey(child))
}

// claudeCodeAgents sends a Claude Code session's requests the way Claude Code
// 2.1.284 sends them: one session id on every request, and a subagent's own
// id and type on the subagent's.
type claudeCodeAgents struct {
	h       *servedModelHarness
	session string
}

func (s claudeCodeAgents) send(t *testing.T, agentID string, messages []map[string]any) servedCall {
	t.Helper()
	body, err := json.Marshal(map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 2048, "messages": messages,
		"tools": []map[string]any{{"name": "Read", "input_schema": map[string]any{"type": "object"}}},
	})
	require.NoError(t, err)
	header := []routing.HeaderField{{Name: headers.XClaudeCodeSessionID, Value: s.session}}
	if agentID != "" {
		header = append(header, routing.HeaderField{Name: headers.XClaudeCodeAgentID, Value: agentID},
			routing.HeaderField{Name: headers.XClaudeCodeAgentType, Value: "general-purpose"})
	}
	call := s.h.send(t, "/v1/messages", string(body), header...)
	require.Equal(t, 200, call.status)
	return call
}

// requireRoutedOn checks a call's model, effort, ladder move and turn kind,
// as the response and its Replay record name them.
func requireRoutedOn(t *testing.T, call servedCall, model, effort, move, kind string) {
	t.Helper()
	require.Equal(t, model, call.header.Get(headers.VSRSelectedModel))
	require.Equal(t, effort, call.header.Get(headers.VSRSelectedReasoningEffort))
	require.Equal(t, move, call.header.Get(headers.VSRLadderMove))
	require.Equal(t, kind, call.header.Get(headers.VSRTurnKind))
	require.Equal(t, kind, call.record.TurnKind)
}

// Served through the gateway's path, as AutoMix runs protection: a
// subagent's task prompt and the main agent's later message to it are
// decided as its instructions, each from the subagent's own words, and its
// tool turns hold its own decision. The subagent routes in a session of its
// own: it starts from no model of the main conversation's, and the main
// conversation keeps its model, its hold of the hand-back and the step its
// next instruction moves from.
func TestASubagentsInstructionsAreDecidedInASessionOfItsOwn(t *testing.T) {
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	agents := claudeCodeAgents{h: newServedModelHarness(t, withEffortLadder(""), withConversationHold), session: "subagents"}
	mainSession := sessiontelemetry.RoutingSessionKey("agent", "subagents")
	agentSession := sessiontelemetry.RoutingSessionKey("agent", "subagents", "agent", "a1")
	lastModel := func(key string) string {
		model, _ := sessiontelemetry.GetLastModel(key)
		return model
	}

	main := []map[string]any{agentUserText("EFFORTSTART plan the migration")}
	agents.send(t, "", main)
	main = append(main, agentAssistantText("Here is the plan."), agentUserText("EFFORTUP that is wrong"))
	requireRoutedOn(t, agents.send(t, "", main), "effort-claude", "high", headers.LadderMoveEffortUp, headers.TurnKindInstruction)
	main = append(main, agentToolCall("toolu_1", "Agent"), agentToolResult("toolu_1", "Started agent a1 in the background."))
	requireRoutedOn(t, agents.send(t, "", main), "effort-claude", "high", headers.LadderMoveHold, headers.TurnKindTool)

	task := []map[string]any{agentUserText("EFFORTGPT find every caller of Evict")}
	first := agents.send(t, "a1", task)
	requireRoutedOn(t, first, "effort-gpt", "high", headers.LadderMoveFresh, headers.TurnKindInstruction)
	require.NotNil(t, first.record.Agent)
	require.NotEmpty(t, first.record.Agent.ID, "Replay names the subagent")
	require.Equal(t, replaySessionActionEstablishBaseline, first.record.RouteDiagnostics.SessionAction, "the subagent took the main conversation's model")
	require.Equal(t, "effort-claude", lastModel(mainSession), "the subagent moved the main conversation's model")
	require.Equal(t, "effort-gpt", lastModel(agentSession))

	task = append(task, agentToolCall("toolu_a", "Read"), agentToolResult("toolu_a", "package cache"))
	requireRoutedOn(t, agents.send(t, "a1", task), "effort-gpt", "high", headers.LadderMoveHold, headers.TurnKindTool)

	task = append(task, agentAssistantText("Found three callers."), agentUserText(claudeCodeLeadMessage))
	told := agents.send(t, "a1", task)
	requireRoutedOn(t, told, "effort-claude", "medium", headers.LadderMoveFresh, headers.TurnKindInstruction)
	require.NotEqual(t, selectionMethodHoldDecision, told.record.SelectionMethod, "the main agent's message was held")
	require.NotEmpty(t, told.record.Agent.ID)
	require.Equal(t, "effort-claude", lastModel(agentSession))

	main = append(main, agentAssistantText("A subagent is on it."), agentUserText(claudeCodeHandBack))
	handBack := agents.send(t, "", main)
	requireRoutedOn(t, handBack, "effort-claude", "high", headers.LadderMoveHold, headers.TurnKindAgentMessage)
	require.Equal(t, replaySessionActionHardLock, handBack.record.RouteDiagnostics.SessionAction)
	require.True(t, handBack.record.Agent == nil || handBack.record.Agent.ID == "", "the main agent's request named a subagent")

	main = append(main, agentAssistantText("Done."), agentUserText("EFFORTUP still wrong"))
	next := agents.send(t, "", main)
	requireRoutedOn(t, next, "effort-gpt", "high", headers.LadderMoveModelUp, headers.TurnKindInstruction)
	require.Equal(t, "effort-gpt", lastModel(mainSession))
	require.Equal(t, "effort-claude", lastModel(agentSession), "the main conversation moved the subagent's model")
}
