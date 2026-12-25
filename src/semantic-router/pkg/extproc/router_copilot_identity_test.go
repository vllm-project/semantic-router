package extproc

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// The headers Copilot CLI 1.0.129 was captured sending to a BYOK provider: its
// User-Agent, its session, and the kind of call when the call opens a user
// turn, belongs to a subagent or compacts the history.
const (
	copilotTestUserAgent = "copilot-agent-runtime/1.0.129"
	copilotTestSession   = "faddfe5b-6d40-4193-8b25-c4583516c732"
)

func copilotHeaders(interaction string) map[string]string {
	h := map[string]string{
		headers.UserAgent:    copilotTestUserAgent,
		copilotSessionHeader: copilotTestSession,
		"x-initiator":        "agent",
	}
	if interaction != "" {
		h[copilotInteractionHeader] = interaction
	}
	return h
}

func copilotCall(t *testing.T) []byte {
	t.Helper()
	body, err := json.Marshal(map[string]any{
		"model": "vllm-sr/auto", "stream": true, "messages": []map[string]any{
			{"role": "system", "content": "You are the GitHub Copilot CLI, a terminal assistant built by GitHub."},
			userTurn("Run cat notes.txt"),
		},
	})
	require.NoError(t, err)
	return body
}

func TestCopilotCLIIsNamedByItsUserAgent(t *testing.T) {
	for name, test := range map[string]struct {
		headers map[string]string
		harness string
	}{
		"copilot cli":              {copilotHeaders(""), config.AgentHarnessCopilotCLI},
		"any case":                 {map[string]string{headers.UserAgent: " Copilot-Agent-Runtime/2.0.0"}, config.AgentHarnessCopilotCLI},
		"another github client":    {map[string]string{headers.UserAgent: "GithubCopilot/1.300.0"}, ""},
		"claude code headers lead": {map[string]string{headers.UserAgent: copilotTestUserAgent, headers.XClaudeCodeSessionID: "s1"}, config.AgentHarnessClaudeCode},
	} {
		t.Run(name, func(t *testing.T) {
			require.Equal(t, test.harness, requestHarness(&RequestContext{Headers: test.headers}))
		})
	}
}

// With no identity headers configured, protection, Replay and the agent signal
// key a Copilot CLI call on the session x-client-session-id names, and a
// subagent's call as the one agent its subagents share; its compaction is the
// compaction class. A pinned session still wins, a configured session header
// replaces Copilot CLI's, and another client's x-client-session-id names nothing.
func TestCopilotCLIIdentityWithoutConfig(t *testing.T) {
	pinned := copilotHeaders(copilotSubagentInteraction)
	pinned[headers.VSRSessionID] = "pinned"
	tooLong := copilotHeaders("")
	tooLong[copilotSessionHeader] = strings.Repeat("a", maxHeaderSessionBytes+1)
	for _, tc := range []struct {
		name    string
		headers map[string]string
		named   string
		session string
		agent   string
		class   string
	}{
		{name: "a user turn", headers: copilotHeaders("conversation-user"), session: copilotTestSession, class: config.AgentRequestClassMain},
		{name: "a tool loop's next call", headers: copilotHeaders(""), session: copilotTestSession, class: config.AgentRequestClassMain},
		{name: "subagent", headers: copilotHeaders(copilotSubagentInteraction), session: copilotTestSession, agent: copilotSubagentAgent, class: config.AgentRequestClassSubagent},
		{name: "compaction", headers: copilotHeaders(copilotCompactionInteraction), session: copilotTestSession, class: config.AgentRequestClassCompaction},
		{name: "a pinned session comes first", headers: pinned, session: "pinned", agent: copilotSubagentAgent, class: config.AgentRequestClassSubagent},
		{name: "a configured session header replaces it", headers: copilotHeaders(""), named: "x-team-session", class: config.AgentRequestClassMain},
		{name: "a session too long to be one", headers: tooLong, class: config.AgentRequestClassMain},
		{name: "another client", headers: map[string]string{copilotSessionHeader: "s", copilotInteractionHeader: copilotSubagentInteraction}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &config.RouterConfig{}
			cfg.RouterLearning.Protection.Scope = config.RouterLearningScopeSession
			if tc.named != "" {
				named := tc.named
				cfg.RouterLearning.Protection.Identity.Headers.Session = &named
			}
			r := &OpenAIRouter{Config: cfg}
			ctx := antigravityContext(t, &OpenAIRouter{Config: reviewEntrypointConfig()}, tc.headers, copilotCall(t))
			sessionID, _ := protectionSessionID(ctx, cfg.RouterLearning.Protection)
			agentID, _ := protectionAgentID(ctx, cfg.RouterLearning.Protection)
			require.Equal(t, tc.session, sessionID)
			require.Equal(t, tc.agent, agentID)
			facts := agentFacts(ctx, cfg.RouterLearning.Protection)
			require.Equal(t, tc.class, facts.RequestClass)
			if tc.agent != "" {
				require.Equal(t, config.AgentRoleSubagent, facts.Role)
			}
			if tc.named == "" && tc.session != "" {
				record := routerreplay.RoutingRecord{SessionID: "derived-session"}
				r.populateReplayIdentity(&record, ctx)
				require.Equal(t, tc.session, record.SessionID)
			}
		})
	}
}

// The Router pins Copilot CLI's session before the decision, as it pins a
// session header it reads by default, so session-aware selection sees it.
func TestCopilotCLISessionIsPinnedBeforeTheDecision(t *testing.T) {
	ctx := &RequestContext{Headers: copilotHeaders("conversation-user")}
	populatePinnedSessionFromHeaders(ctx)
	require.Equal(t, copilotTestSession, ctx.SessionID)
	require.Equal(t, SessionProvenanceHeader, ctx.SessionProvenance)
	require.Equal(t, copilotSessionHeader, ctx.SessionIDHeader)
	require.Equal(t, store.HarnessCopilotCLI, requestHarness(ctx))

	other := &RequestContext{Headers: map[string]string{copilotSessionHeader: "s"}}
	populatePinnedSessionFromHeaders(other)
	require.Empty(t, other.SessionID)
}

// Cursor's CLI, run as agent-cli-local, calls a provider of your own itself
// and names its chat in x-agent-id, as Cursor CLI 2026.12.15 was captured
// sending; its subagents' calls carry the same id. Cursor's servers send no
// such chat, and another client's x-agent-id names nothing.
func TestCursorCLIIsCursorAndNamesItsChat(t *testing.T) {
	const chat = "01829d6c-fe85-434d-9ae0-6aa0658a0078"
	cli := map[string]string{headers.UserAgent: "Cursor-CLI/2026.12.15-99da7c2 (linux x64)", cursorCLISessionHeader: chat}
	servers := map[string]string{headers.UserAgent: "Cursor/2.6.0", cursorCLISessionHeader: chat}
	other := map[string]string{cursorCLISessionHeader: chat}
	for _, tc := range []struct {
		name    string
		headers map[string]string
		harness string
		session string
	}{
		{name: "cursor cli", headers: cli, harness: store.HarnessCursor, session: chat},
		{name: "cursor's servers", headers: servers, harness: store.HarnessCursor},
		{name: "another client", headers: other},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := &RequestContext{Headers: tc.headers}
			require.Equal(t, tc.harness, requestHarness(ctx))
			session, _ := protectionSessionID(ctx, config.RouterLearningProtectionConfig{})
			require.Equal(t, tc.session, session)
			populatePinnedSessionFromHeaders(ctx)
			require.Equal(t, tc.session, ctx.SessionID)
		})
	}
}

// The turns Copilot CLI writes: its reminders, its notifications and the
// summary a compacted conversation starts from are its own, the date it puts
// before an instruction leaves the instruction the user's, and a user who
// writes about a reminder still gives an instruction.
func TestCopilotCLITurnsItWroteAreHeld(t *testing.T) {
	copilot := turnAuthors{harness: store.HarnessCopilotCLI}
	reminder := "<system_reminder>\n<environment_limitations>\nYou are *not* operating in a sandboxed environment.\n</environment_limitations>\n</system_reminder>"
	for text, want := range map[string]string{
		reminder: headers.TurnKindContext,
		"<system_notification>\nAgent \"note-reader\" (explore) has finished processing and is now idle.\n</system_notification>": headers.TurnKindContext,
		copilotSummaryOpenings[0] + "\n\nHere were the user messages:\n<user_message>\nFix the parser.\n</user_message>":          headers.TurnKindContext,
		copilotSummaryOpenings[1] + "\n\n<summary>\n<overview>Fix the parser.</overview>\n</summary>":                             headers.TurnKindContext,
		"<current_datetime>2026-01-01T12:00:00.000Z</current_datetime>\n\nFix the parser.":                                        headers.TurnKindInstruction,
		"Why does the system_reminder say the sandbox is off? Fix it.":                                                            headers.TurnKindInstruction,
	} {
		require.Equal(t, want, requestTurnKind([]llmprotocol.Message{userText(text)}, copilot), text)
	}
	afterSummary := []llmprotocol.Message{userText(copilotSummaryOpenings[0]), userText(reminder)}
	require.Equal(t, headers.TurnKindContext, requestTurnKind(afterSummary, copilot))
	require.Equal(t, headers.TurnKindInstruction, requestTurnKind(append(afterSummary, userText("Fix the parser.")), copilot),
		"after /compact the next instruction follows the summary")
}
