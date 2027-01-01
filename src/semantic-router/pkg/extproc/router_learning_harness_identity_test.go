package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/codexreview"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// The identity Claude Code 2.1.325 and Codex CLI 0.166.0 send, as captured:
// Claude Code sends x-claude-code-session-id on every request and
// x-claude-code-agent-id on a subagent's; Codex sends session-id and thread-id
// on every request, a root thread its session id as both, and the same ids in
// its turn metadata. With no identity headers configured, protection, Replay
// and Insights read them all, and a Codex root thread is the main
// conversation, not an agent, also in a session the request pins.
func TestProtectionIdentityReadsSupportedHarnessesWithoutConfig(t *testing.T) {
	for _, tc := range []struct {
		name         string
		headers      map[string]string
		turn         codexreview.Turn
		session      string
		agent        string
		agentHeader  string
		insightAgent bool
	}{
		{
			name:    "claude code main conversation",
			headers: map[string]string{"x-claude-code-session-id": "cc-session"},
			session: "cc-session",
		},
		{
			name:    "claude code subagent",
			headers: map[string]string{"x-claude-code-session-id": "cc-session", "x-claude-code-agent-id": "a9a0d9cc"},
			session: "cc-session", agent: "a9a0d9cc", agentHeader: "x-claude-code-agent-id", insightAgent: true,
		},
		{
			name:    "codex root thread",
			headers: map[string]string{"session-id": "cx-session", "thread-id": "cx-session"},
			session: "cx-session", agentHeader: "thread-id",
		},
		{
			name:    "codex subagent thread",
			headers: map[string]string{"session-id": "cx-session", "thread-id": "cx-child"},
			session: "cx-session", agent: "cx-child", agentHeader: "thread-id", insightAgent: true,
		},
		{
			name:    "codex turn metadata alone",
			headers: map[string]string{},
			turn:    codexreview.Turn{SessionID: "cx-session", ThreadID: "cx-child", TurnID: "turn"},
			session: "cx-session", agent: "cx-child", agentHeader: "x-codex-turn-metadata", insightAgent: true,
		},
		{
			name:    "a pinned codex root thread is the main conversation",
			headers: map[string]string{"x-vsr-session-id": "pinned", "session-id": "cx-session", "thread-id": "cx-session"},
			session: "pinned", agentHeader: "thread-id",
		},
		{
			name:    "a pinned codex root thread in turn metadata alone",
			headers: map[string]string{"x-vsr-session-id": "pinned"},
			turn:    codexreview.Turn{SessionID: "cx-session", ThreadID: "cx-session", TurnID: "turn"},
			session: "pinned", agentHeader: "x-codex-turn-metadata",
		},
		{
			name:    "a pinned session comes first",
			headers: map[string]string{"x-vsr-session-id": "pinned", "session-id": "cx-session", "thread-id": "cx-child"},
			session: "pinned", agent: "cx-child", agentHeader: "thread-id", insightAgent: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &config.RouterConfig{}
			cfg.RouterLearning.Protection.Scope = config.RouterLearningScopeSession
			r := &OpenAIRouter{Config: cfg}
			ctx := &RequestContext{Headers: tc.headers, AgentTurn: tc.turn}
			identity, ok := r.protectionIdentity(ctx, cfg.RouterLearning.Protection)
			if !ok || identity.sessionID != tc.session {
				t.Fatalf("session = %q (resolved %v), want %q", identity.sessionID, ok, tc.session)
			}
			if identity.agentID != tc.agent || identity.agentHeader != tc.agentHeader {
				t.Fatalf("agent = %q from %q, want %q from %q", identity.agentID, identity.agentHeader, tc.agent, tc.agentHeader)
			}
			record := routerreplay.RoutingRecord{SessionID: "derived-session"}
			r.populateReplayIdentity(&record, ctx)
			if record.SessionID != tc.session {
				t.Fatalf("replay filed the call under %q, want %q", record.SessionID, tc.session)
			}
			record.SessionPolicy = map[string]interface{}{"identity": newRouterLearningIdentityDiagnostics(identity).toPolicyMap()}
			if got := agentOf(record); (got != "") != tc.insightAgent {
				t.Fatalf("Insights agent = %q, want a subagent %v", got, tc.insightAgent)
			}
		})
	}
}

// Under scope conversation a client that sends x-conversation-id and no
// session id holds that conversation as a session of its own, so its later
// turns find the step the conversation holds; under scope session a
// conversation id alone still names no session.
func TestProtectionIdentityConversationAloneUnderConversationScope(t *testing.T) {
	headers := map[string]string{"x-conversation-id": "chat-7f3a"}
	for _, tc := range []struct {
		scope string
		want  bool
	}{
		{config.RouterLearningScopeConversation, true},
		{config.RouterLearningScopeSession, false},
	} {
		t.Run(tc.scope, func(t *testing.T) {
			cfg := &config.RouterConfig{}
			cfg.RouterLearning.Protection.Scope = tc.scope
			r := &OpenAIRouter{Config: cfg}
			first, ok := r.protectionIdentity(&RequestContext{Headers: headers}, cfg.RouterLearning.Protection)
			if ok != tc.want {
				t.Fatalf("resolved %v (%+v), want %v", ok, first, tc.want)
			}
			if !tc.want {
				return
			}
			if first.sessionID != "chat-7f3a" || first.conversationID != "chat-7f3a" || first.conversationDerived ||
				first.sessionHeader != "x-conversation-id" {
				t.Fatalf("identity = %+v, want the conversation as its own session", first)
			}
			later, _ := r.protectionIdentity(&RequestContext{Headers: headers}, cfg.RouterLearning.Protection)
			other, _ := r.protectionIdentity(&RequestContext{Headers: map[string]string{"x-conversation-id": "chat-9c1e"}}, cfg.RouterLearning.Protection)
			if later.memoryKey != first.memoryKey || other.memoryKey == first.memoryKey {
				t.Fatalf("keys: first %q, later %q, other %q; want one key per conversation", first.memoryKey, later.memoryKey, other.memoryKey)
			}
		})
	}
	cfg := &config.RouterConfig{}
	cfg.RouterLearning.Protection.Scope = config.RouterLearningScopeConversation
	r := &OpenAIRouter{Config: cfg}
	both, ok := r.protectionIdentity(&RequestContext{Headers: map[string]string{"x-session-id": "s-1", "x-conversation-id": "chat-7f3a"}}, cfg.RouterLearning.Protection)
	if !ok || both.sessionID != "s-1" || both.conversationID != "chat-7f3a" {
		t.Fatalf("identity with both = %+v (resolved %v), want session s-1 and conversation chat-7f3a", both, ok)
	}
}

// Configured identity headers replace the defaults: a request is read only
// from the headers the configuration names, whatever harness sent it.
func TestProtectionIdentityConfiguredHeadersReplaceTheDefaults(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.RouterLearning.Protection.Scope = config.RouterLearningScopeSession
	cfg.RouterLearning.Protection.Identity.Headers.Session = stringPtr("x-tenant-session")
	cfg.RouterLearning.Protection.Identity.Headers.Agent = stringPtr("x-tenant-agent")
	r := &OpenAIRouter{Config: cfg}
	harness := map[string]string{
		"x-claude-code-session-id": "cc-session", "x-claude-code-agent-id": "cc-agent",
		"session-id": "cx-session", "thread-id": "cx-child",
	}
	turn := codexreview.Turn{SessionID: "cx-session", ThreadID: "cx-child", TurnID: "turn"}
	if identity, ok := r.protectionIdentity(&RequestContext{Headers: harness, AgentTurn: turn}, cfg.RouterLearning.Protection); ok {
		t.Fatalf("a request without x-tenant-session resolved %+v", identity)
	}
	harness["x-tenant-session"] = "tenant-session"
	identity, ok := r.protectionIdentity(&RequestContext{Headers: harness, AgentTurn: turn}, cfg.RouterLearning.Protection)
	if !ok || identity.sessionID != "tenant-session" || identity.agentID != "" || identity.agentHeader != "x-tenant-agent" {
		t.Fatalf("identity = %+v (resolved %v), want the tenant session and no agent", identity, ok)
	}
}
