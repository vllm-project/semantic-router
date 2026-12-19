package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// protectionSessionID is the session id protection keys on and the header it
// came from: identity.headers.session when configured, else the session id
// the request pins, else the session a supported harness sends. An OpenCode
// subagent's call belongs to the session that spawned it unless the request
// pins one in x-vsr-session-id. Antigravity names its session in its system
// prompt, so no header carries it.
func protectionSessionID(ctx *RequestContext, cfg config.RouterLearningProtectionConfig) (string, string) {
	if cfg.HeaderName("session") == "" {
		if sessionID, header := pinnedSessionID(ctx); sessionID != "" {
			if parent, _ := openCodeSubagentSessions(ctx); parent != "" && header != headers.VSRSessionID {
				_, parentHeader := openCodeParentSession(ctx)
				return parent, parentHeader
			}
			return sessionID, header
		}
		if sessionID := antigravitySession(ctx); sessionID != "" {
			return sessionID, ""
		}
	}
	return protectionIdentityHeader(ctx, cfg, "session", ctx.AgentTurn.SessionID)
}

// protectionAgentID is the agent id protection keys on and the header it came
// from: identity.headers.agent when configured, else the agent a supported
// harness sends, a Claude Code subagent's id, a Codex thread's, an OpenCode
// subagent's child session or an Antigravity subagent's own conversation,
// which no header carries. A Codex thread whose id is its session-id is the
// root thread, the main conversation, and names no agent, also when the
// request pins a session.
func protectionAgentID(ctx *RequestContext, cfg config.RouterLearningProtectionConfig) (string, string) {
	agentID, header := protectionIdentityHeader(ctx, cfg, "agent", ctx.AgentTurn.ThreadID)
	if header == headers.CodexThreadID || header == headers.XCodexTurnMetadata {
		codexSessionID := strings.TrimSpace(headerValueCI(ctx, headers.CodexSessionID))
		if agentID == codexSessionID || agentID == ctx.AgentTurn.SessionID {
			return "", header
		}
	}
	if agentID == "" && cfg.HeaderName("agent") == "" {
		if _, child := openCodeSubagentSessions(ctx); child != "" {
			_, childHeader := openCodeSession(ctx)
			return child, childHeader
		}
		if child := antigravitySubagent(ctx); child != "" {
			return child, ""
		}
	}
	return agentID, header
}

// resolveResponseThreadObservationKey scopes selection observations to the
// configured thread on stateless Responses calls. Read the raw configured
// agent header here: the root Codex thread can equal the session ID, which
// Protection and Replay represent as the main agent without a child ID.
func (r *OpenAIRouter) resolveResponseThreadObservationKey(ctx *RequestContext) string {
	if r.Config == nil || !ctx.ResponseObjectState.CarriesWholeConversation() || requestBypassesRouting(ctx) {
		return ""
	}
	cfg := r.Config.RouterLearning.Protection
	if cfg.HeaderName("agent") == "" {
		return ""
	}
	sessionID, _ := protectionSessionID(ctx, cfg)
	threadID, _ := protectionIdentityHeader(ctx, cfg, "agent", "")
	parts := []string{sessionID, threadID}
	if class := protectionSideRequestClass(ctx); class != "" {
		parts = append(parts, "class", class)
	}
	return sessionKey(ctx, ctx.Routing.RecipeName(), parts...)
}

// codexConversationThread is the thread a Codex request names, which is its
// conversation, and where it came from: thread-id, else the thread of its turn
// metadata. A thread outlives the compactions that rewrite a conversation's
// start. A Responses request that continues stored state names none.
func codexConversationThread(ctx *RequestContext) (string, string) {
	if ctx == nil || (ctx.ResponseObjectState != nil && !ctx.ResponseObjectState.CarriesWholeConversation()) {
		return "", ""
	}
	if thread := strings.TrimSpace(headerValueCI(ctx, headers.CodexThreadID)); thread != "" {
		return thread, headers.CodexThreadID
	}
	if thread := strings.TrimSpace(ctx.AgentTurn.ThreadID); thread != "" {
		return thread, headers.XCodexTurnMetadata
	}
	return "", ""
}

// protectionSideRequestClass is the class of a side request, such as a
// compaction or an auxiliary call that names the session's title: any class
// but main and the subagent classes, whose requests name their agent. Claude
// Code names it in a header; an OpenCode, Codex, OpenClaw or Antigravity call
// shows it (openCodeRequestClass, codexRequestClass, openClawRequestClass,
// antigravityRequestClass). A side request is held under a key of its own
// beside its agent's, so it neither sets nor moves the model that agent is
// held on, nor becomes the conversation a compaction continues.
func protectionSideRequestClass(ctx *RequestContext) string {
	class := boundedHeader(ctx, headers.XClaudeCodeRequestClass)
	if class == "" {
		switch requestHarness(ctx) {
		case config.AgentHarnessOpenCode:
			class = openCodeRequestClass(ctx.SemanticRequest, false)
		case config.AgentHarnessCodex:
			class = codexRequestClass(ctx, false)
		case config.AgentHarnessOpenClaw:
			class = openClawRequestClass(ctx.SemanticRequest, false)
		case config.AgentHarnessAntigravity:
			class = antigravityRequestClass(ctx.SemanticRequest, false)
		}
	}
	switch class {
	case "", config.AgentRequestClassMain, config.AgentRequestClassSubagent, config.AgentRequestClassWorkflow:
		return ""
	default:
		return class
	}
}

// protectionIdentityHeader reads key's id from the first identity header that
// carries one. A configured header is reported even when the request lacks
// it. With none configured, the id Codex's turn metadata carries comes last:
// Codex sends the same ids in its headers.
func protectionIdentityHeader(ctx *RequestContext, cfg config.RouterLearningProtectionConfig, key, codexTurnID string) (string, string) {
	for _, header := range cfg.IdentityHeaderNames(key) {
		if id := strings.TrimSpace(headerValueCI(ctx, header)); id != "" {
			return id, header
		}
	}
	if configured := cfg.HeaderName(key); configured != "" {
		return "", configured
	}
	if codexTurnID != "" {
		return codexTurnID, headers.XCodexTurnMetadata
	}
	return "", ""
}
