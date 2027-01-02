package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// A request belongs to one session, and everything the Router keeps for it is
// kept under that one: the step protection holds, the session's last model and
// usage, the provider's tool-call ids and signed reasoning, the circuit
// breaker, masking, sticky tools, memory and Replay. namedSession says which
// session a request names, and settleSession which one it belongs to, named or
// not. No other code reads a session from a request.

// namedSession is the session a request names and the header it is named in:
// the header identity.headers.session configures, else the session the request
// pins, else the one a supported harness sends. Antigravity, OpenClaw and
// DeepSeek Harness name theirs in the request body (harnessDeclaredSession), so
// no header carries it. An OpenCode subagent's call belongs to the session that
// spawned it unless the request pins one in x-vsr-session-id.
func namedSession(ctx *RequestContext, cfg config.RouterLearningProtectionConfig) (string, string) {
	if cfg.HeaderName("session") == "" {
		if sessionID, header := pinnedSessionID(ctx); sessionID != "" {
			if parent, parentHeader, _, _ := openCodeSubagentSessions(ctx); parent != "" && header != headers.VSRSessionID {
				return parent, parentHeader
			}
			return sessionID, header
		}
		if sessionID := harnessDeclaredSession(ctx); sessionID != "" {
			return sessionID, ""
		}
		if sessionID, header := harnessHeaderSession(ctx); sessionID != "" {
			return sessionID, header
		}
	}
	return protectionIdentityHeader(ctx, cfg, "session", ctx.AgentTurn.SessionID)
}

// settleNamedSession gives the request the session it names, and reports
// whether it names one. Protection holds nothing while the header it is told to
// read is missing. The rest of the Router's state goes by the session the
// request names in another way then.
func settleNamedSession(ctx *RequestContext) bool {
	sessionID, header := namedSession(ctx, ctx.protection)
	if sessionID == "" && ctx.protection.HeaderName("session") != "" {
		sessionID, header = namedSession(ctx, config.RouterLearningProtectionConfig{})
	}
	if sessionID == "" {
		return false
	}
	ctx.SessionID, ctx.SessionIDHeader, ctx.SessionProvenance = sessionID, header, SessionProvenanceHeader
	if header == "" {
		ctx.SessionProvenance = SessionProvenanceHarness
	}
	return true
}

// settleSession gives the request the session it belongs to: the one it names,
// else that of the stored Responses chain it continues, else one derived from
// what every request of its conversation repeats.
func settleSession(ctx *RequestContext) {
	if settleNamedSession(ctx) {
		return
	}
	if state := ctx.ResponseObjectState; state != nil && (state.ConversationID != "" || !state.CarriesWholeConversation()) {
		ctx.SessionID, ctx.SessionProvenance, ctx.SessionIDHeader = state.SessionTrackingID, SessionProvenanceResponseAPI, ""
		return
	}
	if ctx.SessionID != "" {
		return
	}
	if sid := deriveSessionIDFromAnthropicSignals(ctx); sid != "" {
		ctx.SessionID, ctx.SessionProvenance = sid, SessionProvenanceAnthropicPromptCache
		return
	}
	if ctx.SemanticRequest == nil || len(ctx.SemanticRequest.Messages) == 0 {
		setSessionIDFromRequestIDFallback(ctx)
		return
	}
	populateSemanticSessionIDIfNeeded(ctx)
}

// pinnedSessionID is the session id a request pins and the header that
// carries it: x-vsr-session-id, else the first client header
// global.router.headers.session_id_headers accepts. For OpenCode that header
// is x-session-id, read as x-opencode-session-id when the call sends it.
func pinnedSessionID(ctx *RequestContext) (string, string) {
	names := ctx.sessionIDHeaders
	if len(names) == 0 {
		names = config.RouterHeadersConfig{}.SessionIDHeaderNames()
	}
	for _, name := range names {
		if sid := strings.TrimSpace(headerValueCI(ctx, name)); sid != "" {
			if name == headers.XSessionID {
				// OpenCode 2.0.19+ sends its cache-sharing session there.
				if own, header := openCodeSession(ctx); own != "" {
					return own, header
				}
			}
			return sid, name
		}
	}
	return "", ""
}
