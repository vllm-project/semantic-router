package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// Copilot CLI, GitHub's terminal agent, reaches the Router as a bring-your-own-
// key provider. It names itself in its User-Agent, copilot-agent-runtime/<version>,
// and its session in x-client-session-id on every call. x-interaction-type names
// a call's kind: conversation-user opens a user turn, conversation-subagent is a
// call of a subagent its task tool launched, conversation-compaction summarizes
// the history; the other calls of a tool loop carry none. A subagent's calls name
// no id of their own, so its subagents share one agent key beside the main agent.
// This was checked with Copilot CLI 1.0.129.
const (
	copilotUserAgentPrefix       = "copilot-agent-runtime/"
	copilotSessionHeader         = headers.XClientSessionID
	copilotInteractionHeader     = headers.XInteractionType
	copilotSubagentInteraction   = "conversation-subagent"
	copilotCompactionInteraction = "conversation-compaction"
	// copilotSubagentAgent is the agent id Copilot CLI's subagents are held under.
	copilotSubagentAgent = "copilot-subagent"
	// maxHeaderSessionBytes bounds a session a harness names in a header;
	// Copilot CLI's and Cursor CLI's are UUIDs.
	maxHeaderSessionBytes = 128
)

// copilotSummaryOpenings open the summary Copilot CLI starts a compacted
// conversation from, after a compaction mid instruction and after /compact.
var copilotSummaryOpenings = []string{
	"Some of the conversation history has been summarized to free up context.",
	"The conversation history has been summarized to free up context.",
}

func isCopilotCLI(ctx *RequestContext) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent))), copilotUserAgentPrefix)
}

// copilotSession is the session a Copilot CLI call names in
// x-client-session-id, empty for any other client or a value too long to be one.
func copilotSession(ctx *RequestContext) string {
	if !isCopilotCLI(ctx) {
		return ""
	}
	session := strings.TrimSpace(headerValueCI(ctx, copilotSessionHeader))
	if len(session) > maxHeaderSessionBytes {
		return ""
	}
	return session
}

// harnessHeaderSession is the session a harness names in a header of its own,
// which the Router reads for that harness only: Copilot CLI's
// x-client-session-id and Cursor CLI's x-agent-id. Empty for any other client.
func harnessHeaderSession(ctx *RequestContext) (string, string) {
	if session := copilotSession(ctx); session != "" {
		return session, copilotSessionHeader
	}
	if session := cursorCLISession(ctx); session != "" {
		return session, cursorCLISessionHeader
	}
	return "", ""
}

// copilotInteraction is the kind of call x-interaction-type names, lowercased.
func copilotInteraction(ctx *RequestContext) string {
	if !isCopilotCLI(ctx) {
		return ""
	}
	return strings.ToLower(strings.TrimSpace(headerValueCI(ctx, copilotInteractionHeader)))
}

// copilotSubagent is the agent a Copilot CLI subagent's call is held under,
// empty for a call of the main agent or of any other client.
func copilotSubagent(ctx *RequestContext) string {
	if copilotInteraction(ctx) == copilotSubagentInteraction {
		return copilotSubagentAgent
	}
	return ""
}

// copilotRequestClass is the class of a Copilot CLI call: compaction for a
// summary of the history, else subagent or main by the agent it belongs to.
func copilotRequestClass(ctx *RequestContext, subagent bool) string {
	switch {
	case copilotInteraction(ctx) == copilotCompactionInteraction:
		return config.AgentRequestClassCompaction
	case subagent:
		return config.AgentRequestClassSubagent
	default:
		return config.AgentRequestClassMain
	}
}
