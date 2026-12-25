package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// OpenCode names itself in its User-Agent and its session on every call. A
// subagent runs in a child session of its own. OpenCode 1.x and 2.0.0 to
// 2.0.18 send the session that spawned it in x-parent-session-id and the
// child's id in x-session-id, which 1.x omits on calls to a provider whose id
// starts with opencode. OpenCode 1.18.34 and later 1.x and 2.0.21+ also send
// x-opencode-session-id and x-opencode-parent-session-id. From 2.0.19
// x-session-id carries the session OpenCode shares a prompt cache with, the
// parent for a child and the source for a fork, so only
// x-opencode-session-id still names the session itself. 2.0.19 and 2.0.20
// send no x-opencode-* header, so their subagents read as the main agent and
// their forks as their source. OpenCode marks neither a request class nor a
// subagent type, so its session-title and compaction calls are known only by
// the built-in instructions they open with. OpenCode 1.x made both tool-less
// calls of their own; OpenCode 2.x still titles a session with a tool-less
// call, but compacts in the conversation itself, with its tools and system
// prompt, asking for the summary in the last user message.
const (
	openCodeUserAgentPrefix       = "opencode/"
	openCodeTitleInstruction      = "You are a title generator."
	openCodeCompactionInstruction = "You are an anchored context summarization assistant"
	// OpenCode 1.19 opens its compaction with this instead.
	openCodeCompactionAgentInstruction = "You are a context summarization agent."
	// OpenCode 2.x opens its title instructions with this.
	openCodeNamingInstruction = "You name conversations so the user can find them later"
)

// openCodeCompactionRequests open the last user message of an OpenCode 2.x
// compaction: the summary request, its retry when the answer missed the
// template, and the update of the checkpoint a compacted conversation starts
// with.
var openCodeCompactionRequests = []string{
	"You MUST summarize the conversation above into a structured summary",
	"The previous response did not fill in the required summary template.",
	"Update the existing checkpoint in the conversation above into one consolidated summary.",
}

func isOpenCode(ctx *RequestContext) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent))), openCodeUserAgentPrefix)
}

// openCodeHeader is the first of an OpenCode call's headers that is set and
// its name.
func openCodeHeader(ctx *RequestContext, names ...string) (string, string) {
	for _, name := range names {
		if value := strings.TrimSpace(headerValueCI(ctx, name)); value != "" {
			return value, name
		}
	}
	return "", ""
}

// openCodeSession is the session an OpenCode call belongs to and the header
// that names it, empty for any other client.
func openCodeSession(ctx *RequestContext) (string, string) {
	if !isOpenCode(ctx) {
		return "", ""
	}
	return openCodeHeader(ctx, headers.XOpenCodeSessionID, headers.XSessionID)
}

// openCodeParentSession is the session that spawned an OpenCode subagent's
// session and the header that names it.
func openCodeParentSession(ctx *RequestContext) (string, string) {
	if !isOpenCode(ctx) {
		return "", ""
	}
	return openCodeHeader(ctx, headers.XOpenCodeParentSessionID, headers.XParentSessionID)
}

// openCodeSubagentSessions are the session that spawned an OpenCode
// subagent's session, that child session and the headers they came from, all
// empty for a call of the main session or of any other client. A call whose
// parent is its own session names no child, as a 2.0.19 or 2.0.20
// subagent's call does.
func openCodeSubagentSessions(ctx *RequestContext) (parent, parentHeader, child, childHeader string) {
	parent, parentHeader = openCodeParentSession(ctx)
	child, childHeader = openCodeSession(ctx)
	if parent == "" || child == "" || parent == child {
		return "", "", "", ""
	}
	return parent, parentHeader, child, childHeader
}

// openCodeRequestClass is the class of an OpenCode call: auxiliary for a
// session title, compaction for a summary of the session, else subagent or
// main by the session it belongs to.
func openCodeRequestClass(request *llmprotocol.Request, subagent bool) string {
	if request == nil {
		return mainOrSubagent(subagent)
	}
	if len(request.Tools) == 0 {
		switch instructions := leadingInstructionText(request); {
		case strings.HasPrefix(instructions, openCodeTitleInstruction), strings.HasPrefix(instructions, openCodeNamingInstruction):
			return config.AgentRequestClassAuxiliary
		case strings.HasPrefix(instructions, openCodeCompactionInstruction),
			strings.HasPrefix(instructions, openCodeCompactionAgentInstruction):
			return config.AgentRequestClassCompaction
		}
	}
	if hasAnyPrefix(lastUserText(request), openCodeCompactionRequests) {
		return config.AgentRequestClassCompaction
	}
	return mainOrSubagent(subagent)
}

// leadingInstructionText is the text a request's first system or developer
// instruction opens with, from its instructions or else from a system message
// at the head of the conversation.
func leadingInstructionText(request *llmprotocol.Request) string {
	for _, block := range request.Instructions {
		if text := strings.TrimSpace(semanticText(block.Content)); text != "" {
			return text
		}
	}
	for _, message := range request.Messages {
		if message.Role != llmprotocol.RoleSystem && message.Role != llmprotocol.RoleDeveloper {
			break
		}
		if text := strings.TrimSpace(semanticText(message.Content)); text != "" {
			return text
		}
	}
	return ""
}

// isOpenCodeTitleRequest reports an OpenCode call asking for its session's
// title.
func isOpenCodeTitleRequest(ctx *RequestContext, request *llmprotocol.Request) bool {
	return isOpenCode(ctx) && openCodeRequestClass(request, false) == config.AgentRequestClassAuxiliary
}
