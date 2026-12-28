package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// OpenCode names itself in its User-Agent and its session in x-session-id on
// every call. A subagent runs in a child session of its own and sends the
// session that spawned it in x-parent-session-id: OpenCode 2.x sends the
// child's id in x-opencode-session-id, with the parent in x-session-id too,
// and OpenCode 1.x sent the child's id in x-session-id. OpenCode marks
// neither a request class nor a subagent type, so its session-title and
// compaction calls are known only by the built-in instructions they open
// with. OpenCode 1.x made both tool-less calls of their own; OpenCode 2.x
// still titles a session with a tool-less call, but compacts in the
// conversation itself, with its tools and system prompt, asking for the
// summary in the last user message.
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

// openCodeSubagentSessions are the session that spawned an OpenCode
// subagent's session, that child session and the header it came from, all
// empty for a call of the main session or of any other client.
func openCodeSubagentSessions(ctx *RequestContext) (parent, child, childHeader string) {
	if !isOpenCode(ctx) {
		return "", "", ""
	}
	parent = strings.TrimSpace(headerValueCI(ctx, headers.XParentSessionID))
	child, childHeader = strings.TrimSpace(headerValueCI(ctx, headers.XOpenCodeSessionID)), headers.XOpenCodeSessionID
	if child == "" || child == parent {
		child, childHeader = strings.TrimSpace(headerValueCI(ctx, headers.XSessionID)), headers.XSessionID
	}
	if parent == "" || child == "" || parent == child {
		return "", "", ""
	}
	return parent, child, childHeader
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
