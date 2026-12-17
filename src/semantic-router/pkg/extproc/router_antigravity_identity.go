package extproc

import (
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Antigravity, Google's agent (the agy CLI, the Antigravity app and its IDE
// extensions), names itself in its User-Agent, such as
// antigravity/cli/1.5.31 (aidev_client; ...; auth_method=gateway), and sends
// no session header. Its system prompt ends with a <user_information> block
// that names the conversation the call belongs to, "Conversation ID: <id>".
// A subagent runs in a conversation of its own; its <subagent_reminder>
// block names the agent that invoked it,
// `invoked by a caller agent (name: "parent", id: "<id>")`. Its /compact
// call asks for a continuation summary in the conversation's last user
// message. Its TUI titles a new conversation with a call of its own, which
// opens with a title generator's instructions, carries no tools and names no
// conversation. This was checked with agy 1.5.31 on both of its gateway wires.
const (
	antigravityUserAgentPrefix    = "antigravity/"
	antigravityConversationPrefix = "Conversation ID:"
	antigravityCompactionPrompt   = "You have been working on the task described above but have not yet completed it. Write a continuation summary"
	antigravityTitleInstruction   = "You are a conversation title generator."
	// maxAntigravityIDBytes bounds a conversation id; Antigravity's are UUIDs.
	maxAntigravityIDBytes = 64
)

var (
	antigravityIDPattern     = regexp.MustCompile(`^[0-9A-Za-z][0-9A-Za-z_-]*$`)
	antigravityCallerPattern = regexp.MustCompile(`invoked by a caller agent \(name: "[^"\n]*", id: "([^"\n]*)"\)`)
)

func isAntigravity(ctx *RequestContext) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent))), antigravityUserAgentPrefix)
}

// antigravityIdentity is what an Antigravity call names: the conversation it
// belongs to and, for a subagent's call, the conversation of the agent that
// invoked it.
type antigravityIdentity struct {
	conversation string
	caller       string
}

// antigravity is the identity an Antigravity call names, empty for any other
// client. It is taken once, from the request as the client sent it, so that
// later Router edits to the instructions cannot move it.
func (ctx *RequestContext) antigravity() antigravityIdentity {
	if ctx == nil {
		return antigravityIdentity{}
	}
	if !ctx.antigravityTaken && ctx.SemanticRequest != nil {
		ctx.antigravityTaken = true
		if isAntigravity(ctx) {
			ctx.antigravityIdentity = readAntigravityIdentity(leadingInstructionText(ctx.SemanticRequest))
		}
	}
	return ctx.antigravityIdentity
}

// readAntigravityIdentity reads the conversation from the last
// <user_information> block of the instructions and the caller from the last
// <subagent_reminder> block. Antigravity writes both after the rules and
// skills a user adds, so text a user added cannot name another conversation.
func readAntigravityIdentity(instructions string) antigravityIdentity {
	conversation := ""
	for _, line := range strings.Split(lastTaggedBlock(instructions, "user_information"), "\n") {
		if value, ok := strings.CutPrefix(strings.TrimSpace(line), antigravityConversationPrefix); ok {
			conversation = boundedAntigravityID(value)
			break
		}
	}
	if conversation == "" {
		return antigravityIdentity{}
	}
	identity := antigravityIdentity{conversation: conversation}
	if match := antigravityCallerPattern.FindStringSubmatch(lastTaggedBlock(instructions, "subagent_reminder")); match != nil {
		if caller := boundedAntigravityID(match[1]); caller != conversation {
			identity.caller = caller
		}
	}
	return identity
}

// lastTaggedBlock is the text between the last <tag> and the </tag> after it.
func lastTaggedBlock(text, tag string) string {
	open, closing := "<"+tag+">", "</"+tag+">"
	start := strings.LastIndex(text, open)
	if start < 0 {
		return ""
	}
	block, _, found := strings.Cut(text[start+len(open):], closing)
	if !found {
		return ""
	}
	return block
}

func boundedAntigravityID(value string) string {
	value = strings.TrimSpace(value)
	if len(value) > maxAntigravityIDBytes || !antigravityIDPattern.MatchString(value) {
		return ""
	}
	return value
}

// antigravitySession is the session an Antigravity call belongs to: its main
// agent's conversation, which for a subagent's call is its caller's.
func antigravitySession(ctx *RequestContext) string {
	identity := ctx.antigravity()
	session := identity.caller
	if session == "" {
		session = identity.conversation
	}
	if session == "" {
		return ""
	}
	return "antigravity-" + session
}

// antigravitySubagent is a subagent's own conversation, empty for a call of
// the main agent or of any other client.
func antigravitySubagent(ctx *RequestContext) string {
	identity := ctx.antigravity()
	if identity.caller == "" {
		return ""
	}
	return identity.conversation
}

// antigravityRequestClass is the class of an Antigravity call: auxiliary for
// a new conversation's title, compaction for /compact's continuation summary,
// else subagent or main.
func antigravityRequestClass(request *llmprotocol.Request, subagent bool) string {
	if request != nil {
		if len(request.Tools) == 0 && strings.HasPrefix(leadingInstructionText(request), antigravityTitleInstruction) {
			return config.AgentRequestClassAuxiliary
		}
		text := lastUserText(request)
		// The prompt wraps its first sentence; compare it word by word.
		if len(text) > 2*len(antigravityCompactionPrompt) {
			text = text[:2*len(antigravityCompactionPrompt)]
		}
		if strings.HasPrefix(strings.Join(strings.Fields(text), " "), antigravityCompactionPrompt) {
			return config.AgentRequestClassCompaction
		}
	}
	return mainOrSubagent(subagent)
}
