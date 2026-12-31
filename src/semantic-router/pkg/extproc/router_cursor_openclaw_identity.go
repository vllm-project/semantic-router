package extproc

import (
	"encoding/hex"
	"fmt"
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Cursor sends the calls of a custom OpenAI base URL from its servers with
// User-Agent Cursor/<version>. Its desktop's built-in browser carries
// Cursor/<version> inside a browser agent, which is not the harness, so only
// an agent that starts with it counts. Cursor's CLI, run as agent-cli-local
// against a provider of your own, calls it itself with User-Agent
// Cursor-CLI/<version> and names its chat in x-agent-id on every call, a
// subagent's calls included (checked with Cursor CLI 2026.12.15).
const (
	cursorUserAgentPrefix    = "cursor/"
	cursorCLIUserAgentPrefix = "cursor-cli/"
	cursorCLISessionHeader   = headers.XAgentID
)

// OpenClaw sends the generic agent of the OpenAI SDK it calls through, so its
// requests name it in other ways. Since 2026.12.16 its prompt_cache_key does,
// when its model entry turns prompt cache keys on. Its system prompt opens
// with a sentence that names it, behind an HTML comment such as
// <!-- openclaw:attempt:STABLE --> until 2026.12.23. Before 2026.12.16 its
// compaction carried neither: a tool-less call whose system prompt is its
// summary instructions, with its session in prompt_cache_key and that SDK's
// agent.
const (
	openClawInstructionPrefix = "<!-- openclaw:"
	openClawInstructions      = "You are a personal assistant running inside OpenClaw."
	openClawUserAgentPrefix   = "openai/js "
)

// openClawCacheKey is the prompt_cache_key OpenClaw sends since 2026.12.15: a
// hash of the agent, provider, API, base URL, model and auth profile, so the
// agent's conversations share it.
var openClawCacheKey = regexp.MustCompile(`^openclaw-[0-9a-f]{32}$`)

// OpenClaw sends a turn's runtime context, such as its exec sessions and
// subagents, as user messages of its own: after the instruction it sends the
// turn with, and after a tool result. Each opens with one of these, and no
// one wrote it.
var openClawRuntimeContextOpenings = []string{
	"OpenClaw runtime context", "OpenClaw runtime event",
	"<<<BEGIN_OPENCLAW_INTERNAL_CONTEXT>>>", "[[OPENCLAW_INTERNAL_CONTEXT_BEGIN]]",
}

// openClawRuntimeContext reports whether a user message's text is OpenClaw's
// runtime context.
func openClawRuntimeContext(text string) bool {
	for _, opening := range openClawRuntimeContextOpenings {
		if strings.HasPrefix(text, opening) {
			return true
		}
	}
	return false
}

func isCursor(ctx *RequestContext) bool {
	agent := strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent)))
	return strings.HasPrefix(agent, cursorUserAgentPrefix) || strings.HasPrefix(agent, cursorCLIUserAgentPrefix)
}

// cursorCLISession is the chat a Cursor CLI call names in x-agent-id, empty
// for any other client, Cursor's servers included, or a value too long to be one.
func cursorCLISession(ctx *RequestContext) string {
	agent := strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent)))
	if !strings.HasPrefix(agent, cursorCLIUserAgentPrefix) {
		return ""
	}
	session := strings.TrimSpace(headerValueCI(ctx, cursorCLISessionHeader))
	if len(session) > maxHeaderSessionBytes {
		return ""
	}
	return session
}

func isOpenClaw(ctx *RequestContext) bool {
	if ctx == nil || ctx.SemanticRequest == nil {
		return false
	}
	request := ctx.SemanticRequest
	if openClawCacheKey.MatchString(strings.TrimSpace(request.PromptCacheKey)) {
		return true
	}
	instructions := leadingInstructionText(request)
	if strings.HasPrefix(strings.ToLower(instructions), openClawInstructionPrefix) || strings.HasPrefix(instructions, openClawInstructions) {
		return true
	}
	return len(request.Tools) == 0 && strings.HasPrefix(instructions, contextSummarizationPrompt) && openClawSession(ctx) != "" &&
		strings.HasPrefix(strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent))), openClawUserAgentPrefix)
}

// maxOpenClawSessionBytes bounds the session OpenClaw names in its
// prompt_cache_key.
const maxOpenClawSessionBytes = 128

// openClawSession is the session of an OpenClaw call whose model entry turns
// prompt cache keys on. Under an openClawCacheKey it is the one the runtime
// context names, a subagent's being its requester's, else the key itself.
// Before it the key named the session: <session>:<compaction generation> on an
// agent turn and the bare session on a compaction. Empty for any other
// request, or a key too long to be a session id.
func openClawSession(ctx *RequestContext) string {
	if ctx == nil || ctx.SemanticRequest == nil {
		return ""
	}
	key := strings.TrimSpace(ctx.SemanticRequest.PromptCacheKey)
	if openClawCacheKey.MatchString(key) {
		if session := openClawConversationSession(ctx.SemanticRequest); session != "" {
			return "openclaw-" + session
		}
		return key
	}
	session, _, _ := strings.Cut(key, ":")
	if session == "" || len(session) > maxOpenClawSessionBytes {
		return ""
	}
	if strings.HasPrefix(session, "openclaw-") {
		return session
	}
	return "openclaw-" + session
}

// openClawRuntimeSession is the session key the runtime context OpenClaw opens
// a turn with names: `Runtime: agent=main | session=agent:main:main | ...`.
var openClawRuntimeSession = regexp.MustCompile(`(?:^|\s)Runtime: agent=[^|\n]*\| session=(agent:[^\s|]+)`)

// openClawConversationSession is the session key an OpenClaw request names.
func openClawConversationSession(request *llmprotocol.Request) string {
	if requester := openClawRequester(request); requester != "" {
		return requester
	}
	for _, message := range request.Messages {
		if message.Role != llmprotocol.RoleUser {
			continue
		}
		if match := openClawRuntimeSession.FindStringSubmatch(semanticText(message.Content)); match != nil && len(match[1]) <= maxOpenClawSessionKeyBytes {
			return match[1]
		}
	}
	return ""
}

// derivedConversationID is the session Router Replay files a call of a
// harness that names none under. The conversation-start fingerprint reads
// only the first characters of the first user message, and Cursor opens that
// message with the same workspace preamble in every conversation, so this id
// reads the whole first user message, with the start of the system
// instructions, the request's user field and the authenticated tenant, keyed
// as that fingerprint is. Every call of one conversation resends them; only
// the hash is kept, and only Replay, tracing and run budgets read it, never
// protection or routing. A compaction that rewrites the conversation's opening starts a new
// id.
func derivedConversationID(ctx *RequestContext, harness string) string {
	if ctx == nil || ctx.SemanticRequest == nil {
		return ""
	}
	request := ctx.SemanticRequest
	system, user := leadingInstructionText(request), firstUserText(request)
	if system == "" && user == "" {
		return ""
	}
	var encoded strings.Builder
	for _, part := range []string{
		harness, strings.TrimSpace(headerValueCI(ctx, headers.AuthzTenantID)), request.EndUserID,
		leadingRunes(system, conversationStartRunes), user,
	} {
		fmt.Fprintf(&encoded, "%d:%s\n", len(part), part)
	}
	return harness + "-start-" + hex.EncodeToString(conversationStartDigest(encoded.String()))[:16]
}

// firstUserText is the text of a request's first user message.
func firstUserText(request *llmprotocol.Request) string {
	for _, message := range request.Messages {
		if message.Role == llmprotocol.RoleUser {
			return strings.TrimSpace(semanticText(message.Content))
		}
	}
	return ""
}

// requestImageCounts counts the images of a request: in its newest turn, the
// messages after the last assistant message (a picture the user attached or
// a tool returned), and in the messages before it, which a later call of the
// conversation keeps resending.
func requestImageCounts(request *llmprotocol.Request) (turn int, history int) {
	if request == nil {
		return 0, 0
	}
	lastAssistant := -1
	for i, message := range request.Messages {
		if message.Role == llmprotocol.RoleAssistant {
			lastAssistant = i
		}
	}
	for i, message := range request.Messages {
		count := countImages(message.Content)
		if i > lastAssistant {
			turn += count
		} else {
			history += count
		}
	}
	return turn, history
}

func countImages(contents []llmprotocol.Content) int {
	count := 0
	for _, content := range contents {
		switch content.Kind {
		case llmprotocol.ContentImage:
			count++
		case llmprotocol.ContentToolResult:
			if content.ToolResult != nil {
				count += countImages(content.ToolResult.Content)
			}
		}
	}
	return count
}
