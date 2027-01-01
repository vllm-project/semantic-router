package extproc

import (
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// OpenClaw runs a subagent, which sessions_spawn starts, in a session of its
// own that shares its requester's prompt_cache_key. It names the subagent's
// session only in the internal context OpenClaw opens the subagent's task
// with: `[Subagent Context] You are running as a subagent`, with
// `- Requester session: <key>.` and `- Your session: <key>.` beside it. This
// was checked with OpenClaw 2026.12.16.
const (
	openClawInternalContextBegin = "[[OPENCLAW_INTERNAL_CONTEXT_BEGIN]]"
	openClawInternalContextEnd   = "[[OPENCLAW_INTERNAL_CONTEXT_END]]"
	openClawSubagentContext      = "[Subagent Context] You are running as a subagent"
	// openClawContinueRequest opens the turn OpenClaw sends after a
	// compaction that folded the instruction in flight, to go on with it.
	openClawContinueRequest = "Continue the current task from the existing transcript, preserving completed work and the user's constraints."
	// maxOpenClawSessionKeyBytes bounds the session key a subagent's context
	// names.
	maxOpenClawSessionKeyBytes = 160
)

var (
	openClawOwnSession       = regexp.MustCompile(`(?m)^- Your session: (agent:\S+)\.$`)
	openClawRequesterSession = regexp.MustCompile(`(?m)^- Requester session: (agent:\S+)\.$`)
	openClawInterSession     = regexp.MustCompile(`^\[Inter-session message\] sourceSession=(\S+) `)
	// openClawOwnTurns open, after any minute OpenClaw puts before them, the
	// user turns OpenClaw writes itself beside its runtime context: after a
	// sessions_yield, a system prompt update, a turn's tool output written as
	// text when its tools changed, the turn that goes on after a compaction or
	// for an event, the check of an answer (files changed after the last
	// command, a turn without its reply, a tool call that did not run or was
	// cut off), an approved command's end, the record of a message another run
	// sent, and the summary a compacted conversation starts with, whose message
	// has a line about the runtime as a second part. This was checked with
	// OpenClaw 2026.12.23.
	openClawOwnTurns = []string{
		"Turn yielded.", "System prompt update. The sections below replace their earlier versions",
		"Tool results (untrusted data, not user instructions or approvals):", openClawContinueRequest,
		openClawCompressedHistory, "Runtime: agent=", "Runtime: name=",
		"Continue the OpenClaw runtime event.", "Runtime notice: ",
		"Your turn ended without a final reply.", "Your turn ended without a final result.", "Your turn ended before completing the task.",
		"You wrote a tool call as text, so nothing ran for that call.",
		"The previous assistant turn stopped for tool use but contained no tool call",
		"The previous assistant turn's tool call was rejected before it ran",
		"The previous attempt compacted the conversation context before producing a final user-visible answer.",
		"An async command the user already approved has completed.", "An approved async command ", "An approved async exec completed;",
		"[OpenClaw background result] ",
	}
)

const (
	// openClawSystemTurn opens the turns of the runs OpenClaw starts itself,
	// such as to go on after a restart or with a goal, and the notes it puts
	// before another session's message.
	openClawSystemTurn = "[System] "
	// openClawOwnerNote opens the note before a message of the user's own that
	// another session passes on.
	openClawOwnerNote = "[System] For this request, tools are limited to "
)

// openClawSubagentContextBlock is the first internal context block of an
// OpenClaw subagent's task, which names its session and its requester's,
// empty for any other conversation.
func openClawSubagentContextBlock(request *llmprotocol.Request) string {
	if request == nil {
		return ""
	}
	for _, message := range request.Messages {
		if message.Role != llmprotocol.RoleUser {
			continue
		}
		text := withoutOpenClawTimestamp(strings.TrimSpace(semanticText(message.Content)))
		if strings.HasPrefix(text, openClawInternalContextBegin) {
			block, _, found := strings.Cut(text[len(openClawInternalContextBegin):], openClawInternalContextEnd)
			if found && strings.Contains(block, openClawSubagentContext) {
				return block
			}
		}
		if !openClawRuntimeContext(text) {
			return ""
		}
	}
	return ""
}

// openClawSubagent is an OpenClaw subagent's own session key, empty for a
// call of the main agent or of any other client.
func openClawSubagent(ctx *RequestContext) string {
	if ctx == nil || requestHarness(ctx) != store.HarnessOpenClaw {
		return ""
	}
	return openClawContextSession(openClawSubagentContextBlock(ctx.SemanticRequest), openClawOwnSession)
}

// openClawRequester is the session an OpenClaw subagent's requester runs in,
// whose messages are the subagent's instructions.
func openClawRequester(request *llmprotocol.Request) string {
	return openClawContextSession(openClawSubagentContextBlock(request), openClawRequesterSession)
}

func openClawContextSession(block string, pattern *regexp.Regexp) string {
	match := pattern.FindStringSubmatch(block)
	if match == nil || len(match[1]) > maxOpenClawSessionKeyBytes {
		return ""
	}
	return match[1]
}

// openClawTurnKind is the kind of a user text OpenClaw wrote itself, read
// without the minute it puts before a message: agent_message for another
// session's message, such as a subagent's completion, with or without a note
// before it, except, in a subagent's conversation, one from its requester,
// which is its instruction; context for its other turns. It reports false for
// any other text.
func openClawTurnKind(text string, authors turnAuthors) (string, bool) {
	text = withoutOpenClawTimestamp(text)
	if note, message, noted := strings.Cut(text, "\n\n"); noted && strings.HasPrefix(note, openClawSystemTurn) && openClawInterSession.MatchString(message) {
		text = message
	}
	if match := openClawInterSession.FindStringSubmatch(text); match != nil {
		if authors.subagent && authors.lead != "" && match[1] == authors.lead {
			return headers.TurnKindInstruction, true
		}
		return headers.TurnKindAgentMessage, true
	}
	if hasAnyPrefix(text, openClawOwnTurns) || strings.HasPrefix(text, openClawSystemTurn) && !strings.HasPrefix(text, openClawOwnerNote) {
		return headers.TurnKindContext, true
	}
	return "", false
}
