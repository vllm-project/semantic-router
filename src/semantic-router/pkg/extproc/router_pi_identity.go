package extproc

import (
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Pi, the coding agent, names itself in its User-Agent, such as
// pi/1.10.0 (linux; node/v24.24.0; x64), and its session in x-session-id
// when its provider's compat turns session affinity headers on, as the
// provider `vllm-sr connect pi` writes does. It runs no subagents. It titles
// no session: a session's name is the user's. It compacts, and summarizes a
// conversation branch the user leaves on /tree, with a tool-less call whose
// system prompt is its summarization prompt, the one OpenClaw's compaction
// used before 2026.12.16, and sends that call no session header. Pi writes
// the summaries into the conversation as user messages of its own, and the
// echo of a shell command the user ran with `!` too. This was checked with
// Pi 1.10.0.
const (
	piUserAgentPrefix = "pi/"
	// contextSummarizationPrompt opens the system prompt of Pi's compaction
	// and branch summary calls.
	contextSummarizationPrompt = "You are a context summarization assistant."
	// piCompactionSummary opens the user message that carries the summary of
	// the turns a compaction folded, the first user message of the
	// conversation's new start.
	piCompactionSummary = "The conversation history before this point was compacted into the following summary:"
	// piBranchSummary opens the user message that carries the summary of a
	// branch the conversation came back from.
	piBranchSummary = "The following is a summary of a branch that this conversation came back from:"
)

// piShellEcho is the whole text Pi sends for a shell command the user ran:
// the command, then its output or that there was none, then whether it was
// cancelled, exited with an error or had its output truncated.
var piShellEcho = regexp.MustCompile("(?s)^Ran `[^`\n]+`\n(?:```\n.*\n```|\\(no output\\))(?:\n\n\\(command cancelled\\)|\n\nCommand exited with code -?\\d+)?(?:\n\n\\[Output truncated[^\n]*\\])?$")

func isPi(ctx *RequestContext) bool {
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(headerValueCI(ctx, headers.UserAgent))), piUserAgentPrefix)
}

// piRequestClass is the class of a Pi call: compaction for a summary of the
// conversation or of a branch, else main. Pi runs no subagents.
func piRequestClass(request *llmprotocol.Request, subagent bool) string {
	if request != nil && len(request.Tools) == 0 && strings.HasPrefix(leadingInstructionText(request), contextSummarizationPrompt) {
		return config.AgentRequestClassCompaction
	}
	return mainOrSubagent(subagent)
}

// piTurnKind is the kind of a user text Pi wrote itself: context for a
// compaction's or a branch's summary, command for the echo of a shell
// command the user ran. It reports false for any other text.
func piTurnKind(text string) (string, bool) {
	switch {
	case strings.HasPrefix(text, piCompactionSummary), strings.HasPrefix(text, piBranchSummary):
		return headers.TurnKindContext, true
	case piShellEcho.MatchString(text):
		return headers.TurnKindCommand, true
	}
	return "", false
}
