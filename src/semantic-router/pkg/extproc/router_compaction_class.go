package extproc

import (
	"regexp"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Codex and OpenClaw mark no request class either. Codex compacts with a
// tool-less call whose last user message is its built-in checkpoint prompt,
// and names its title thread in its turn metadata. OpenClaw compacted with a
// tool-less call whose system prompt is Pi's summarization prompt until
// 2026.12.16, which compacts in the conversation itself, with its tools:
// its last user message asks for the session's context checkpoint. Before
// it compacts, OpenClaw runs a memory flush: a turn of its own, with tools
// to write the session's memory files, whose instruction is its built-in
// flush prompt, not the user's.
const (
	codexCompactionPrompt     = "You are performing a CONTEXT CHECKPOINT COMPACTION."
	openClawMemoryFlushPrompt = "Pre-compaction memory flush."
	openClawCheckpointRequest = "Write the context checkpoint for this session now."
)

// openClawTimestamp is the minute OpenClaw puts before a user message it
// sends, such as [Sun 2026-12-20 17:34 UTC].
var openClawTimestamp = regexp.MustCompile(`^\[[A-Z][a-z]{2} \d{4}-\d{2}-\d{2} \d{2}:\d{2}(?::\d{2})?(?: [A-Za-z][A-Za-z0-9+:-]{0,8})?\] `)

// codexRequestClass is the class of a Codex call: auxiliary for its title
// thread, compaction for its checkpoint, else subagent or main by its thread.
func codexRequestClass(ctx *RequestContext, subagent bool) string {
	if ctx.AgentTurn.ThreadSource == codexThreadSourceTitle {
		return config.AgentRequestClassAuxiliary
	}
	if request := ctx.SemanticRequest; request != nil && len(request.Tools) == 0 &&
		strings.HasPrefix(lastUserText(request), codexCompactionPrompt) {
		return config.AgentRequestClassCompaction
	}
	return mainOrSubagent(subagent)
}

// openClawRequestClass is the class of an OpenClaw call: compaction for its
// summary of the session, its context checkpoint, and the memory flush
// before them, tool turns included, else subagent or main.
func openClawRequestClass(request *llmprotocol.Request, subagent bool) string {
	if request == nil {
		return mainOrSubagent(subagent)
	}
	if (len(request.Tools) == 0 && strings.HasPrefix(leadingInstructionText(request), contextSummarizationPrompt)) ||
		strings.HasPrefix(instructionInFlight(request), openClawMemoryFlushPrompt) ||
		strings.HasPrefix(withoutOpenClawTimestamp(lastUserText(request)), openClawCheckpointRequest) {
		return config.AgentRequestClassCompaction
	}
	return mainOrSubagent(subagent)
}

// withoutOpenClawTimestamp is text without the minute OpenClaw puts before it.
func withoutOpenClawTimestamp(text string) string {
	return strings.TrimPrefix(text, openClawTimestamp.FindString(text))
}

func mainOrSubagent(subagent bool) string {
	if subagent {
		return config.AgentRequestClassSubagent
	}
	return config.AgentRequestClassMain
}

// lastUserText is the text of a request's last message when a user wrote it.
func lastUserText(request *llmprotocol.Request) string {
	if len(request.Messages) == 0 {
		return ""
	}
	last := request.Messages[len(request.Messages)-1]
	if last.Role != llmprotocol.RoleUser {
		return ""
	}
	return strings.TrimSpace(semanticText(last.Content))
}
