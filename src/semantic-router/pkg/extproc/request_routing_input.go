package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
)

func (r *OpenAIRouter) routingInputSelector() *routinginput.Selector {
	if r == nil || r.Config == nil {
		return nil
	}
	return routinginput.For(r.Config.RoutingInput)
}

// requestSignals are a request's routing facts, read on the user's newest
// instruction: past what the agent's harness wrote, and as routing_input says.
func (r *OpenAIRouter) requestSignals(ctx *RequestContext, request *llmprotocol.Request) *requestSignalSnapshot {
	authors := ctx.turnAuthors()
	return extractSemanticRequestSignalsWith(request, r.routingInputSelector(), &authors)
}

// conversationSummaries open the user message a harness puts in place of the
// turns that a compaction folded, or of a branch that the conversation left.
var conversationSummaries = append([]string{
	codexSummaryPrefix, openCodeCheckpoint, openClawCompressedHistory, antigravityContextSummary, deepSeekHarnessCheckpoint,
	piCompactionSummary, piBranchSummary,
}, copilotSummaryOpenings...)

// messageWriter is who wrote a user message, all of it: the harness when it
// gives no instruction (userMessageTurnKind), such as a notice, a reminder or a
// subagent's report.
func messageWriter(message llmprotocol.Message, authors turnAuthors) routinginput.Writer {
	switch {
	case !isHarnessTurnKind(userMessageTurnKind(message, authors)):
		return routinginput.User
	case hasAnyPrefix(strings.TrimSpace(semanticText(message.Content)), conversationSummaries):
		return routinginput.Summary
	}
	return routinginput.Harness
}

// messageWriterInPreview is messageWriter for the agent a preview names. A
// preview doesn't say which agent leads a subagent.
func messageWriterInPreview(message llmprotocol.Message, agent classification.AgentFacts) routinginput.Writer {
	return messageWriter(message, turnAuthors{harness: agent.Harness, subagent: agent.Role == config.AgentRoleSubagent})
}

// observeRoutingInput counts what the routing text leaves out and logs a request
// that routing_input would have left without routing text, which routes on its
// last user message instead.
func observeRoutingInput(ctx *RequestContext, outcome routinginput.Outcome) {
	metrics.RecordRoutingInputRemovals(outcome.SkippedMessages, outcome.StrippedBlocks)
	if outcome.Fallback {
		requestID := ""
		if ctx != nil {
			requestID = ctx.RequestID
		}
		logging.ComponentEvent("extproc", "routing_input_fallback", map[string]interface{}{
			"request_id":       requestID,
			"skipped_messages": outcome.SkippedMessages,
			"stripped_blocks":  outcome.StrippedBlocks,
			"reason":           "every user message matched routing_input, so routing reads the last one",
		})
	}
}

// givesRoutingText reports whether a message is one the routing text can come
// from. The label a client puts beside a tool result's media is not.
func givesRoutingText(message llmprotocol.Message) bool {
	return message.Role == llmprotocol.RoleUser && !message.ToolResultMedia
}

// routingUserTexts lists a request's user messages as routing_input reads
// them; without authors the user wrote them all.
func routingUserTexts(messages []llmprotocol.Message, authors *turnAuthors) []routinginput.UserText {
	var texts []routinginput.UserText
	for index, message := range messages {
		if !givesRoutingText(message) {
			continue
		}
		text := routinginput.UserText{Index: index, Text: semanticText(message.Content), TextOnly: textOnlyMessage(message)}
		if authors != nil {
			text.Writer = messageWriter(message, *authors)
		}
		texts = append(texts, text)
	}
	return texts
}

// replayPrompt is the prompt a Replay record keeps and its privacy check reads:
// the routing text when it leaves anything out, otherwise the last user message.
func replayPrompt(ctx *RequestContext, request *llmprotocol.Request) string {
	if ctx != nil && ctx.RoutingInput.Changed() {
		return ctx.UserContent
	}
	prompt, _ := extractSemanticPromptAndTools(request)
	return prompt
}

// routedUserMessage returns a user message as routing reads it, with its text
// replaced by the routing text and its other content unchanged, or reports
// that routing skips it.
func routedUserMessage(routing *routinginput.Walk, index int, message llmprotocol.Message) (llmprotocol.Message, bool) {
	text := semanticText(message.Content)
	routed, skipped := routing.UserMessage(index, text, textOnlyMessage(message))
	if skipped || routed == text {
		return message, skipped
	}
	view := message
	view.Content = make([]llmprotocol.Content, 0, len(message.Content)+1)
	if routed != "" {
		view.Content = append(view.Content, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: routed})
	}
	for _, content := range message.Content {
		if content.Kind != llmprotocol.ContentText {
			view.Content = append(view.Content, content)
		}
	}
	return view, false
}

func textOnlyMessage(message llmprotocol.Message) bool {
	for _, content := range message.Content {
		if content.Kind != llmprotocol.ContentText {
			return false
		}
	}
	return true
}
