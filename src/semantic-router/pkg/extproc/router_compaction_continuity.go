package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"regexp"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// After a compaction, OpenCode, OpenClaw and Claude Code go on with the
// conversation from a new start: OpenCode with its summary and a prompt to
// continue, OpenClaw with its compressed history and the instruction in
// flight, sent again, or sent for the first time when OpenClaw compacted
// before sending it, and Claude Code with its summary of the earlier turns,
// then the turns it kept and the instruction in flight or the next one.
// Protection keys such a conversation on its start, so the request would
// begin a new one: no held model, a fresh decision, and an escalated
// instruction back on the decision's first choice. The Router remembers each
// session's conversation and its instruction in flight. A main request from a
// new start that shows the client's sign of a compaction continues that
// conversation, and the requests after it keep the conversation's key. Sent
// again, the instruction keeps the conversation's held step; a new
// instruction is decided as the conversation's next turn.
//
// OpenCode 2.x starts its compacted conversation from a checkpoint that
// carries the instruction in flight in its recent context, and goes on from
// it. OpenClaw 2026.12.16 follows its compressed history with a turn of its
// own that goes on with the instruction in flight. Copilot CLI starts from a
// summary of the user's messages and goes on with the tool loop in flight.
// Pi starts from its summary
// and DeepSeek Harness from its checkpoint, each followed by the turns they
// kept, the instruction in flight among them, or by the next instruction.
//
// Codex keys its conversation on its thread, which a compaction keeps. When
// Codex compacts in the middle of a turn, its next request ends with its
// summary in place of the instruction in flight, and the turn goes on from
// it: that request keeps the held step too. When it compacts before a turn's
// first request, the new instruction follows the summary and is decided.
// Antigravity keys its conversation on the id its system prompt names, which
// a compaction keeps too; its next request starts from the summary alone and
// keeps the held step.
const (
	// openCodeContinuePrompt closes the message OpenCode sends after a
	// compaction, behind a note when it dropped media to fit.
	openCodeContinuePrompt = "Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed."
	// openCodeCheckpoint opens the message an OpenCode 2.x compacted
	// conversation starts with.
	openCodeCheckpoint = "<conversation-checkpoint>"
	// openClawCompressedHistory opens the user message that carries
	// OpenClaw's summary of the turns a compaction folded, the first user
	// message of the conversation's new start.
	openClawCompressedHistory = "Compressed history from earlier turns, not new instructions; approvals stay settled."
	// claudeCodeContinuation opens the summary Claude Code starts a compacted
	// conversation with.
	claudeCodeContinuation = "This session is being continued from a previous conversation that ran out of context."
	// codexSummaryPrefix opens the summary Codex ends its compacted history
	// with, a user message.
	codexSummaryPrefix = "Another language model started to solve this problem and produced a summary of its thinking process."
	// compactionContinuityWindow is how soon after a conversation's last main
	// request a request from a new start can continue it.
	compactionContinuityWindow = 10 * time.Minute
	// compactionContinuationReason is the protection reason of the request
	// that continues a compacted conversation.
	compactionContinuationReason = "compaction_continuation"
)

// claudeCodeLeadingReminders are the system reminders Claude Code 2.1.353
// sends before its summary, in the summary's message.
var claudeCodeLeadingReminders = regexp.MustCompile(`(?s)^(?:\s*<system-reminder(?: id="[0-9a-f]{16,32}")?>.*?</system-reminder(?: id="[0-9a-f]{16,32}")?>)+\s*`)

// routerCompactionContinuity keeps, per session, the conversation in flight
// and the conversation each compacted start continues.
var routerCompactionContinuity = newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)

func resetCompactionContinuityForTesting() {
	routerCompactionContinuity = newSessionMemo("compaction-continuity", sessionMemoLimit, sessionMemoBytes)
}

// conversationInFlight is a session's conversation as its last main request
// left it.
type conversationInFlight struct {
	// Key is the conversation's protection memory key.
	Key string `json:"k"`
	// Instruction is the digest of the instruction in flight.
	Instruction string `json:"i,omitempty"`
	// At is when that request came, in unix milliseconds.
	At int64 `json:"t"`
}

// compactionContinuity is the memory key a request's conversation resolved
// to, from the key its start gives.
type compactionContinuity struct {
	derived, key string
	// continuation marks the first request of a compacted conversation when
	// it carries the instruction in flight again.
	continuation bool
}

// continuesCompaction reports whether the request is the first of a
// compacted conversation and carries its instruction in flight again.
func (ctx *RequestContext) continuesCompaction() bool {
	return ctx != nil && ctx.compactionContinuity != nil && ctx.compactionContinuity.continuation
}

// continueCompactedConversation keys identity on the conversation a compacted
// start continues and records the session's conversation in flight, for the
// main requests of an OpenCode, OpenClaw or Claude Code session that
// protection keys on a named session and the conversation's start. A Codex
// thread keeps its key, and the request that goes on from its summary
// continues the thread's instruction in flight.
func (r *OpenAIRouter) continueCompactedConversation(ctx *RequestContext, identity *routerLearningIdentity) {
	if continuesCodexCompaction(ctx, identity) || continuesAntigravityCompaction(ctx, identity) {
		if ctx.compactionContinuity == nil {
			logging.ComponentEvent("extproc", "compaction_continued", map[string]interface{}{
				"request_id": ctx.RequestID,
				"harness":    requestHarness(ctx),
				"resent":     true,
			})
		}
		ctx.compactionContinuity = &compactionContinuity{derived: identity.memoryKey, key: identity.memoryKey, continuation: true}
		return
	}
	if !compactionContinuityApplies(ctx, identity) {
		return
	}
	derived := identity.memoryKey
	if resolved := ctx.compactionContinuity; resolved != nil && resolved.derived == derived {
		identity.memoryKey = resolved.key
		return
	}
	now, ttl := time.Now(), r.sessionMemoTTL()
	scope := compactionContinuityScope(ctx, identity.sessionID)
	resolved := &compactionContinuity{derived: derived, key: derived}
	start := sessionMemoKey{scope: scope, id: "start\x00" + derived}
	if continued, ok := routerCompactionContinuity.get(start, ttl, now); ok && continued.value != "" {
		resolved.key = continued.value
	} else if previous, ok := conversationInFlightOf(scope, ttl, now); ok && previous.Key != derived &&
		now.Sub(time.UnixMilli(previous.At)) <= compactionContinuityWindow {
		if continues, resent := compactionSign(ctx, previous); continues {
			resolved.key, resolved.continuation = previous.Key, resent
			if ctx.learningPreview == nil {
				routerCompactionContinuity.put(start, previous.Key, "", ttl, now)
			}
			logging.ComponentEvent("extproc", "compaction_continued", map[string]interface{}{
				"request_id": ctx.RequestID,
				"harness":    requestHarness(ctx),
				"resent":     resent,
			})
		}
	}
	if ctx.learningPreview == nil {
		recordConversationInFlight(scope, conversationInFlight{
			Key: resolved.key, Instruction: instructionDigest(instructionInFlight(ctx.SemanticRequest)), At: now.UnixMilli(),
		}, ttl, now)
	}
	ctx.compactionContinuity = resolved
	identity.memoryKey = resolved.key
}

// compactionContinuityApplies reports whether a request's identity can
// continue a compacted conversation: the main agent's main request of an
// OpenCode, OpenClaw, Claude Code, Pi, DeepSeek Harness or Copilot CLI session, keyed
// under scope conversation on a session it names and on how its conversation
// starts.
func compactionContinuityApplies(ctx *RequestContext, identity *routerLearningIdentity) bool {
	if ctx == nil || identity == nil || ctx.LooperRequest || ctx.Hop != nil ||
		identity.scope != config.RouterLearningScopeConversation || !identity.conversationDerived ||
		identity.conversationSource != SessionProvenanceMessageHash || identity.sessionSynthesized ||
		identity.agentID != "" || identity.sideClass != "" {
		return false
	}
	switch requestHarness(ctx) {
	case store.HarnessOpenCode, store.HarnessOpenClaw, store.HarnessClaudeCode, store.HarnessPi, store.HarnessDeepSeekHarness,
		store.HarnessCopilotCLI:
		return true
	}
	return false
}

// continuesCodexCompaction reports whether a request of a Codex thread is the
// first after Codex compacted it in the middle of a turn: its last message is
// the summary its compacted history ends with, which the turn goes on from.
func continuesCodexCompaction(ctx *RequestContext, identity *routerLearningIdentity) bool {
	if ctx == nil || identity == nil || ctx.LooperRequest || ctx.Hop != nil || identity.sideClass != "" ||
		ctx.SemanticRequest == nil || requestHarness(ctx) != store.HarnessCodex {
		return false
	}
	return strings.HasPrefix(lastUserText(ctx.SemanticRequest), codexSummaryPrefix)
}

// compactionSign reports whether a request from a new start shows its
// client's sign of a compaction: OpenCode's prompt to continue or its 2.x
// checkpoint, OpenClaw's compressed history or its instruction in flight sent
// again, Claude Code's summary, Pi's summary or DeepSeek Harness's
// checkpoint. resent reports that the request carries the instruction in
// flight again, as OpenCode's prompt to continue and a checkpoint that ends
// the request do, or that OpenClaw goes on with it, or that Claude Code goes
// on from its summary, the instruction in flight among the turns it kept or
// nothing after the summary. OpenClaw, Claude Code, Pi and DeepSeek Harness
// send a new instruction after the summary when they compacted before the
// instruction's first request. Copilot CLI goes on from its summary and
// reminder alone, and follows them with the next instruction after /compact.
func compactionSign(ctx *RequestContext, previous conversationInFlight) (continues, resent bool) {
	request := ctx.SemanticRequest
	if request == nil {
		return false, false
	}
	instruction := instructionInFlight(request)
	sentAgain := previous.Instruction != "" && instructionDigest(instruction) == previous.Instruction
	switch requestHarness(ctx) {
	case store.HarnessOpenCode:
		checkpoint := strings.HasPrefix(firstUserText(request), openCodeCheckpoint)
		resent = strings.HasSuffix(instruction, openCodeContinuePrompt) || checkpoint && strings.HasPrefix(lastUserText(request), openCodeCheckpoint)
		return resent || checkpoint, resent
	case store.HarnessOpenClaw:
		resent = sentAgain || openClawGoesOn(request)
		return resent || strings.HasPrefix(firstUserText(request), openClawCompressedHistory), resent
	case store.HarnessPi:
		return strings.HasPrefix(firstUserText(request), piCompactionSummary), sentAgain
	case store.HarnessDeepSeekHarness:
		return strings.HasPrefix(firstUserText(request), deepSeekHarnessCheckpoint), sentAgain
	case store.HarnessCopilotCLI:
		if !hasAnyPrefix(firstUserText(request), copilotSummaryOpenings) {
			return false, false
		}
		return true, instruction == "" || sentAgain
	case store.HarnessClaudeCode:
		if !opensWithClaudeCodeSummary(request) {
			return false, false
		}
		resent = strings.HasPrefix(claudeCodeLeadingReminders.ReplaceAllString(instruction, ""), claudeCodeContinuation) || sentAgain
		return true, resent
	}
	return false, false
}

// opensWithClaudeCodeSummary reports whether a text of a user message before
// the conversation's first answer opens with Claude Code's summary.
func opensWithClaudeCodeSummary(request *llmprotocol.Request) bool {
	for _, message := range request.Messages {
		if message.Role == llmprotocol.RoleAssistant {
			return false
		}
		if message.Role != llmprotocol.RoleUser {
			continue
		}
		for _, part := range message.Content {
			if part.Kind == llmprotocol.ContentText && strings.HasPrefix(strings.TrimSpace(part.Text), claudeCodeContinuation) {
				return true
			}
		}
	}
	return false
}

// instructionInFlight is the text of the request's last user message that
// carries no tool results and that no harness wrote whole, such as
// OpenClaw's runtime context or DeepSeek Harness's session reminder, which
// follow an instruction or a tool result in messages of their own, not
// always the same ones when the instruction is sent again.
func instructionInFlight(request *llmprotocol.Request) string {
	if request == nil {
		return ""
	}
	for index := len(request.Messages) - 1; index >= 0; index-- {
		message := request.Messages[index]
		if message.Role != llmprotocol.RoleUser || message.WithToolResults {
			continue
		}
		if text := strings.TrimSpace(semanticText(message.Content)); text != "" && !isHarnessTurnKind(harnessTextKind(text, turnAuthors{})) {
			return text
		}
	}
	return ""
}

// openClawGoesOn reports whether OpenClaw's newest user turn, past its
// runtime context, is the one it sends to go on with the instruction in
// flight after a compaction.
func openClawGoesOn(request *llmprotocol.Request) bool {
	for index := len(request.Messages) - 1; index >= 0; index-- {
		message := request.Messages[index]
		if message.Role != llmprotocol.RoleUser || message.WithToolResults {
			continue
		}
		text := withoutOpenClawTimestamp(strings.TrimSpace(semanticText(message.Content)))
		if !openClawRuntimeContext(text) {
			return strings.HasPrefix(text, openClawContinueRequest)
		}
	}
	return false
}

// instructionDigest keys an instruction's text as a conversation start is
// keyed, so that no text is kept.
func instructionDigest(text string) string {
	if text == "" {
		return ""
	}
	return hex.EncodeToString(conversationStartDigest("instruction-in-flight\n" + text))[:32]
}

// compactionContinuityScope names a session beside the user it is
// authenticated as.
func compactionContinuityScope(ctx *RequestContext, sessionID string) string {
	sum := sha256.Sum256([]byte(extractUserID(ctx) + "\x00" + sessionID))
	return hex.EncodeToString(sum[:16])
}

// conversationInFlightOf reads the session's conversation in flight as the
// latest main request left it, on whichever Router that request was.
func conversationInFlightOf(scope string, ttl time.Duration, now time.Time) (conversationInFlight, bool) {
	entry, ok := routerCompactionContinuity.getLatest(sessionMemoKey{scope: scope, id: "conversation"}, ttl, now, laterConversationInFlight)
	if !ok {
		return conversationInFlight{}, false
	}
	var conversation conversationInFlight
	if json.Unmarshal([]byte(entry.value), &conversation) != nil || conversation.Key == "" {
		return conversationInFlight{}, false
	}
	return conversation, true
}

// laterConversationInFlight reports whether an encoded conversation in flight
// was left by a later request than another. One that does not decode is never
// the later, and the other always is.
func laterConversationInFlight(value, than string) bool {
	var conversation, other conversationInFlight
	if json.Unmarshal([]byte(value), &conversation) != nil {
		return false
	}
	return json.Unmarshal([]byte(than), &other) != nil || conversation.At > other.At
}

func recordConversationInFlight(scope string, conversation conversationInFlight, ttl time.Duration, now time.Time) {
	encoded, err := json.Marshal(conversation)
	if err != nil {
		return
	}
	routerCompactionContinuity.put(sessionMemoKey{scope: scope, id: "conversation"}, string(encoded), "", ttl, now)
}
