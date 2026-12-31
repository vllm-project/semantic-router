package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"regexp"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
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
	// request a request from a new start can continue it. A conversation that
	// waits for its tools is continued whenever they end.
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
// and the reply to it left it.
type conversationInFlight struct {
	// Key is the conversation's protection memory key.
	Key string `json:"k"`
	// Instruction is the digest of the instruction in flight.
	Instruction string `json:"i,omitempty"`
	// At is when that request came, or a reply that changed Waits, in unix
	// milliseconds.
	At int64 `json:"t"`
	// Waits says that the reply called tools, which may run for hours.
	Waits bool `json:"w,omitempty"`
}

// compactionContinuity is the memory key a request's conversation resolved
// to, from the key its start gives.
type compactionContinuity struct {
	derived, key string
	// continuation marks the first request of a compacted conversation when
	// it carries the instruction in flight again.
	continuation bool
	// turn is the user turn of the instruction whose tool call the request
	// answers, when the call led to its loop (newestLoopCall), and calls the
	// scope its reply's own calls are remembered in.
	turn  int
	calls string
	// inFlight is the note of the session's conversation in flight, which is
	// kept in the scope session. It is nil for a request that leaves none.
	inFlight *conversationInFlight
	session  string
}

// continuesCompaction reports whether the request is the first of a
// compacted conversation and carries its instruction in flight again.
func (ctx *RequestContext) continuesCompaction() bool {
	return ctx != nil && ctx.compactionContinuity != nil && ctx.compactionContinuity.continuation
}

// continueConversation keys identity on the conversation the request goes on
// with when its client rewrote the history that keys it
// (continuedConversation). A Codex thread keeps its key, and the request that
// goes on from its summary continues the thread's instruction in flight. A side
// request continues nothing, and without protection, or for a request that
// names its model, there is no state to go on with.
func (r *OpenAIRouter) continueConversation(ctx *RequestContext, identity *routerLearningIdentity) {
	if r.Config == nil || !r.Config.RouterLearning.Enabled || !r.Config.RouterLearning.Protection.EffectiveEnabled() {
		return
	}
	if continuesCodexCompaction(ctx, identity) || continuesAntigravityCompaction(ctx, identity) {
		if ctx.compactionContinuity == nil {
			logging.ComponentEvent("extproc", "compaction_continued", map[string]interface{}{
				"request_id": ctx.RequestID,
				"harness":    requestHarness(ctx),
				"resent":     true,
			})
		}
		ctx.compactionContinuity = &compactionContinuity{
			derived: identity.memoryKey, key: identity.memoryKey, continuation: true, calls: loopCallScope(ctx, identity),
		}
		return
	}
	if ctx == nil || ctx.LooperRequest || ctx.Hop != nil || identity.sideClass != "" || requestBypassesRouting(ctx) {
		return
	}
	if resolved := ctx.compactionContinuity; resolved == nil || resolved.derived != identity.memoryKey {
		ctx.compactionContinuity = r.continuedConversation(ctx, identity)
	}
	identity.memoryKey = ctx.compactionContinuity.key
}

// continuedConversation resolves the conversation of a request. When
// protection has state for the turn the request shows under its own key,
// nothing more is asked. Else a turn of a loop goes on with the loop its newest
// tool call belongs to (followLoopCall), and a request from a start the session
// does not know with the conversation that start continues (followStart). It
// also records the session's conversation in flight, for the main requests of
// the harnesses whose compactions the Router knows
// (compactionContinuityApplies).
func (r *OpenAIRouter) continuedConversation(ctx *RequestContext, identity *routerLearningIdentity) *compactionContinuity {
	resolved := &compactionContinuity{derived: identity.memoryKey, key: identity.memoryKey, calls: loopCallScope(ctx, identity)}
	known, current := r.knowsConversation(ctx, resolved.derived)
	if !current && !r.followLoopCall(ctx, identity, resolved) && !known {
		r.followStart(ctx, identity, resolved)
	}
	if compactionContinuityApplies(ctx, identity) && ctx.learningPreview == nil {
		resolved.session = compactionContinuityScope(ctx, identity.sessionID)
		resolved.inFlight = r.noteConversationInFlight(ctx, resolved)
	}
	return resolved
}

// noteConversationInFlight notes the conversation of a main request as its
// session's in flight, and returns the note. The steps of a loop leave it as it
// is: the conversation waits for its tools until a reply calls none
// (noteToolsInFlight).
func (r *OpenAIRouter) noteConversationInFlight(ctx *RequestContext, resolved *compactionContinuity) *conversationInFlight {
	now, ttl := time.Now(), r.sessionMemoTTL()
	conversation := conversationInFlight{
		Key: resolved.key, Instruction: instructionDigest(instructionInFlight(ctx.SemanticRequest)), At: now.UnixMilli(),
	}
	if ctx.turnKind() == headers.TurnKindTool {
		entry, _ := routerCompactionContinuity.get(sessionMemoKey{scope: resolved.session, id: "conversation"}, ttl, now)
		var noted conversationInFlight
		_ = json.Unmarshal([]byte(entry.value), &noted)
		if noted == (conversationInFlight{Key: conversation.Key, Instruction: conversation.Instruction, At: noted.At, Waits: true}) {
			return &noted
		}
	}
	recordConversationInFlight(resolved.session, conversation, ttl, now)
	return &conversation
}

// noteToolsInFlight has the note of the conversation in flight say whether the
// reply to its request called tools.
func (r *OpenAIRouter) noteToolsInFlight(continuity *compactionContinuity, called bool) {
	if continuity.inFlight == nil || continuity.inFlight.Waits == called {
		return
	}
	now := time.Now()
	continuity.inFlight.Waits, continuity.inFlight.At = called, now.UnixMilli()
	recordConversationInFlight(continuity.session, *continuity.inFlight, r.sessionMemoTTL(), now)
}

// followStart has a request go on with the conversation its start continues:
// the one an earlier request from it was found to go on with, or, for a main
// request that shows its client's sign of a compaction, the session's
// conversation in flight.
func (r *OpenAIRouter) followStart(ctx *RequestContext, identity *routerLearningIdentity, resolved *compactionContinuity) {
	now, ttl, start := time.Now(), r.sessionMemoTTL(), continuedStartKey(ctx, identity.sessionID, resolved.derived)
	continued, found := readContinuedStart(start, ttl, now)
	switch {
	case continued != "":
		resolved.key = continued
		return
	case found:
		// The histories of two conversations were rewritten to start alike.
		// The newest tool call in this one says whose it is.
		if loop, ok := r.newestLoopCall(ctx, resolved.calls); ok {
			resolved.key = loop.Key
		}
		return
	case !compactionContinuityApplies(ctx, identity):
		return
	}
	previous, ok := conversationInFlightOf(start.scope, ttl, now)
	if !ok || previous.Key == resolved.derived || !previous.Waits && now.Sub(time.UnixMilli(previous.At)) > compactionContinuityWindow {
		return
	}
	continues, resent := compactionSign(ctx, previous)
	if !continues {
		return
	}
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

// continuedStartKey is where a session keeps the conversation that the start
// behind derived, a memory key, continues.
func continuedStartKey(ctx *RequestContext, sessionID, derived string) sessionMemoKey {
	return sessionMemoKey{scope: compactionContinuityScope(ctx, sessionID), id: "start\x00" + derived}
}

// readContinuedStart reads the conversation a start continues, on whichever
// Router that was found. It is "" when two conversations came to start alike.
func readContinuedStart(start sessionMemoKey, ttl time.Duration, now time.Time) (string, bool) {
	entry, ok := routerCompactionContinuity.getLatest(start, ttl, now, storedFirst)
	return entry.value, ok
}

// keepContinuedStart remembers that start continues the conversation of key,
// so the next instruction from that start does too.
func keepContinuedStart(start sessionMemoKey, key string, ttl time.Duration, now time.Time) {
	switch known, found := routerCompactionContinuity.get(start, ttl, now); {
	case !found:
		routerCompactionContinuity.put(start, key, "", ttl, now)
	case known.value != "" && known.value != key:
		routerCompactionContinuity.put(start, "", "", ttl, now)
	}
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
