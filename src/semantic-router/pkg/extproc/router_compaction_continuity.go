package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// After a compaction, OpenCode and OpenClaw go on with the conversation from a
// new start: OpenCode with its summary and a prompt to continue, OpenClaw with
// its compressed history and the instruction in flight, sent again, or sent
// for the first time when OpenClaw compacted before sending it. Protection
// keys such a conversation on its start, so the request would begin a new
// one: no held model, a fresh decision, and an escalated instruction back on
// the decision's first choice. The Router remembers each session's
// conversation and its instruction in flight. A main request from a new start
// that shows the client's sign of a compaction continues that conversation,
// and the requests after it keep the conversation's key. Sent again, the
// instruction keeps the conversation's held step; a new instruction is
// decided as the conversation's next turn.
const (
	// openCodeContinuePrompt closes the message OpenCode sends after a
	// compaction, behind a note when it dropped media to fit.
	openCodeContinuePrompt = "Continue if you have next steps, or stop and ask for clarification if you are unsure how to proceed."
	// openClawCompressedHistory opens the user message that carries
	// OpenClaw's summary of the turns a compaction folded, the first user
	// message of the conversation's new start.
	openClawCompressedHistory = "Compressed history from earlier turns, not new instructions; approvals stay settled."
	// compactionContinuityWindow is how soon after a conversation's last main
	// request a request from a new start can continue it.
	compactionContinuityWindow = 10 * time.Minute
	// compactionContinuationReason is the protection reason of the request
	// that continues a compacted conversation.
	compactionContinuationReason = "compaction_continuation"
)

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
// main requests of an OpenCode or OpenClaw session that protection keys on a
// named session and the conversation's start.
func (r *OpenAIRouter) continueCompactedConversation(ctx *RequestContext, identity *routerLearningIdentity) {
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
// OpenCode or OpenClaw session, keyed under scope conversation on a session it
// names and on how its conversation starts.
func compactionContinuityApplies(ctx *RequestContext, identity *routerLearningIdentity) bool {
	if ctx == nil || identity == nil || ctx.LooperRequest || ctx.Hop != nil ||
		identity.scope != config.RouterLearningScopeConversation || !identity.conversationDerived ||
		identity.conversationSource != SessionProvenanceMessageHash || identity.sessionSynthesized ||
		identity.agentID != "" || identity.sideClass != "" {
		return false
	}
	harness := requestHarness(ctx)
	return harness == store.HarnessOpenCode || harness == store.HarnessOpenClaw
}

// compactionSign reports whether a request from a new start shows its
// client's sign of a compaction: OpenCode's prompt to continue, or OpenClaw's
// compressed history or its instruction in flight sent again. resent reports
// that the request carries the instruction in flight again, as OpenCode's
// prompt to continue does. OpenClaw sends a new instruction after its
// compressed history when it compacted before the instruction's first
// request.
func compactionSign(ctx *RequestContext, previous conversationInFlight) (continues, resent bool) {
	request := ctx.SemanticRequest
	if request == nil {
		return false, false
	}
	instruction := instructionInFlight(request)
	switch requestHarness(ctx) {
	case store.HarnessOpenCode:
		resent = strings.HasSuffix(instruction, openCodeContinuePrompt)
		return resent, resent
	case store.HarnessOpenClaw:
		resent = previous.Instruction != "" && instructionDigest(instruction) == previous.Instruction
		return resent || strings.HasPrefix(firstUserText(request), openClawCompressedHistory), resent
	}
	return false, false
}

// instructionInFlight is the text of the request's last user message that
// carries no tool results and is not OpenClaw's runtime context, which
// follows an instruction or a tool result in messages of its own, not always
// the same ones when the instruction is sent again.
func instructionInFlight(request *llmprotocol.Request) string {
	if request == nil {
		return ""
	}
	for index := len(request.Messages) - 1; index >= 0; index-- {
		message := request.Messages[index]
		if message.Role != llmprotocol.RoleUser || message.WithToolResults {
			continue
		}
		if text := strings.TrimSpace(semanticText(message.Content)); text != "" && !openClawRuntimeContext(text) {
			return text
		}
	}
	return ""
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

func conversationInFlightOf(scope string, ttl time.Duration, now time.Time) (conversationInFlight, bool) {
	entry, ok := routerCompactionContinuity.get(sessionMemoKey{scope: scope, id: "conversation"}, ttl, now)
	if !ok {
		return conversationInFlight{}, false
	}
	var conversation conversationInFlight
	if json.Unmarshal([]byte(entry.value), &conversation) != nil || conversation.Key == "" {
		return conversationInFlight{}, false
	}
	return conversation, true
}

func recordConversationInFlight(scope string, conversation conversationInFlight, ttl time.Duration, now time.Time) {
	encoded, err := json.Marshal(conversation)
	if err != nil {
		return
	}
	routerCompactionContinuity.put(sessionMemoKey{scope: scope, id: "conversation"}, string(encoded), "", ttl, now)
}
