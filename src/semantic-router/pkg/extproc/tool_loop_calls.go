package extproc

import (
	"encoding/json"
	"slices"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// A tool loop is known by the tool call it answers. Protection keys a
// conversation its client does not name on how it starts, and holds a loop by
// the user turn it counts. A client that rewrites its history in the middle of
// a loop, such as one that puts a summary in place of its older turns, changes
// both, and the loop would be decided anew as a conversation the Router does
// not know. But every tool result names the call it answers, and the Router
// handed that call to the client. So it remembers which loop each call of a
// reply belongs to, and asks when a tool turn's own start and count do not
// lead to the state of a loop.

// toolLoop is the loop a tool call belongs to: the protection memory key of
// its conversation, and the user turn of its instruction as the session's
// decision counts it (SessionDecisionParams.DecisionTurn).
type toolLoop struct {
	Key  string `json:"k"`
	Turn int    `json:"t"`
}

// routerLoopCalls keeps, per session and agent, the loop of each tool call the
// Router handed the client. An id that two conversations hold, as with a
// provider that numbers its calls, names neither: its value is "".
var routerLoopCalls = newSessionMemo("loop-calls", sessionMemoLimit, sessionMemoBytes)

func resetLoopCallsForTesting() {
	routerLoopCalls = newSessionMemo("loop-calls", sessionMemoLimit, sessionMemoBytes)
}

// loopCallScope is the scope of the calls of the request's session and of the
// agent inside it. It is "" for a side request, whose key is not a loop's to
// follow. A session the Router synthesized from how the conversation starts
// changes with it, so the calls of such a session are its user's.
func loopCallScope(ctx *RequestContext, identity *routerLearningIdentity) string {
	session := identity.sessionID
	if identity.sessionSynthesized {
		session = ""
	}
	if identity.sideClass != "" || session == "" && extractUserID(ctx) == "" {
		return ""
	}
	return compactionContinuityScope(ctx, session+"\x00"+identity.agentID)
}

// loopCallKey is the key of a call by its id as the client holds it, without
// the punctuation some clients strip from the ids they keep.
func loopCallKey(scope, id string) sessionMemoKey {
	return sessionMemoKey{scope: scope, id: strings.Map(func(r rune) rune {
		if r == '_' || r == '-' {
			return -1
		}
		return r
	}, id)}
}

// readLoopCall reads the loop of a call on whichever Router handed it out, and
// whether the session holds the call at all.
func readLoopCall(key sessionMemoKey, ttl time.Duration, now time.Time) (toolLoop, bool) {
	entry, ok := routerLoopCalls.getLatest(key, ttl, now, storedFirst)
	var loop toolLoop
	if entry.value != "" && json.Unmarshal([]byte(entry.value), &loop) != nil {
		return toolLoop{}, false
	}
	return loop, ok
}

// recordLoopCalls remembers the loop of each tool call in a reply the client
// receives, when protection keeps that loop's state.
func (r *OpenAIRouter) recordLoopCalls(ctx *RequestContext, response *llmprotocol.Response) {
	owner, continuity := ctx.committedSessionDecision, ctx.compactionContinuity
	if response == nil || owner == nil || continuity == nil || continuity.calls == "" ||
		owner.SessionID != config.RoutingNamespaceKey(ctx.Routing.RecipeName(), continuity.key) {
		return
	}
	received := *response
	if source, client := responseWireFormats(ctx); client == llmprotocol.AnthropicMessagesV1 {
		received = protocolcodec.AnthropicReplyIdentifiers(source, received)
	}
	loop := toolLoop{Key: continuity.key, Turn: owner.DecisionTurn}
	encoded, err := json.Marshal(loop)
	if err != nil {
		return
	}
	ttl, now := r.sessionMemoTTL(), time.Now()
	for _, items := range append([][]llmprotocol.OutputItem{received.Output}, received.Alternatives...) {
		for _, item := range items {
			for _, content := range item.Content {
				if content.ToolCall == nil || content.ToolCall.ID == "" {
					continue
				}
				key, value := loopCallKey(continuity.calls, content.ToolCall.ID), string(encoded)
				if known, held := readLoopCall(key, ttl, now); held && known.Key != loop.Key {
					value = ""
				}
				routerLoopCalls.put(key, value, "", ttl, now)
			}
		}
	}
}

// newestLoopCall is the loop of the newest tool call in the request's history:
// on a tool turn, the call it answers.
func (r *OpenAIRouter) newestLoopCall(ctx *RequestContext, scope string) (toolLoop, bool) {
	id := newestToolCallID(ctx.SemanticRequest)
	if scope == "" || id == "" {
		return toolLoop{}, false
	}
	loop, _ := readLoopCall(loopCallKey(scope, id), r.sessionMemoTTL(), time.Now())
	return loop, loop.Key != ""
}

// newestToolCallID is the id the newest tool result of the request names, or
// of a call after it that has none.
func newestToolCallID(request *llmprotocol.Request) string {
	if request == nil {
		return ""
	}
	for _, message := range slices.Backward(request.Messages) {
		for _, content := range slices.Backward(message.Content) {
			switch {
			case content.ToolResult != nil && content.ToolResult.CallID != "":
				return content.ToolResult.CallID
			case content.ToolCall != nil && content.ToolCall.ID != "":
				return content.ToolCall.ID
			}
		}
	}
	return ""
}

// followLoopCall has a tool turn go on with the loop whose call it answers, and
// a turn the agent's harness wrote with the loop of the newest call before it,
// as the requests from its start do from then on. It reports whether the
// session knows that loop. An instruction asks for none: it may come with the
// history of a conversation it does not belong to, as a side call of a client
// the Router does not know does. A conversation the client names keeps its key.
func (r *OpenAIRouter) followLoopCall(ctx *RequestContext, identity *routerLearningIdentity, resolved *compactionContinuity) bool {
	if ctx.turnKind() != headers.TurnKindTool && !ctx.harnessTurn() {
		return false
	}
	loop, ok := r.newestLoopCall(ctx, resolved.calls)
	if !ok || loop.Key != resolved.derived && !identity.conversationDerived {
		return false
	}
	resolved.key, resolved.turn = loop.Key, loop.Turn
	if loop.Key != resolved.derived && ctx.learningPreview == nil {
		keepContinuedStart(continuedStartKey(ctx, identity.sessionID, resolved.derived), loop.Key, r.sessionMemoTTL(), time.Now())
	}
	logging.ComponentEvent("extproc", "tool_loop_recognized", map[string]interface{}{
		"request_id": ctx.RequestID,
		"harness":    requestHarness(ctx),
		"new_start":  loop.Key != resolved.derived,
	})
	return true
}

// knowsConversation reports whether protection has state for key, and whether
// that is of the turn the request shows: for a tool turn, state decided at the
// user turn the request counts. Another count means that the client rewrote
// turns away, or that another conversation starts the same way. The shared
// store is asked only for what this Router's own memory does not show.
func (r *OpenAIRouter) knowsConversation(ctx *RequestContext, key string) (known, current bool) {
	owner, turn := config.RoutingNamespaceKey(ctx.Routing.RecipeName(), key), 0
	if ctx.turnKind() == headers.TurnKindTool && ctx.SemanticRequest != nil {
		turn = userTurnIndex(ctx, ctx.SemanticRequest.Messages) + 1
	}
	if ctx.learningPreview == nil {
		if decided, ok := sessiontelemetry.LocalDecisionTurn(owner, time.Now()); ok && (turn == 0 || decided == turn) {
			return true, true
		}
	}
	snapshot, ok := routerSessionSnapshotForKey(ctx, owner)
	return ok, ok && (turn == 0 || snapshot.DecisionTurn == 0 || snapshot.DecisionTurn == turn)
}

// answersInstruction reports whether the tool call the request answers was
// made for the instruction decided at turn, whatever turn the request itself
// counts.
func (ctx *RequestContext) answersInstruction(turn int) bool {
	return ctx.compactionContinuity != nil && turn != 0 && ctx.compactionContinuity.turn == turn
}
