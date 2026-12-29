package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A model signs its reasoning, such as Anthropic's thinking blocks, so that the
// reasoning can come back to it in later turns. The Router keeps a record of
// each block it hands a session's client, and sends a model only what it takes
// back:
//
//   - Another model may refuse the signature: Claude-Fable-5-2 answers an
//     empty 500 to a request whose history holds one thinking block
//     Claude-Opus-5-5 signed. So the blocks of earlier turns that another
//     model signed stay out of a request. The turn in progress keeps its
//     blocks, since a model must find its thinking in the tool loop it is
//     answering, and so do blocks the session does not know.
//   - Claude 5.6 binds each block to the one of its own before it, and answers
//     a 400 when that one is gone from between two others, or when a block is
//     there that was not. A client can bring this about: Claude Code leaves
//     its thinking out of the first request of a resumed session and has it
//     back in the next. So the record says what each reply came after, and a
//     Messages backend gets back the blocks its model had in view. They are
//     also the ones in the prompt the provider has cached.

// routerReasoningSigners keeps, per session, the model that signed each block
// of reasoning and the block of its own before it, by a digest of the block's
// signature.
var routerReasoningSigners = newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)

// reasoningMadeFirst stands for the block before when the model had none of its
// own in view.
const reasoningMadeFirst = "first"

func resetReasoningSignersForTesting() {
	routerReasoningSigners = newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)
}

// reasoningSignature is the opaque part of a signed block of reasoning: a
// thinking block's signature, sealed for a Chat client or not, a redacted
// block's data, or a typed detail's signature or encrypted data. It is "" for
// unsigned reasoning and any other content, and for OpenAI's encrypted
// reasoning, sealed or not: a Responses backend leaves out what its model can't
// use, keeps what another model of the family wrote, and refuses an item whose
// reasoning is missing.
// https://developers.openai.com/api/docs/guides/reasoning#reasoning-item-removal-across-requests
func reasoningSignature(content llmprotocol.Content) string {
	if content.Kind != llmprotocol.ContentReasoning || isSealed(content.Signature) {
		return ""
	}
	if content.Signature != "" {
		return content.Signature
	}
	detail := content.ReasoningDetail
	switch {
	case detail == nil || llmprotocol.IsResponsesReasoning(detail):
		return ""
	case llmprotocol.IsSealedReasoning(detail):
		if thought, _ := openThought(detail.Data.Value, ""); thought != nil {
			return thought.Signature
		}
		return ""
	case detail.Signature.Value != "":
		return detail.Signature.Value
	}
	return detail.Data.Value
}

func reasoningSignatureKey(signature string) string {
	sum := sha256.Sum256([]byte(signature))
	return hex.EncodeToString(sum[:16])
}

// reasoningRecord is what a session's record of reasoning says for one model.
type reasoningRecord struct {
	scope, model string
	scopes       []string // where a reply is recorded
	ttl          time.Duration
	now          time.Time
}

// reasoningRecordFor is false for a request without a session or a model.
func (r *OpenAIRouter) reasoningRecordFor(ctx *RequestContext, model string) (reasoningRecord, bool) {
	record := reasoningRecord{scope: sessionMemoScope(ctx), scopes: sessionMemoScopes(ctx), model: model, ttl: r.sessionMemoTTL(), now: time.Now()}
	return record, record.scope != "" && model != ""
}

func (record reasoningRecord) put(id, before string) {
	for _, scope := range record.scopes {
		routerReasoningSigners.put(sessionMemoKey{scope: scope, id: id}, before, record.model, record.ttl, record.now)
	}
}

// read returns what the model wrote id after, "" when the session does not
// know, and whether another model wrote it.
func (record reasoningRecord) read(id string, newest bool) (before string, foreign bool) {
	entry, ok := routerReasoningSigners.getHeld(sessionMemoKey{scope: record.scope, id: id}, newest, record.ttl, record.now)
	if ok && entry.model != record.model {
		return "", true
	}
	return entry.value, false
}

// unsignedPartID names a part of a reply that carries no signature: a tool
// call by its id, and text by what it says to which agent.
func unsignedPartID(ctx *RequestContext, content llmprotocol.Content) string {
	switch {
	case content.ToolCall != nil && content.ToolCall.ID != "":
		return "call " + content.ToolCall.ID
	case content.Kind == llmprotocol.ContentText && content.Text != "":
		return "text " + reasoningSignatureKey(ctx.requestAgentID()+"\x00"+content.Text)
	}
	return ""
}

// recordReasoningSigners remembers model as the signer of the signed reasoning
// in a reply the session's client receives, and which block of its own came
// before each. A reply that ends without a signature is remembered by its last
// part, and a Responses client's items by their ids (item_ids.go).
func (r *OpenAIRouter) recordReasoningSigners(ctx *RequestContext, response *llmprotocol.Response, model string) {
	record, ok := r.reasoningRecordFor(ctx, model)
	if !ok || response == nil {
		return
	}
	inView, ids := record.lastInView(ctx), recordsItemIDs(ctx)
	for _, items := range append([][]llmprotocol.OutputItem{response.Output}, response.Alternatives...) {
		before, end := inView, ""
		for _, item := range items {
			if ids && item.ID != "" {
				record.put(itemIDKey(item.ID), "")
			}
			for _, content := range item.Content {
				signature := reasoningSignature(content)
				if signature == "" {
					end = unsignedPartID(ctx, content)
					continue
				}
				id := reasoningSignatureKey(signature)
				record.put(id, before)
				if before != "" {
					before = id
				}
				end = ""
			}
		}
		if end != "" && before != "" {
			record.put(end, before)
		}
	}
}

// lastInView is the newest block of the model's own, as far as the session
// knows, in the request it answered. It is "" for a backend that does not bind
// its reasoning.
func (record reasoningRecord) lastInView(ctx *RequestContext) string {
	if format, _ := responseWireFormats(ctx); format != llmprotocol.AnthropicMessagesV1 || ctx.responseGroundingRequest == nil {
		return ""
	}
	return record.newestOwn(ctx.responseGroundingRequest.Messages)
}

func (record reasoningRecord) newestOwn(messages []llmprotocol.Message) string {
	newest := newestReply(messages)
	for index, message := range slices.Backward(messages) {
		for _, content := range slices.Backward(message.Content) {
			signature := reasoningSignature(content)
			if signature == "" {
				continue
			}
			id := reasoningSignatureKey(signature)
			if _, foreign := record.read(id, index >= newest); !foreign {
				return id
			}
		}
	}
	return reasoningMadeFirst
}

// reasoningWalk goes through a history from its end and tells which signed
// blocks a model does not get back.
type reasoningWalk struct {
	record       reasoningRecord
	turn, newest int // turnInProgress and newestReply of the history
	binds        bool
	// before is the block the model had in view when it wrote what the walk
	// has passed, "" when nothing says.
	before string
}

func (r *OpenAIRouter) walkReasoning(ctx *RequestContext, messages []llmprotocol.Message, record reasoningRecord, target llmprotocol.WireFormat) reasoningWalk {
	walk := reasoningWalk{
		record: record, turn: turnInProgress(messages), newest: newestReply(messages), binds: target == llmprotocol.AnthropicMessagesV1,
	}
	if id := endOfNewestReply(ctx, messages); walk.binds && id != "" {
		walk.before, _ = record.read(id, true)
	}
	return walk
}

// endOfNewestReply is the unsignedPartID of the last part of the history's
// newest reply.
func endOfNewestReply(ctx *RequestContext, messages []llmprotocol.Message) string {
	for _, message := range slices.Backward(messages[newestReply(messages):]) {
		if parts := message.Content; message.Role == llmprotocol.RoleAssistant && len(parts) > 0 {
			return unsignedPartID(ctx, parts[len(parts)-1])
		}
	}
	return ""
}

// leavesOut reports whether the model does not get content back: reasoning of
// an earlier turn that another model signed, or of its own that was not in view
// when it wrote something later in the history.
func (walk *reasoningWalk) leavesOut(index int, content llmprotocol.Content) bool {
	signature := reasoningSignature(content)
	if signature == "" {
		return false
	}
	id := reasoningSignatureKey(signature)
	before, foreign := walk.record.read(id, index >= walk.newest)
	switch {
	case foreign:
		return index < walk.turn
	case walk.binds && walk.before != "" && walk.before != id:
		return true
	}
	walk.before = before
	return false
}

// projectReasoningSigners sends model the request without the signed reasoning
// it does not take back.
func (r *OpenAIRouter) projectReasoningSigners(ctx *RequestContext, request llmprotocol.Request, model string, target llmprotocol.WireFormat) llmprotocol.Request {
	record, ok := r.reasoningRecordFor(ctx, model)
	if !ok {
		return request
	}
	walk := r.walkReasoning(ctx, request.Messages, record, target)
	return withoutReplyContent(request, walk.leavesOut)
}

// withoutReplyContent is the request without what leavesOut says of the
// replies in it, which it asks from the newest content to the oldest. An
// assistant turn left with no content goes too.
func withoutReplyContent(request llmprotocol.Request, leavesOut func(index int, content llmprotocol.Content) bool) llmprotocol.Request {
	var messages []llmprotocol.Message
	for index, message := range slices.Backward(request.Messages) {
		if message.Role != llmprotocol.RoleAssistant {
			continue
		}
		contents := message.Content
		for position, content := range slices.Backward(message.Content) {
			if !leavesOut(index, content) {
				continue
			}
			if len(contents) == len(message.Content) {
				contents = slices.Clone(contents)
			}
			contents = slices.Delete(contents, position, position+1)
		}
		if len(contents) == len(message.Content) {
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages)
		}
		messages[index].Content = contents
	}
	if messages == nil {
		return request
	}
	request.Messages = slices.DeleteFunc(messages, func(message llmprotocol.Message) bool {
		return message.Role == llmprotocol.RoleAssistant && len(message.Content) == 0
	})
	request.Generation++ // The source envelope still carries the client's history.
	return request
}

// turnInProgress is the index of the user message that opened the turn in
// progress: the last one that does not continue a tool loop, as text a client
// sends beside its tool results does. The messages from it on, the turn's
// tool loop among them, belong to that turn.
func turnInProgress(messages []llmprotocol.Message) int {
	for index := len(messages) - 1; index >= 0; index-- {
		if messages[index].Role == llmprotocol.RoleUser && !messages[index].WithToolResults {
			return index
		}
	}
	return 0
}
