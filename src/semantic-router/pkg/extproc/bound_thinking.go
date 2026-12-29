package extproc

import (
	"bytes"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// Current Claude models bind a block of thinking to all that came before it:
// the system prompt, the tools and the earlier messages. When one of them has
// changed, the provider answers the request with a 400. A client sends its
// history again with every request, so its session would be over. A provider
// that takes thinking.block_binding can leave such blocks out itself. For one
// that does not, the Router sends the refused call once more without them, and
// keeps them out of the session's later requests.
// https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks

// boundElsewhere is how the provider says why it refuses a block, and
// boundBlock how it names the first such block by its place in the body.
const boundElsewhere = "bound to a different conversation"

var boundBlock = regexp.MustCompile("messages\\.(\\d+)\\.content\\.(\\d+): Invalid `signature`")

// boundParts are the parts of a request a refusal can blame.
var boundParts = []struct{ says, part string }{
	{"`system` prompt differs", "system"}, {"`tools` list differs", "tools"}, {"Content before this block", "messages"},
}

// thinkingRefusal is a provider's refusal of a block of thinking that is bound
// to another conversation: the place of the block in the body, the first one
// where it names none, and which part of the request has changed.
type thinkingRefusal struct {
	message, block int
	changed        string
}

// readThinkingRefusal reads a failed reply as a thinkingRefusal, false when it
// is none.
func readThinkingRefusal(status int, reply []byte) (thinkingRefusal, bool) {
	if status != http.StatusBadRequest || !bytes.Contains(reply, []byte(boundElsewhere)) {
		return thinkingRefusal{}, false
	}
	refusal := thinkingRefusal{changed: "unknown"}
	if place := boundBlock.FindSubmatch(reply); place != nil {
		refusal.message, _ = strconv.Atoi(string(place[1]))
		refusal.block, _ = strconv.Atoi(string(place[2]))
	}
	for _, blamed := range boundParts {
		if bytes.Contains(reply, []byte(blamed.says)) {
			refusal.changed = blamed.part
			break
		}
	}
	return refusal, true
}

func isThinking(block gjson.Result) bool {
	kind := block.Get("type").Str
	return kind == "thinking" || kind == "redacted_thinking"
}

// start is the place of the first block that has to go: the refused one, or the
// first of those it follows with nothing between them, since a provider checks
// such blocks together. All of the history's thinking has to go when the refusal
// names no block of it.
func (refusal thinkingRefusal) start(history []gjson.Result) (message, block int) {
	follows := false
	for index, reply := range history {
		for at, content := range reply.Get("content").Array() {
			if !isThinking(content) {
				follows = false
				continue
			}
			if !follows {
				follows, message, block = true, index, at
			}
			if index == refusal.message && at == refusal.block {
				return message, block
			}
		}
	}
	return 0, 0
}

// leaveOut takes the refused thinking and all after it out of a Messages body,
// and returns the signatures of what it took. The thinking that stays is an
// unbroken run, as the provider demands. A reply that held nothing else goes
// with its thinking; its tool calls stay.
func (refusal thinkingRefusal) leaveOut(body []byte) ([]byte, []string) {
	history := gjson.GetBytes(body, "messages").Array()
	message, block := refusal.start(history)
	var messages, signatures []string
	for index, reply := range history {
		var kept []string
		contents := reply.Get("content").Array()
		for at, content := range contents {
			if isThinking(content) && (index > message || index == message && at >= block) {
				signatures = append(signatures, firstNonEmpty(content.Get("signature").Str, content.Get("data").Str))
				continue
			}
			kept = append(kept, content.Raw)
		}
		raw := reply.Raw
		switch {
		case len(kept) == len(contents):
		case len(kept) == 0:
			continue
		default:
			raw, _ = sjson.SetRaw(raw, "content", "["+strings.Join(kept, ",")+"]")
		}
		messages = append(messages, raw)
	}
	if len(signatures) == 0 {
		return nil, nil
	}
	left, err := sjson.SetRawBytes(body, "messages", []byte("["+strings.Join(messages, ",")+"]"))
	if err != nil {
		return nil, nil
	}
	return left, signatures
}

// withoutRefusedThinking is the failed call again, without the thinking that
// its provider refused, and nil after any other failure. It is the same call
// otherwise, so no candidate is spent on it and no breaker hears of it. Each
// call gets one more try. A client that asked for the error gets it.
func (f *sessionFallback) withoutRefusedThinking(outcome routing.Outcome) *routing.Call {
	r, ctx := f.session.router, f.session.ctx
	refusal, refused := readThinkingRefusal(outcome.Status, failedReplyBody(outcome))
	if !refused || outcome.Call == nil || f.leftOut || wantsThinkingRefusals(ctx) {
		return nil
	}
	body, signatures := refusal.leaveOut(outcome.Call.Request.Body)
	if len(signatures) == 0 {
		return nil
	}
	f.leftOut = true
	request := &ctx.responseGroundingRequest
	if f.current != nil {
		request = &f.current.projectedRequest
	}
	*request = r.keepThinkingOut(ctx, f.model(), *request, func(signature string) bool { return slices.Contains(signatures, signature) })
	ctx.thinkingLeftOut = &thinkingLeftOut{blocks: len(signatures), changed: refusal.changed}
	metrics.RecordThinkingLeftOut(f.model(), refusal.changed)
	logging.ComponentWarnEvent("extproc", "thinking_left_out", map[string]interface{}{
		"request_id": ctx.RequestID, "model": f.model(), "blocks": len(signatures), "changed": refusal.changed,
		"refused_after_ms": outcome.Duration.Milliseconds(),
	})
	if ctx.sentPrompt != nil {
		ctx.sentPrompt.body, ctx.sentPrompt.at = body, time.Now()
	}
	again := *outcome.Call
	again.Request.Body = body
	return &again
}

// wantsThinkingRefusals reports whether the client asked for the refusal, to
// act on it itself.
func wantsThinkingRefusals(ctx *RequestContext) bool {
	return ctx.SemanticRequest != nil && ctx.SemanticRequest.ReasoningPrefixMismatch == "error"
}

// keepThinkingOut is the request to a model without the thinking its provider
// refused. What the model writes next is recorded as written after the thinking
// that stays, so later requests leave out all in between (reasoningWalk). For
// those that come before it, such as the client's next try when this one fails
// too, the newest reply is recorded as written after it as well.
func (r *OpenAIRouter) keepThinkingOut(ctx *RequestContext, model string, request *llmprotocol.Request, refused func(signature string) bool) *llmprotocol.Request {
	if request == nil {
		return nil
	}
	record, ok := r.reasoningRecordFor(ctx, model)
	newest := newestReply(request.Messages)
	left := withoutReplyContent(*request, func(index int, content llmprotocol.Content) bool {
		signature := reasoningSignature(content)
		if signature == "" || !refused(signature) {
			return false
		}
		if id := reasoningSignatureKey(signature); ok {
			// Another model's block would stay in the turn in progress.
			if _, foreign := record.read(id, index >= newest); foreign {
				record.put(id, reasoningMadeFirst)
			}
		}
		return true
	})
	if id := endOfNewestReply(ctx, request.Messages); ok && id != "" {
		record.put(id, record.newestOwn(left.Messages))
	}
	return &left
}

// noteThinkingRefusal keeps all thinking of a request out of the session's next
// ones when its refusal goes to the client. Behind Envoy it always does: its
// headers are on their way before the Router can read the reply.
func (r *OpenAIRouter) noteThinkingRefusal(ctx *RequestContext, reply []byte) {
	if _, refused := readThinkingRefusal(ctx.UpstreamStatusCode, reply); refused && !wantsThinkingRefusals(ctx) {
		r.keepThinkingOut(ctx, firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel), ctx.responseGroundingRequest, func(string) bool { return true })
	}
}

// thinkingLeftOut is what withoutRefusedThinking took out of the request.
type thinkingLeftOut struct {
	blocks  int
	changed string
}

// thinkingWarnings says that the model answered without thinking of its own that
// the client sent: what its provider has just refused, or what the session's
// record leaves out, on every answer for as long as the client sends it.
func thinkingWarnings(ctx *RequestContext) []headers.Item {
	warning := headers.Token(headers.WarningThinkingLeftOut)
	if left := ctx.thinkingLeftOut; left != nil {
		return []headers.Item{warning.With("blocks", headers.Integer(int64(left.blocks))).With("changed", headers.String(left.changed))}
	}
	if blocks := thinkingKeptOut(ctx) + reasoningKeptOut(ctx); blocks > 0 {
		return []headers.Item{warning.With("blocks", headers.Integer(int64(blocks))).With("remembered", headers.Boolean(true))}
	}
	return nil
}

// thinkingKeptOut counts the blocks of thinking that the client sent and the
// model did not get, apart from those another model signed.
func thinkingKeptOut(ctx *RequestContext) (blocks int) {
	if format, _ := responseWireFormats(ctx); format != llmprotocol.AnthropicMessagesV1 || ctx.SemanticRequest == nil || ctx.responseGroundingRequest == nil {
		return 0
	}
	sent := make(map[string]bool)
	for _, message := range ctx.responseGroundingRequest.Messages {
		for _, content := range message.Content {
			sent[reasoningSignature(content)] = true
		}
	}
	scope, model, now := sessionMemoScope(ctx), firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel), time.Now()
	for _, message := range ctx.SemanticRequest.Messages {
		for _, content := range message.Content {
			signature := reasoningSignature(content)
			if signature == "" || sent[signature] {
				continue
			}
			entry, known := routerReasoningSigners.peekLocal(sessionMemoKey{scope: scope, id: reasoningSignatureKey(signature)}, now)
			if !known || entry.absent || entry.model == model {
				blocks++
			}
		}
	}
	return blocks
}
