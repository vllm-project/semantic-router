package extproc

import (
	"net/http"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A GPT's encrypted reasoning can be read only where it was written. When a
// gateway sends the next request to another account or another host of the model,
// or a client brings its session from elsewhere, the provider refuses the request.
// A client sends its history again with every request, so its session would be
// over. The Router sends the refused call once more without encrypted reasoning,
// and keeps the same items out of the conversation's later requests.

// unreadableReasoning is how a provider says so, by its status. OpenAI has a code
// and a sentence, of which a gateway may leave one, and Amazon Bedrock words of its
// own. A gateway that takes a conversation to the deployment that wrote its
// reasoning answers a 503 when that isn't there, for good: it isn't overloaded.
// Most go by the ids of the items (item_ids.go), so those are left out first.
var unreadableReasoning = map[int]*regexp.Regexp{
	http.StatusBadRequest:         regexp.MustCompile("invalid_encrypted_content|[Ee]ncrypted content [^\"]*could not be verified|invalid encrypted reasoning"),
	http.StatusServiceUnavailable: regexp.MustCompile(pinnedElsewhere),
}

// unreadableProvider is the thinkingRefusal.changed of such a refusal.
const unreadableProvider = "provider"

// routerRefusedReasoning keeps, for a conversation and a model, the newest item of
// encrypted reasoning that the model's provider could not read.
var routerRefusedReasoning = newSessionMemo("refused-reasoning", sessionMemoLimit, sessionMemoBytes)

func refusesReasoning(status int, reply []byte) bool {
	says := unreadableReasoning[status]
	return says != nil && says.Match(reply)
}

// refusedReasoningKey is false for a request without a session.
func refusedReasoningKey(ctx *RequestContext, model string) (sessionMemoKey, bool) {
	thread, ok := conversationThread(ctx)
	return sessionMemoKey{scope: thread.scope, id: thread.id + "\x00" + model}, ok
}

// encryptedItems are the digests of the encrypted reasoning in a history, and the
// message of each.
func encryptedItems(messages []llmprotocol.Message) (digests []string, places []int) {
	for index, message := range messages {
		for _, content := range message.Content {
			if llmprotocol.IsResponsesReasoning(content.ReasoningDetail) {
				digests, places = append(digests, reasoningSignatureKey(content.ReasoningDetail.Data.Value)), append(places, index)
			}
		}
	}
	return digests, places
}

// sentEncryptedReasoning reports whether the call in flight has any.
func sentEncryptedReasoning(ctx *RequestContext) bool {
	if ctx.responseGroundingRequest == nil {
		return false
	}
	items, _ := encryptedItems(ctx.responseGroundingRequest.Messages)
	return len(items) > 0
}

// noteRefusedReasoning keeps the encrypted reasoning of a refused request out of
// the conversation's next ones, and returns how many items that are.
func (r *OpenAIRouter) noteRefusedReasoning(ctx *RequestContext, model string, request *llmprotocol.Request) int {
	if request == nil {
		return 0
	}
	items, _ := encryptedItems(request.Messages)
	if key, ok := refusedReasoningKey(ctx, model); ok && len(items) > 0 {
		routerRefusedReasoning.put(key, items[len(items)-1], "", r.sessionMemoTTL(), time.Now())
	}
	return len(items)
}

// noteReasoningRefusal does so when the refusal goes to the client, as
// noteThinkingRefusal does for a Claude.
func (r *OpenAIRouter) noteReasoningRefusal(ctx *RequestContext, reply []byte) {
	model := firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel)
	if pinsConversation(ctx.UpstreamStatusCode, reply) && sentItemIDs(ctx) {
		r.noteForeignIDs(ctx, model, *ctx.responseGroundingRequest)
	} else if refusesReasoning(ctx.UpstreamStatusCode, reply) {
		r.noteRefusedReasoning(ctx, model, ctx.responseGroundingRequest)
	}
}

// projectRefusedReasoning leaves out of a request the encrypted reasoning up to the
// item that the model's provider refused. What the model wrote since stays.
func (r *OpenAIRouter) projectRefusedReasoning(ctx *RequestContext, request llmprotocol.Request, model string, target llmprotocol.WireFormat) llmprotocol.Request {
	if target != llmprotocol.OpenAIResponsesV1 {
		return request
	}
	items, places := encryptedItems(request.Messages)
	key, ok := refusedReasoningKey(ctx, model)
	if !ok || len(items) == 0 {
		return request
	}
	refused, _ := routerRefusedReasoning.getStoredFor(ctx, key, r.sessionMemoTTL(), time.Now())
	if at := slices.Index(items, refused.value); at >= 0 {
		return llmprotocol.WithoutEncryptedReasoning(request, places[at])
	}
	return request
}

// withoutRefusedReasoning is the failed call again without the encrypted
// reasoning that its provider can't read, and nil after any other failure, or when
// the call had none. As in withoutRefusedThinking, no candidate is spent on it.
func (f *sessionFallback) withoutRefusedReasoning(outcome routing.Outcome) *routing.Call {
	if outcome.Call == nil || !refusesReasoning(outcome.Status, failedReplyBody(outcome)) {
		return nil
	}
	r, ctx := f.session.router, f.session.ctx
	request := f.inFlight()
	items := r.noteRefusedReasoning(ctx, f.model(), *request)
	body := withoutReasoningItems(outcome.Call.Request.Body)
	if items == 0 || body == nil {
		return nil
	}
	left := llmprotocol.WithoutEncryptedReasoning(**request, len((*request).Messages))
	*request = &left
	ctx.thinkingLeftOut = &thinkingLeftOut{blocks: items, changed: unreadableProvider}
	metrics.RecordThinkingLeftOut(f.model(), unreadableProvider)
	logging.ComponentWarnEvent("extproc", "thinking_left_out", map[string]interface{}{
		"request_id": ctx.RequestID, "model": f.model(), "blocks": items, "changed": unreadableProvider,
		"refused_after_ms": outcome.Duration.Milliseconds(),
	})
	again := *outcome.Call
	again.Request.Body = body
	return &again
}

// withoutReasoningItems takes the reasoning out of a Responses body, as
// llmprotocol.WithoutEncryptedReasoning does of a request.
func withoutReasoningItems(body []byte) []byte {
	var kept []string
	for _, item := range gjson.GetBytes(body, "input").Array() {
		raw := item.Raw
		switch item.Get("type").Str {
		case "reasoning", "web_search_call":
			continue
		case "image_generation_call":
		default:
			raw, _ = sjson.Delete(raw, "id")
		}
		kept = append(kept, raw)
	}
	left, err := sjson.SetRawBytes(body, "input", []byte("["+strings.Join(kept, ",")+"]"))
	if err != nil {
		return nil
	}
	return left
}

// reasoningKeptOut counts the encrypted items that the client sent and the model
// did not get since its provider refused them in an earlier request.
func reasoningKeptOut(ctx *RequestContext) int {
	if format, _ := responseWireFormats(ctx); format != llmprotocol.OpenAIResponsesV1 || ctx.SemanticRequest == nil || ctx.responseGroundingRequest == nil {
		return 0
	}
	model := firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel)
	key, ok := refusedReasoningKey(ctx, model)
	if _, known := routerRefusedReasoning.peekLocal(key, time.Now()); !ok || !known {
		return 0
	}
	sent, _ := encryptedItems(openSealedReasoning(*ctx.SemanticRequest, model, llmprotocol.OpenAIResponsesV1).Messages)
	got, _ := encryptedItems(ctx.responseGroundingRequest.Messages)
	return len(sent) - len(got)
}
