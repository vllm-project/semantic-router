package extproc

import (
	"bytes"
	"net/http"
	"strings"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// The items of a GPT's reply have ids, and a client sends them back with its
// history. The model needs none, but a gateway in front of many deployments can
// take a conversation to the one that an id comes from. When that one is slow,
// every later step is, and when it is away or asked for another model, each is a
// 503. So the ids stay behind where the provider keeps no items to look up
// (storesItems). Where it does, an id goes only to the model that gave it, by the
// session's record of who signed what (routerReasoningSigners). If that knows
// nothing of an id and the gateway refuses, the call goes out once more without
// any, and so do the session's later ones.

// pinnedElsewhere is how a gateway says that it has no deployment of the model
// where the conversation comes from.
const pinnedElsewhere = "conversation's pinned deployment"

func pinsConversation(status int, reply []byte) bool {
	return status == http.StatusServiceUnavailable && bytes.Contains(reply, []byte(pinnedElsewhere))
}

func itemIDKey(id string) string { return "item " + id }

func everyID(int, string) bool { return true }

// recordsItemIDs says whether the ids in a reply can go out again.
func (r *OpenAIRouter) recordsItemIDs(ctx *RequestContext) bool {
	backend, _ := responseWireFormats(ctx)
	return backend == llmprotocol.OpenAIResponsesV1 && ctx.SemanticRequest != nil && r.storesItems(ctx, ctx.SemanticRequest)
}

// projectItemIDs leaves out the ids of the model's items, or in a conversation that
// the provider keeps, of those that another model gave.
func (r *OpenAIRouter) projectItemIDs(ctx *RequestContext, request llmprotocol.Request, model string, target llmprotocol.WireFormat) llmprotocol.Request {
	if target != llmprotocol.OpenAIResponsesV1 {
		return request
	}
	leavesOut := everyID
	if r.storesItems(ctx, &request) {
		record, ok := r.reasoningRecordFor(ctx, model)
		if !ok {
			return request
		}
		newest := newestReply(request.Messages)
		leavesOut = func(message int, id string) bool {
			_, foreign := record.read(itemIDKey(id), message >= newest)
			return foreign
		}
	}
	request, _ = llmprotocol.WithoutItemIDs(request, leavesOut)
	return request
}

// sentItemIDs reports whether the call in flight has the id of an item.
func sentItemIDs(ctx *RequestContext) bool {
	if backend, _ := responseWireFormats(ctx); backend != llmprotocol.OpenAIResponsesV1 || ctx.responseGroundingRequest == nil {
		return false
	}
	_, ids := llmprotocol.WithoutItemIDs(*ctx.responseGroundingRequest, everyID)
	return len(ids) > 0
}

// noteForeignIDs has the session send the ids in a refused request to no model any
// more, and returns the request without them.
func (r *OpenAIRouter) noteForeignIDs(ctx *RequestContext, model string, request llmprotocol.Request) (llmprotocol.Request, int) {
	request, ids := llmprotocol.WithoutItemIDs(request, everyID)
	if record, ok := r.reasoningRecordFor(ctx, model); ok {
		record.model = ""
		for _, id := range ids {
			record.put(itemIDKey(id), "")
		}
	}
	return request, len(ids)
}

// withoutPinningIDs is the failed call again without the ids of its items, when
// they took it to where the gateway doesn't have the model, and nil after any other
// failure, or when there are none. As in withoutRefusedThinking, no candidate is
// spent on it.
func (f *sessionFallback) withoutPinningIDs(outcome routing.Outcome) *routing.Call {
	if outcome.Call == nil || !pinsConversation(outcome.Status, failedReplyBody(outcome)) {
		return nil
	}
	r, ctx := f.session.router, f.session.ctx
	request := f.inFlight()
	if *request == nil {
		return nil
	}
	left, ids := r.noteForeignIDs(ctx, f.model(), **request)
	body := withoutItemIDs(outcome.Call.Request.Body)
	if ids == 0 || body == nil {
		return nil
	}
	*request = &left
	logging.ComponentWarnEvent("extproc", "item_ids_left_out", map[string]interface{}{
		"request_id": ctx.RequestID, "model": f.model(), "ids": ids, "refused_after_ms": outcome.Duration.Milliseconds(),
	})
	again := *outcome.Call
	again.Request.Body = body
	return &again
}

// withoutItemIDs takes the ids out of a Responses body, as
// llmprotocol.WithoutItemIDs does of a request.
func withoutItemIDs(body []byte) []byte {
	var items []string
	for _, item := range gjson.GetBytes(body, "input").Array() {
		raw := item.Raw
		if kind := item.Get("type").Str; kind == "function_call" || kind == "custom_tool_call" ||
			item.Get("role").Str == "assistant" || item.Get("encrypted_content").Str != "" {
			raw, _ = sjson.Delete(raw, "id")
		}
		items = append(items, raw)
	}
	left, err := sjson.SetRawBytes(body, "input", []byte("["+strings.Join(items, ",")+"]"))
	if err != nil {
		return nil
	}
	return left
}
