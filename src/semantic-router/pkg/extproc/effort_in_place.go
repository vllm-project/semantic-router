package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A decision can give the next instruction of a conversation another effort. In
// the request's own setting that costs the whole cached prompt, since the
// providers read the effort before the conversation, and OpenAI takes it for
// another conversation, so the model loses its earlier reasoning too. Both
// OpenAI and Anthropic therefore take a change of the effort in the
// conversation, behind everything the model has read, while the request's own
// setting stays as it was:
//   - https://developers.openai.com/api/docs/guides/reasoning#change-reasoning-mid-conversation
//   - https://platform.claude.com/docs/en/build-with-claude/effort-per-message
//
// The change has to stand in the same place in every later request, and the
// client knows nothing of it. So the Router remembers, for each conversation and
// model, the effort it began with and where that changed.

// placedEfforts is what it remembers.
type placedEfforts struct {
	// Base is the request's own effort.
	Base string `json:"base"`
	// Changes are the efforts set since, each at a place of the conversation
	// (effortPlace).
	Changes []placedEffortChange `json:"changes,omitempty"`
	// Newest is the user's newest message in the last request.
	Newest string `json:"newest"`
}

type placedEffortChange struct {
	At     string `json:"at"`
	Effort string `json:"effort"`
}

// placedEffortChanges bounds the changes a conversation keeps. One more goes into
// the request's own setting, as every change does without this.
const placedEffortChanges = 64

var routerPlacedEfforts = newSessionMemo("placed-efforts", sessionMemoLimit, sessionMemoBytes)

// placedEffort is what an encoded request carries, and what to remember of it
// once it is sent.
type placedEffort struct {
	effort  string // the one in force for the reply
	inPlace bool   // the request sets an effort in its conversation
	// record is where the Router remembers known, zero for efforts of the
	// client's own.
	record sessionMemoKey
	known  placedEfforts
	ttl    time.Duration
}

// placeEffort sets the effort a request is to be answered with where its
// conversation changed it, for a backend that takes that
// (config.ModelParams.MidConversationEffort). The request is the one the
// backend receives, after every projection. Efforts that the client set in its
// conversation stay as they are.
func (r *OpenAIRouter) placeEffort(request *llmprotocol.Request, ctx *RequestContext, format llmprotocol.WireFormat, model string) {
	if ctx == nil {
		return
	}
	ctx.placedEffort = nil
	if request == nil || r == nil || r.Config == nil {
		return
	}
	if request.KeepMessageEfforts {
		ctx.placedEffort = &placedEffort{effort: llmprotocol.EffortInForce(*request), inPlace: true}
		return
	}
	if !r.Config.ModelConfig[model].MidConversationEffort || r.refusesMessageEfforts(model) || ctx.LooperRequest || ctx.Hop != nil {
		return
	}
	if request.ReasoningMode == llmprotocol.ReasoningModeDisabled {
		return // With its thinking off Claude refuses a change of the effort.
	}
	thread, ok := conversationThread(ctx)
	if !ok {
		return
	}
	placed := &placedEffort{
		effort: request.ReasoningEffort, record: sessionMemoKey{scope: thread.scope, id: thread.id + "\x00" + model}, ttl: r.sessionMemoTTL(),
	}
	if entry, found := routerPlacedEfforts.getStoredFor(ctx, placed.record, placed.ttl, time.Now()); found {
		_ = json.Unmarshal([]byte(entry.value), &placed.known)
	}
	*request, placed.known = placed.known.place(*request, format)
	placed.inPlace = request.KeepMessageEfforts
	ctx.placedEffort = placed
}

// notePlacedEffort remembers what the request that is being sent carries.
func notePlacedEffort(dispatch *providerDispatch) {
	if dispatch == nil || dispatch.placedEffort == nil || dispatch.placedEffort.record.scope == "" {
		return
	}
	placed := dispatch.placedEffort
	if value, err := json.Marshal(placed.known); err == nil {
		routerPlacedEfforts.put(placed.record, string(value), "", placed.ttl, time.Now())
	}
}

// place returns request, which goes out in target, with the efforts of its
// conversation in their places, and what to remember for the next one. The effort
// in force for the reply is always the one request came with. A new one stands
// behind everything the model has read: before the user's new message, or in the
// middle of a tool loop behind the last result.
func (known placedEfforts) place(request llmprotocol.Request, target llmprotocol.WireFormat) (llmprotocol.Request, placedEfforts) {
	wanted, places := request.ReasoningEffort, effortPlaces(request.Messages)
	anew := placedEfforts{Base: wanted}
	newest := slices.IndexFunc(places, func(place effortPlace) bool { return place.newest })
	if newest < 0 {
		return request, anew
	}
	anew.Newest = places[newest].id
	if known.Newest == "" {
		return request, anew
	}
	for index := range places {
		places[index].effort = known.at(places[index])
	}
	if known.current(places) != wanted {
		here := newest
		if places[newest].answered && target == llmprotocol.OpenAIResponsesV1 {
			here = len(places) - 1
		}
		// Anthropic reads a new effort only with the user's next message, and binds
		// thinking to the efforts before it, but not to the request's own.
		midLoop := here == newest && places[newest].answered && known.Newest == places[newest].id
		if wanted == "" || !places[here].follows || midLoop && len(known.Changes) == 0 || len(known.Changes) == placedEffortChanges {
			return request, anew
		}
		// OpenAI refuses two changes with nothing between them.
		for index := range places {
			if places[index].at == places[here].at {
				places[index].effort = ""
			}
		}
		if known.current(places) != wanted {
			places[here].effort = wanted
		}
	}
	next := placedEfforts{Base: known.Base, Newest: anew.Newest}
	for _, place := range places {
		if place.effort != "" {
			next.Changes = append(next.Changes, placedEffortChange{At: place.id, Effort: place.effort})
		}
	}
	if len(next.Changes) == 0 && next.Base == wanted {
		return request, next
	}
	return withEfforts(request, next.Base, places), next
}

// at is the effort set at a place, "" for none. A compaction can leave a place
// without the reply before it.
func (known placedEfforts) at(place effortPlace) string {
	for _, change := range known.Changes {
		if change.At == place.id && place.follows {
			return change.Effort
		}
	}
	return ""
}

// current is the effort behind all places.
func (known placedEfforts) current(places []effortPlace) string {
	for _, place := range slices.Backward(places) {
		if place.effort != "" {
			return place.effort
		}
	}
	return known.Base
}

// withEfforts gives request an effort of its own and those of the places. It
// never edits the caller's messages.
func withEfforts(request llmprotocol.Request, base string, places []effortPlace) llmprotocol.Request {
	request.Messages = slices.Clone(request.Messages)
	for _, place := range slices.Backward(places) {
		if place.effort != "" {
			llmprotocol.InsertMessages(&request, place.at, llmprotocol.Message{Role: llmprotocol.RoleSystem, ReasoningEffort: place.effort})
		}
	}
	request.ReasoningEffort, request.KeepMessageEfforts = base, true
	request.Generation++
	return request
}

// effortPlace is a place in a request where its effort can change: before a
// message of the user's, or behind the result of a tool.
type effortPlace struct {
	at int
	// id names the message, by what the user says or the call of the result, and
	// by how many before it had the same.
	id string
	// newest is the user's newest message.
	newest bool
	// follows says that a reply came before the message, and answered that one
	// came after it.
	follows, answered bool
	// effort is the one set here, if any.
	effort string
}

func effortPlaces(messages []llmprotocol.Message) []effortPlace {
	var places []effortPlace
	times, follows, newest := map[string]int{}, false, -1
	add := func(at int, name string) {
		times[name]++
		places = append(places, effortPlace{at: at, id: fmt.Sprintf("%s.%d", name, times[name]), follows: follows})
	}
	for index, message := range messages {
		switch {
		case message.Role == llmprotocol.RoleAssistant:
			follows = true
			for index := range places {
				places[index].answered = true
			}
		case len(message.Content) == 0:
		case message.Role == llmprotocol.RoleUser:
			newest = len(places)
			add(index, "user "+contentDigest(message.Content))
		case message.Role == llmprotocol.RoleTool && message.Content[0].ToolResult != nil:
			add(index+1, "call "+message.Content[0].ToolResult.CallID)
		}
	}
	if newest >= 0 {
		places[newest].newest = true
	}
	return places
}

// contentDigest names what a message says, whatever cache marks it has: a
// client moves those from request to request.
func contentDigest(contents []llmprotocol.Content) string {
	sum := sha256.New()
	for _, content := range contents {
		fmt.Fprintf(sum, "%s %d %s %d %d ", content.Kind, len(content.Text), content.MediaType, len(content.Data), len(content.URL))
		for _, part := range []string{content.Text, content.Data, content.URL} {
			_, _ = sum.Write([]byte(part))
		}
	}
	return hex.EncodeToString(sum.Sum(nil)[:12])
}

// messageEffortBeta is the beta header without which Anthropic refuses an effort
// that a message sets.
const messageEffortBeta = "mid-conversation-output-config-2026-07-01"

// needsMessageEffortBeta reports whether dispatch sends Anthropic an effort in
// the conversation. A client that didn't set it has not asked for the header.
func needsMessageEffortBeta(dispatch *providerDispatch) bool {
	return dispatch != nil && dispatch.placedEffort != nil && dispatch.placedEffort.inPlace && dispatch.targetFormat == llmprotocol.AnthropicMessagesV1
}

// withMessageEffortBeta adds the header to the betas of a request.
func withMessageEffortBeta(betas string) string {
	if strings.Contains(betas, messageEffortBeta) {
		return betas
	}
	if strings.TrimSpace(betas) == "" {
		return messageEffortBeta
	}
	return betas + "," + messageEffortBeta
}

// appendMessageEffortBeta adds it to the headers Envoy sets on the request: to
// those the provider's settings give, else to the client's own.
func appendMessageEffortBeta(headersOut *[]*core.HeaderValueOption, ctx *RequestContext, dispatch *providerDispatch) {
	if !needsMessageEffortBeta(dispatch) {
		return
	}
	for _, option := range *headersOut {
		if strings.EqualFold(option.GetHeader().GetKey(), "anthropic-beta") {
			option.Header.RawValue = []byte(withMessageEffortBeta(string(option.Header.RawValue)))
			return
		}
	}
	*headersOut = append(*headersOut, overwriteRequestHeader("anthropic-beta", withMessageEffortBeta(headerValueCI(ctx, "anthropic-beta"))))
}

// refusedEffort is how a provider refuses an effort in the conversation: Anthropic
// without its beta header, which a gateway can keep to itself, and for a model that
// has one effort for all turns, OpenAI for a model that doesn't know the item.
var refusedEffort = map[llmprotocol.WireFormat]*regexp.Regexp{
	llmprotocol.AnthropicMessagesV1: regexp.MustCompile(`messages\.\d+\.output_config|per-turn effort`),
	llmprotocol.OpenAIResponsesV1:   regexp.MustCompile(`configuration_update`),
}

// messageEffortRefusals are the backends that refused one.
var messageEffortRefusals sync.Map

func (r *OpenAIRouter) refusesMessageEfforts(model string) bool {
	_, refused := messageEffortRefusals.Load(r.promptCacheBackend(model))
	return refused
}

// noteEffortRefusal reports a reply that refuses the effort in the conversation sent
// to model. That backend gets every effort as the request's own from then on, and the
// places are forgotten, or each later request of the conversation would be refused.
func (r *OpenAIRouter) noteEffortRefusal(ctx *RequestContext, model string, format llmprotocol.WireFormat, status int, reply []byte) bool {
	says, placed := refusedEffort[format], ctx.placedEffort
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity ||
		placed == nil || !placed.inPlace || says == nil || !says.Match(reply) {
		return false
	}
	placed.inPlace = false // in what is sent from here on
	messageEffortRefusals.Store(r.promptCacheBackend(model), true)
	if placed.record.scope != "" {
		routerPlacedEfforts.drop(placed.record)
	}
	logging.ComponentWarnEvent("extproc", "message_effort_refused", map[string]interface{}{
		"request_id": ctx.RequestID, "model": model, "status": status,
	})
	return true
}

// withoutRefusedEffort is the failed call again with its effort as the request's own,
// when its provider refuses one in the conversation, and nil after any other failure.
// Like withoutRefusedName, it spends no candidate and no breaker hears of it.
func (f *sessionFallback) withoutRefusedEffort(outcome routing.Outcome) *routing.Call {
	r, ctx := f.session.router, f.session.ctx
	if outcome.Call == nil ||
		!r.noteEffortRefusal(ctx, ctx.backendModelForCandidate(f.model()), f.format(), outcome.Status, failedReplyBody(outcome)) {
		return nil
	}
	body := withOwnEffort(outcome.Call.Request.Body, f.format(), ctx.placedEffort.effort)
	if body == nil {
		return nil
	}
	again := *outcome.Call
	again.Request.Body = body
	return &again
}

// withOwnEffort is a body with effort as its own and none in its conversation, as
// llmprotocol.ProjectMessageEfforts makes a request.
func withOwnEffort(body []byte, format llmprotocol.WireFormat, effort string) []byte {
	history, own := "messages", "output_config.effort"
	if format == llmprotocol.OpenAIResponsesV1 {
		history, own = "input", "reasoning.effort"
	}
	var items []string
	for _, item := range gjson.GetBytes(body, history).Array() {
		raw, sets := item.Raw, item.Get("output_config").Exists()
		if item.Get("type").Str == "configuration_update" || sets && len(item.Get("content").Array()) == 0 {
			continue
		}
		if sets {
			raw, _ = sjson.Delete(raw, "output_config")
		}
		items = append(items, raw)
	}
	body, err := sjson.SetRawBytes(body, history, []byte("["+strings.Join(items, ",")+"]"))
	if err != nil {
		return nil
	}
	body, _ = sjson.SetBytes(body, own, effort)
	return body
}
