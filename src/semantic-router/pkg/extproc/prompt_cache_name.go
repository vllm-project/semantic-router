package extproc

import (
	"bytes"
	"encoding/hex"
	"net/http"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A provider keeps a prompt on the machine that read it, and spreads its calls
// over many. In OpenAI's APIs a client names its conversation in
// prompt_cache_key, which keeps the calls together:
// https://platform.openai.com/docs/guides/prompt-caching. A Messages client has
// no such field, and most Chat clients leave it out, so the Router names their
// session to the provider.
const (
	promptCacheKeyField = "prompt_cache_key"
	// longestPromptCacheKey is how many characters OpenAI takes in one.
	longestPromptCacheKey = 64
)

// namePromptCache names the session to dispatch's backend, in the body of a
// request whose client doesn't. The name is in that body and nowhere else, so
// nothing takes it for one of the client's, and the rest of the body keeps its
// bytes. A client's own name stays as it is, and goes as its hash when it is
// longer than OpenAI takes.
func (r *OpenAIRouter) namePromptCache(body []byte, dispatch *providerDispatch, ctx *RequestContext) ([]byte, error) {
	if format := dispatch.targetFormat; format != llmprotocol.OpenAIChatV1 && format != llmprotocol.OpenAIResponsesV1 {
		return body, nil
	}
	own, name := gjson.GetBytes(body, promptCacheKeyField).Str, ""
	switch {
	case utf8.RuneCountInString(own) > longestPromptCacheKey:
		name = promptCacheName(own)
	case own == "" && r.takesPromptCacheName(ctx, dispatch.effectiveBackendModel()):
		name = sessionPromptCacheName(ctx)
	}
	if name == "" {
		return body, nil
	}
	return sjson.SetBytes(body, promptCacheKeyField, name)
}

// takesPromptCacheName reports a backend that is not known to refuse the field,
// for a decision that does not block it.
func (r *OpenAIRouter) takesPromptCacheName(ctx *RequestContext, model string) bool {
	if r == nil || r.Config == nil || slices.Contains(r.Config.ModelConfig[model].UnsupportedCapabilities, promptCacheKeyField) {
		return false
	}
	var ref *config.ModelRef
	if ctx != nil {
		ref = ctx.candidateModelRef(model)
	}
	params := r.dispatchRequestParamsForRef(ctx, ref)
	if params != nil && slices.ContainsFunc(params.BlockedParams, func(name string) bool { return strings.TrimSpace(name) == promptCacheKeyField }) {
		return false
	}
	_, refused := promptCacheRefusals.Load(r.promptCacheBackend(model))
	return !refused
}

// sessionPromptCacheName names the conversation of a request by its user, the
// session its client names, and the agent in that session. A session that the
// Router only derives has no name: single questions that share a long system
// prompt would each get one, and lose what the provider has kept of that prompt.
func sessionPromptCacheName(ctx *RequestContext) string {
	if ctx.SessionProvenance != SessionProvenanceHeader && ctx.SessionProvenance != SessionProvenanceHarness {
		return ""
	}
	return promptCacheName(sessionMemoScope(ctx) + "\x00" + ctx.requestAgentID())
}

// promptCacheName is id as a provider may see it: it shows no session and no
// person.
func promptCacheName(id string) string {
	return "vsr-" + hex.EncodeToString(conversationStartDigest("prompt-cache\n" + id))[:32]
}

// promptCacheRefusals are the backends that refused a request for the name the
// Router had put into it.
var promptCacheRefusals sync.Map

func (r *OpenAIRouter) promptCacheBackend(model string) string {
	address, name, _, _ := r.Config.ResolvePrimaryBackendForModel(model)
	return model + "\x00" + name + "\x00" + address
}

// notePromptCacheRefusal reports a reply that refuses the name sent to model, and
// keeps the name from that backend from then on. Some Chat APIs refuse any
// member they don't define: Groq says "property 'prompt_cache_key' is
// unsupported", Gemini "Unknown name \"prompt_cache_key\": Cannot find field".
func (r *OpenAIRouter) notePromptCacheRefusal(ctx *RequestContext, model string, status int, reply []byte, sent string) bool {
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity ||
		!bytes.Contains(reply, []byte(promptCacheKeyField)) || sent == "" || sent != sessionPromptCacheName(ctx) {
		return false
	}
	promptCacheRefusals.Store(r.promptCacheBackend(model), true)
	logging.ComponentWarnEvent("extproc", "prompt_cache_key_refused", map[string]interface{}{
		"request_id": ctx.RequestID, "model": model, "status": status,
	})
	return true
}

// withoutRefusedName is the failed call again, without the name the Router put
// into it, when its provider refuses that, and nil after any other failure. Like
// withoutRefusedThinking, it spends no candidate and no breaker hears of it.
func (f *sessionFallback) withoutRefusedName(outcome routing.Outcome) *routing.Call {
	r, ctx := f.session.router, f.session.ctx
	if outcome.Call == nil {
		return nil
	}
	body := outcome.Call.Request.Body
	model, sent := ctx.backendModelForCandidate(f.model()), gjson.GetBytes(body, promptCacheKeyField).Str
	if !r.notePromptCacheRefusal(ctx, model, outcome.Status, failedReplyBody(outcome), sent) {
		return nil
	}
	body, err := sjson.DeleteBytes(body, promptCacheKeyField)
	if err != nil {
		return nil
	}
	again := *outcome.Call
	again.Request.Body = body
	return &again
}
