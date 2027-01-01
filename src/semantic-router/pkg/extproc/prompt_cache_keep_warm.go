package extproc

import (
	"bytes"
	"container/list"
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"runtime/debug"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// Anthropic keeps a cached prompt for five minutes from the last time it read
// it. An agent sends its next request when its tools end, so after a build, a
// test suite or a subagent that ran longer, the provider holds nothing of the
// conversation any more and writes all of it again, at many times the price
// of a read. For a model with prompt_cache.keep_warm, the Router reads the
// prompt again itself shortly before the five minutes end, while the client's
// tools run: the same request with no output to generate, which costs a cache
// read. It stops at the session's next request, whichever Router serves it.

const (
	// warmPromptLifetime is how long the provider keeps a prompt it read, and
	// warmPromptInterval how long the Router waits before it reads it again:
	// the rest is the time a read may take to reach the provider.
	warmPromptLifetime = 5 * time.Minute
	warmPromptInterval = 270 * time.Second
	// warmPromptTimeout bounds one read. A prompt still cached reads in
	// seconds; one the provider dropped takes as long as its first read did.
	warmPromptTimeout = 2 * time.Minute
	// warmPromptBytes bounds the requests held at once, and warmPromptCalls
	// the reads in flight.
	warmPromptBytes = 256 << 20
	warmPromptCalls = 16
	// warmThreadTTL outlives the reads after one answer.
	warmThreadTTL = 90 * time.Minute

	// promptCacheKeepWarmSource marks the outcomes of a request's reads.
	promptCacheKeepWarmSource = "prompt_cache_keep_warm" // #nosec G101 -- outcome source, not a credential
)

var (
	// routerWarmPrompts outlives a configuration's generation, as the
	// sessions whose prompts it keeps do.
	routerWarmPrompts = newWarmPrompts(warmPromptInterval, warmPromptBytes)
	// routerWarmThreads is the last request of each agent thread, which a
	// Router that waits to read the thread's prompt again compares with its
	// own: another Router may have served a later one.
	routerWarmThreads = newSessionMemo("warm-thread", sessionMemoLimit, sessionMemoBytes)

	errWarmReadThinking = errors.New("a request with a thinking budget cannot leave out its output")
)

// sentPrompt is the request the Router last sent a provider for a client's
// request, as encoded, for a model that keeps its prompts warm.
type sentPrompt struct {
	thread sessionMemoKey
	// turn names this request among its thread's.
	turn string
	// model is the model as the request's record names it, backend the entry
	// of providers.models that serves it.
	model, backend string
	body           []byte
	// effort is where body sets its effort, which can take a header.
	effort *placedEffort
	// at is when the provider was sent the prompt.
	at time.Time
}

// warmPrompt is a sent prompt whose answer asked for tools that still run.
type warmPrompt struct {
	sentPrompt
	// caller holds what the request's credential and headers are read from.
	caller *RequestContext
	// record names the request's Replay record.
	record warmPromptRecord
	// session names what the Router remembers of the session's cache.
	session warmPromptSession
	// tokens is the part of the prompt the provider cached.
	tokens int
	// reads is how many times the Router has read the prompt again, and most
	// how many times it may.
	reads, most int
	// lease returns the router that serves now, so a read after a reload
	// uses the configuration in force.
	lease func() (*OpenAIRouter, func(), error)

	timer  *time.Timer
	cancel context.CancelFunc
}

type warmPromptRecord struct {
	request, replay, decision string
	recipe                    config.RecipeName
}

// warmPromptSession is where the Router keeps when a session's prompt was last
// read: the cache receipts under its state keys and, with the session policy
// on, its routing memory.
type warmPromptSession struct {
	keys   []string
	memory sessionMemoKey
	policy config.SessionPolicy
	// dated is when the Router last dated the prompt. A state from after it
	// is that of a later prompt of the session.
	dated time.Time
}

func warmPromptSessionOf(ctx *RequestContext) warmPromptSession {
	session := warmPromptSession{keys: []string{routingSessionStateKey(ctx), protectionSessionStateKey(ctx)}, dated: time.Now()}
	if ctx.routingMemory != nil {
		session.memory, session.policy = ctx.routingMemory.key, ctx.routingMemory.policy
	}
	return session
}

// readAt dates the session's cache of model from a read the Router made, so
// that a policy weighing a move sees the prompt as warm as it is. A state that
// is a later prompt's, as after a compaction, is left alone by every later read
// too: the time of this one would make it look like the read prompt's.
func (session *warmPromptSession) readAt(model string, at time.Time) {
	since := session.dated
	session.dated = at
	session.keys = slices.DeleteFunc(session.keys, func(key string) bool {
		return !sessiontelemetry.RecordCacheRead(key, model, since, at)
	})
	if session.policy.Enabled {
		session.policy.Enabled = session.memoryReadAt(model, since, at)
	}
}

// memoryReadAt is readAt for the routing memory and reports whether that is
// the read prompt's.
func (session *warmPromptSession) memoryReadAt(model string, since, at time.Time) bool {
	entry, ok := routerRoutingMemories.getLatest(session.memory, session.policy.TTL, at, laterRoutingMemory)
	if !ok {
		return false
	}
	memory, err := sessionpolicy.Decode([]byte(entry.value))
	if err != nil || !memory.ReadAgain(model, since, at) {
		return false
	}
	(&routingMemoryRequest{key: session.memory, policy: session.policy, memory: memory}).store()
	return true
}

// warmPrompts holds the prompts waiting to be read again, one for each agent
// thread.
type warmPrompts struct {
	interval time.Duration
	budget   int
	calls    chan struct{}

	mu       sync.Mutex
	byThread map[sessionMemoKey]*list.Element
	order    *list.List // front: the oldest
	bytes    int
}

func newWarmPrompts(interval time.Duration, budget int) *warmPrompts {
	return &warmPrompts{
		interval: interval, budget: budget, calls: make(chan struct{}, warmPromptCalls),
		byThread: make(map[sessionMemoKey]*list.Element), order: list.New(),
	}
}

// noteSentPrompt keeps the request the Router sends dispatch's backend, when
// its model keeps prompts warm. Whatever the model, the request is its
// thread's latest, so the thread's earlier prompt is not read again.
func (r *OpenAIRouter) noteSentPrompt(ctx *RequestContext, dispatch *providerDispatch, body []byte) {
	ctx.sentPrompt = nil
	if r == nil || !r.Config.KeepsPromptsWarm() || dispatch == nil || ctx.LooperRequest || ctx.Hop != nil {
		return
	}
	thread, ok := agentThread(ctx)
	if !ok {
		return
	}
	turn := rand.Text()
	routerWarmPrompts.drop(thread)
	routerWarmThreads.put(thread, turn, "", warmThreadTTL, time.Now())
	backend := dispatch.effectiveBackendModel()
	if dispatch.targetFormat != llmprotocol.AnthropicMessagesV1 || !r.Config.ModelConfig[backend].PromptCache.KeepWarm.Enabled {
		return
	}
	ctx.sentPrompt = &sentPrompt{
		thread: thread, turn: turn, model: dispatch.logicalModel, backend: backend, body: body, effort: dispatch.placedEffort, at: time.Now(),
	}
}

// agentThread names the conversation a request belongs to among those of its
// session: the main agent's and each subagent's, apart from the housekeeping
// calls the harness makes over the same conversation.
func agentThread(ctx *RequestContext) (sessionMemoKey, bool) {
	thread, ok := conversationThread(ctx)
	if !ok {
		return sessionMemoKey{}, false
	}
	thread.id += "\x00" + protectionSideRequestClass(ctx)
	return thread, true
}

// conversationThread is agentThread with the housekeeping calls, which read the
// conversation's cached prompt.
func conversationThread(ctx *RequestContext) (sessionMemoKey, bool) {
	scope, start := sessionMemoScope(ctx), ctx.conversationStart()
	if scope == "" || start == "" {
		return sessionMemoKey{}, false
	}
	agent, _ := protectionAgentID(ctx, ctx.protection)
	return sessionMemoKey{scope: scope, id: start + "\x00" + agent}, true
}

// keepPromptWarm has the prompt the answer was given to read again for as long
// as the tools the answer asks for run.
func (r *OpenAIRouter) keepPromptWarm(ctx *RequestContext, usage responseUsageMetrics) {
	sent := ctx.sentPrompt
	ctx.sentPrompt = nil
	if sent == nil || usage.invalid || ctx.StreamingAborted ||
		ctx.SemanticResponse == nil || ctx.SemanticResponse.StopReason != llmprotocol.StopToolCall {
		return
	}
	settings := r.Config.ModelConfig[sent.backend].PromptCache.KeepWarm
	tokens := usage.cachedPromptTokens + usage.cacheWriteTokens
	if tokens < settings.EffectiveMinPromptTokens() || cachesForAnHour(sent.body) || time.Since(sent.at) >= warmPromptLifetime {
		return
	}
	if latest, ok := routerWarmThreads.peekLocal(sent.thread, time.Now()); ok && latest.value != sent.turn {
		// The client gave up on this answer and asked again.
		return
	}
	routerWarmPrompts.add(&warmPrompt{
		sentPrompt: *sent, caller: warmPromptCaller(ctx), tokens: tokens, most: settings.EffectiveMaxReads(), lease: r.leaseServing(),
		record: warmPromptRecord{
			request: ctx.RequestID, replay: ctx.RouterReplayID, recipe: ctx.Routing.RecipeName(), decision: ctx.VSRSelectedDecisionName,
		},
		session: warmPromptSessionOf(ctx),
	})
}

// cachesForAnHour reports a prompt with a one-hour breakpoint, which outlives
// the tools as it is.
func cachesForAnHour(body []byte) bool {
	return bytes.Contains(body, []byte(`"ttl":"1h"`)) || bytes.Contains(body, []byte(`"ttl": "1h"`))
}

// warmPromptCaller is the part of a request's context a later call of the
// Router's for it needs: the credential it presents and the headers it copies.
func warmPromptCaller(ctx *RequestContext) *RequestContext {
	return &RequestContext{
		RequestID: ctx.RequestID, Headers: maps.Clone(ctx.Headers), SourceFormat: ctx.SourceFormat,
		delegatedCredential: ctx.delegatedCredential, callerCredential: ctx.callerCredential,
	}
}

// leaseServing returns how to lease the router that serves when it is called:
// r's own when no service installed it.
func (r *OpenAIRouter) leaseServing() func() (*OpenAIRouter, func(), error) {
	r.routerLearningMu.Lock()
	generation := r.generation
	r.routerLearningMu.Unlock()
	if generation == nil || generation.service == nil {
		return func() (*OpenAIRouter, func(), error) { return r, func() {}, nil }
	}
	return generation.service.lease
}

// add waits to read prompt again, in place of its thread's earlier one. The
// oldest prompts give way when the requests held grow past the budget.
func (w *warmPrompts) add(prompt *warmPrompt) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.dropLocked(prompt.thread)
	w.byThread[prompt.thread] = w.order.PushBack(prompt)
	w.bytes += len(prompt.body)
	w.waitLocked(prompt)
	for w.bytes > w.budget {
		w.dropLocked(w.order.Front().Value.(*warmPrompt).thread)
	}
}

// waitLocked sets the time of prompt's next read, from its last.
func (w *warmPrompts) waitLocked(prompt *warmPrompt) {
	prompt.timer = time.AfterFunc(max(0, time.Until(prompt.at.Add(w.interval))), func() { w.read(prompt) })
}

// drop stops reading a thread's prompt, a read in flight included.
func (w *warmPrompts) drop(thread sessionMemoKey) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.dropLocked(thread)
}

func (w *warmPrompts) dropLocked(thread sessionMemoKey) {
	element, ok := w.byThread[thread]
	if !ok {
		return
	}
	prompt := w.order.Remove(element).(*warmPrompt)
	delete(w.byThread, thread)
	w.bytes -= len(prompt.body)
	prompt.timer.Stop()
	if prompt.cancel != nil {
		prompt.cancel()
	}
}

// begin returns the context of prompt's next read, or false when the prompt
// is no longer its thread's.
func (w *warmPrompts) begin(prompt *warmPrompt) (context.Context, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	element, ok := w.byThread[prompt.thread]
	if !ok || element.Value.(*warmPrompt) != prompt {
		return nil, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), warmPromptTimeout)
	prompt.cancel = cancel
	return ctx, true
}

// end settles a read: the prompt waits for the next one, or is let go.
func (w *warmPrompts) end(prompt *warmPrompt, again bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	prompt.cancel()
	prompt.cancel = nil
	if element, ok := w.byThread[prompt.thread]; !ok || element.Value.(*warmPrompt) != prompt {
		return
	}
	if !again {
		w.dropLocked(prompt.thread)
		return
	}
	w.waitLocked(prompt)
}

// read reads prompt again, unless its thread went on meanwhile, on this
// Router or another.
func (w *warmPrompts) read(prompt *warmPrompt) {
	ctx, ok := w.begin(prompt)
	if !ok {
		return
	}
	again := false
	defer func() {
		if recovered := recover(); recovered != nil {
			// Nothing waits for a read, so nothing else may end with it.
			logging.Errorf("prompt cache keep_warm: recovered panic: %v\n%s", recovered, debug.Stack())
			again = false
		}
		w.end(prompt, again)
	}()
	select {
	case w.calls <- struct{}{}:
		defer func() { <-w.calls }()
	case <-ctx.Done():
		return
	}
	if latest, found := routerWarmThreads.getStored(prompt.thread, warmThreadTTL, time.Now()); found && latest.value != prompt.turn {
		return
	}
	router, release, err := prompt.lease()
	if err != nil {
		return
	}
	defer release()
	again = router.readPromptAgain(ctx, prompt) && prompt.reads < prompt.most
}

// readPromptAgain makes one read of prompt and reports whether the provider
// still held it.
func (r *OpenAIRouter) readPromptAgain(ctx context.Context, prompt *warmPrompt) bool {
	if !r.Config.ModelConfig[prompt.backend].PromptCache.KeepWarm.Enabled {
		return false
	}
	started := time.Now()
	usage, err := r.sendWarmRead(ctx, prompt)
	if errors.Is(ctx.Err(), context.Canceled) {
		// The tools ended meanwhile, and the client's own request reads the
		// prompt.
		return false
	}
	prompt.at, prompt.reads = started, prompt.reads+1
	verdict := metrics.PromptCacheKeptWarm
	switch {
	case err != nil:
		verdict = metrics.PromptCacheWarmReadFailed
	case usage.cachedPromptTokens < prompt.tokens/2:
		// The provider dropped it early and wrote it again just now, so
		// reading it once more is not worth the risk of paying that twice.
		verdict = metrics.PromptCacheRewritten
	}
	r.recordWarmRead(prompt, verdict, usage, time.Since(started), err)
	if err == nil {
		// A prompt the provider had dropped is written again, so it is warm
		// from now on too.
		prompt.session.readAt(prompt.model, started)
	}
	return verdict == metrics.PromptCacheKeptWarm
}

// sendWarmRead sends prompt's request again with no output to generate.
func (r *OpenAIRouter) sendWarmRead(ctx context.Context, prompt *warmPrompt) (responseUsageMetrics, error) {
	dispatch, err := r.resolveProviderDispatch(prompt.backend, "", false)
	if err != nil {
		return responseUsageMetrics{}, err
	}
	dispatch.placedEffort = prompt.effort
	body, err := warmReadBody(prompt.body)
	if err != nil {
		return responseUsageMetrics{}, err
	}
	reply, status, err := r.dispatchProviderHTTP(ctx, prompt.caller, dispatch, providerCall{
		name: promptCacheKeepWarmSource, body: body, headers: fallbackRequestHeaders(prompt.caller, dispatch, nil), timeout: warmPromptTimeout,
	})
	if err != nil {
		if status != 0 {
			return responseUsageMetrics{}, fmt.Errorf("the provider answered HTTP %d", status)
		}
		return responseUsageMetrics{}, err
	}
	if status != http.StatusOK {
		return responseUsageMetrics{}, fmt.Errorf("the provider answered HTTP %d", status)
	}
	engine, err := protocolEngineFor(r.ProtocolCodecs, nil)
	if err != nil {
		return responseUsageMetrics{}, err
	}
	decoded, err := engine.TranslateResponse(dispatch.targetFormat, dispatch.targetFormat, reply, nil)
	if err != nil {
		return responseUsageMetrics{}, err
	}
	usage := responseUsageFromSemanticUsage(decoded.Response.Usage)
	if usage.invalid {
		return usage, errors.New("the provider reported no usage")
	}
	return usage, nil
}

// warmReadBody is a Messages request that reads the prompt of body and
// generates nothing: max_tokens 0, not streamed. Everything else stays as it
// was sent, since thinking, effort and tool_choice are part of what the
// provider caches. A request that must produce output, for its tool_choice or
// output format, generates one token instead, and one with a thinking budget,
// which max_tokens has to exceed, cannot be read this way.
func warmReadBody(body []byte) ([]byte, error) {
	if gjson.GetBytes(body, "thinking.type").String() == "enabled" {
		return nil, errWarmReadThinking
	}
	limit := 0
	switch choice := gjson.GetBytes(body, "tool_choice.type").String(); {
	case choice == "any", choice == "tool", gjson.GetBytes(body, "output_config.format").Exists():
		limit = 1
	}
	body, err := sjson.SetBytes(body, "max_tokens", limit)
	if err != nil {
		return nil, err
	}
	return sjson.DeleteBytes(body, "stream")
}

// recordWarmRead counts a read and its cost, and adds it to the record of the
// request whose prompt it read, whose own cost stays as it was.
func (r *OpenAIRouter) recordWarmRead(prompt *warmPrompt, verdict string, usage responseUsageMetrics, took time.Duration, failure error) {
	metrics.RecordPromptCacheWarmRead(prompt.model, verdict)
	fields := map[string]interface{}{
		"request_id": prompt.record.request, "model": prompt.model, "verdict": verdict, "read": prompt.reads,
		"prompt_tokens": usage.promptTokens, "cached_prompt_tokens": usage.cachedPromptTokens,
		"cache_write_tokens": usage.cacheWriteTokens, "duration_ms": took.Milliseconds(),
	}
	outcome := routerreplay.Outcome{
		Timestamp: time.Now().UTC(), Source: promptCacheKeepWarmSource, Target: "model", TargetRef: prompt.model, Verdict: verdict,
		Metadata: map[string]string{
			"read":                 strconv.Itoa(prompt.reads),
			"prompt_tokens":        strconv.Itoa(usage.promptTokens),
			"cached_prompt_tokens": strconv.Itoa(usage.cachedPromptTokens),
			"cache_write_tokens":   strconv.Itoa(usage.cacheWriteTokens),
			"completion_tokens":    strconv.Itoa(usage.completionTokens),
		},
	}
	if failure != nil {
		fields["error"], outcome.Reason = failure.Error(), "call_failed"
	} else if cost, currency, ok := r.warmReadCost(prompt.model, usage); ok {
		metrics.RecordModelCost(prompt.model, currency, cost)
		fields["cost"], fields["currency"] = cost, currency
		outcome.Metadata["cost"] = strconv.FormatFloat(cost, 'f', -1, 64)
		outcome.Metadata["currency"] = currency
	}
	logging.ComponentEvent("extproc", promptCacheKeepWarmSource, fields)
	if prompt.record.replay == "" {
		return
	}
	recorder := r.ReplayRecorders[config.RoutingDecisionKey(prompt.record.recipe, prompt.record.decision)]
	if recorder == nil {
		recorder = r.ReplayRecorder
	}
	if recorder != nil {
		recorder.TryAppendOutcome(prompt.record.replay, outcome)
	}
}

func (r *OpenAIRouter) warmReadCost(model string, usage responseUsageMetrics) (float64, string, bool) {
	var rates *config.ModelPricing
	if pricing, ok := r.Config.GetFullModelPricing(model); ok {
		rates = &pricing
	}
	cost, currency, _, ok := responseCost(usage, rates)
	return cost, currency, ok
}
