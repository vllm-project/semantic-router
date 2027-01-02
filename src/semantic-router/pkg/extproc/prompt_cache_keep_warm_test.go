package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// warmTestInterval stands in for the 270 seconds between two reads.
const warmTestInterval = 60 * time.Millisecond

// warmCall is one request the provider got.
type warmCall struct {
	body   map[string]any
	header http.Header
}

// read reports a request that generates nothing, as only the Router's own
// reads do in these tests.
func (c warmCall) read() bool { return c.body["max_tokens"] == float64(0) }

// warmProvider is a Messages backend that asks for a tool until the
// conversation ends with one's result, and reports what it cached: the whole
// prompt written on a client's request, and cached of it on a read.
type warmProvider struct {
	mu     sync.Mutex
	calls  []warmCall
	cached int
	status int
	stop   string
	bound  bool // refuses thinking
	steady bool // refuses an effort in the conversation
}

func (p *warmProvider) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	call := warmCall{header: r.Header.Clone()}
	_ = json.NewDecoder(r.Body).Decode(&call.body)
	p.mu.Lock()
	p.calls = append(p.calls, call)
	cached, status, stop, bound, steady := p.cached, p.status, p.stop, p.bound, p.steady
	p.mu.Unlock()
	if body, _ := json.Marshal(call.body); steady && effortsIn(body) > 0 {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"messages.2.output_config: Extra inputs are not permitted"}}`))
		return
	}
	if places := thinkingIn(call.body); bound && len(places) > 0 {
		refuseThinking(w, places[0], 1)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	if call.body["model"] == "fail-model" {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}`))
		return
	}
	reply := map[string]any{"id": "msg_1", "type": "message", "role": "assistant", "model": call.body["model"]}
	usage := map[string]any{"input_tokens": 2, "output_tokens": 40, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 30000}
	switch {
	case call.read() && status != 0:
		w.WriteHeader(status)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"api_error","message":"down"}}`))
		return
	case call.read():
		reply["content"], reply["stop_reason"] = []any{}, "max_tokens"
		usage["output_tokens"], usage["cache_read_input_tokens"], usage["cache_creation_input_tokens"] = 0, cached, 30000-cached
	case stop != "":
		reply["content"], reply["stop_reason"] = []any{map[string]any{"type": "text", "text": "done"}}, stop
	default:
		reply["content"] = []any{map[string]any{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": map[string]any{"command": "make"}}}
		reply["stop_reason"] = "tool_use"
	}
	reply["usage"] = usage
	if call.body["stream"] == true {
		writeMessagesStream(w, reply)
		return
	}
	_ = json.NewEncoder(w).Encode(reply)
}

// writeMessagesStream sends a reply of one content block as Anthropic streams
// it: the prompt's usage first, the output's and the stop reason at the end.
func writeMessagesStream(w http.ResponseWriter, reply map[string]any) {
	w.Header().Set("Content-Type", "text/event-stream")
	send := func(event map[string]any) {
		data, _ := json.Marshal(event)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event["type"], data)
	}
	stop, usage, content := reply["stop_reason"], reply["usage"].(map[string]any), reply["content"].([]any)
	reply["content"], reply["stop_reason"] = []any{}, nil
	send(map[string]any{"type": "message_start", "message": reply})
	for index, entry := range content {
		block, deltas := entry.(map[string]any), []map[string]any{}
		switch block["type"] {
		case "tool_use":
			input, _ := json.Marshal(block["input"])
			deltas = append(deltas, map[string]any{"type": "input_json_delta", "partial_json": string(input)})
			block["input"] = map[string]any{}
		case "thinking":
			deltas = append(deltas, map[string]any{"type": "thinking_delta", "thinking": block["thinking"]}, map[string]any{"type": "signature_delta", "signature": block["signature"]})
			block["thinking"], block["signature"] = "", ""
		default:
			deltas = append(deltas, map[string]any{"type": "text_delta", "text": block["text"]})
			block["text"] = ""
		}
		send(map[string]any{"type": "content_block_start", "index": index, "content_block": block})
		for _, delta := range deltas {
			send(map[string]any{"type": "content_block_delta", "index": index, "delta": delta})
		}
		send(map[string]any{"type": "content_block_stop", "index": index})
	}
	send(map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": stop}, "usage": map[string]any{"output_tokens": usage["output_tokens"]}})
	send(map[string]any{"type": "message_stop"})
}

func (p *warmProvider) reads() []warmCall {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []warmCall
	for _, call := range p.calls {
		if call.read() {
			out = append(out, call)
		}
	}
	return out
}

func (p *warmProvider) set(change func(*warmProvider)) {
	p.mu.Lock()
	defer p.mu.Unlock()
	change(p)
}

// keepWarm turns keep_warm on for the plain-msg model, with settings.
func keepWarm(settings string) func(string) string {
	return func(document string) string {
		return strings.Replace(document, "    - name: plain-msg\n", "    - name: plain-msg\n      prompt_cache: {automatic: true, keep_warm: "+settings+"}\n", 1)
	}
}

// held is the size of the requests w keeps to read again.
func (w *warmPrompts) held() int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.bytes
}

// newWarmHarness serves servedModelConfig with a provider that caches
// prompts, and reads each again every warmTestInterval.
func newWarmHarness(t *testing.T, edits ...func(string) string) (*servedModelHarness, *warmProvider) {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	prompts := routerWarmPrompts
	routerWarmPrompts = newWarmPrompts(warmTestInterval, warmPromptBytes)
	t.Cleanup(func() { routerWarmPrompts = prompts })
	provider := &warmProvider{cached: 30000}
	server := httptest.NewServer(provider)
	t.Cleanup(server.Close)
	document := strings.ReplaceAll(servedModelConfig, "BACKEND", strings.TrimPrefix(server.URL, "http://"))
	for _, edit := range edits {
		document = edit(document)
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	router := newLooperRouter(t, cfg)
	opts := routing.DefaultOptions
	opts.ExecutesFallback = true
	return &servedModelHarness{
		router: router, engine: routing.NewEngine(router, opts), set: router.upstreamSet(), backend: &servedModelBackend{},
	}, provider
}

// warmRequest is an agent's request with one user turn, and the turn's tool
// call and result once answered.
func warmRequest(t *testing.T, question string, answered bool, extra map[string]any) string {
	t.Helper()
	messages := []any{map[string]any{"role": "user", "content": question}}
	if answered {
		messages = append(messages,
			map[string]any{"role": "assistant", "content": []any{map[string]any{
				"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": map[string]any{"command": "make"},
			}}},
			map[string]any{"role": "user", "content": []any{map[string]any{
				"type": "tool_result", "tool_use_id": "toolu_1", "content": "built",
			}}})
	}
	request := map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 4096, "system": "You build software.", "messages": messages,
		"tools": []any{map[string]any{"name": "Bash", "input_schema": map[string]any{"type": "object"}}},
	}
	for name, value := range extra {
		request[name] = value
	}
	body, err := json.Marshal(request)
	require.NoError(t, err)
	return string(body)
}

func warmSession(t *testing.T) []routing.HeaderField {
	return []routing.HeaderField{
		{Name: "x-claude-code-session-id", Value: t.Name()}, {Name: "anthropic-beta", Value: "some-feature-2026-01-01"},
	}
}

func warmOutcomes(t *testing.T, h *servedModelHarness, id string) []routerreplay.Outcome {
	t.Helper()
	record, found := h.router.findRouterReplayRecord(id)
	require.True(t, found)
	var out []routerreplay.Outcome
	for _, outcome := range record.Outcomes {
		if outcome.Source == promptCacheKeepWarmSource {
			out = append(out, outcome)
		}
	}
	return out
}

// While the client's tools run, the Router reads the prompt again as the
// provider was sent it, with nothing to generate, up to max_reads times, and
// the request's record says what each read cost.
func TestAPromptIsReadAgainWhileToolsRun(t *testing.T) {
	for name, stream := range map[string]bool{"streamed": true, "whole": false} {
		t.Run(name, func(t *testing.T) { requirePromptReadAgain(t, stream) })
	}
}

func requirePromptReadAgain(t *testing.T, stream bool) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 2}"))
	extra := map[string]any{"thinking": map[string]any{"type": "adaptive"}, "stream": stream}
	answer := h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, extra), warmSession(t)...)
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))

	require.Eventually(t, func() bool { return len(warmOutcomes(t, h, answer.record.ID)) == 2 }, 5*time.Second, 5*time.Millisecond)
	time.Sleep(4 * warmTestInterval)
	reads := provider.reads()
	require.Len(t, reads, 2, "no read beyond max_reads")

	provider.mu.Lock()
	sent := provider.calls[0]
	provider.mu.Unlock()
	for _, read := range reads {
		require.NotContains(t, read.body, "stream")
		require.Equal(t, sent.header.Get("anthropic-beta"), read.header.Get("anthropic-beta"))
		require.NotEmpty(t, read.header.Get("anthropic-version"))
		for _, field := range []string{"model", "system", "messages", "tools", "thinking"} {
			require.Equal(t, sent.body[field], read.body[field], "%s changed, so the provider would not find the prompt", field)
		}
	}
	for index, outcome := range warmOutcomes(t, h, answer.record.ID) {
		require.Equal(t, "kept", outcome.Verdict)
		require.Equal(t, "plain-msg", outcome.TargetRef)
		require.Equal(t, fmt.Sprint(index+1), outcome.Metadata["read"])
		require.Equal(t, "30000", outcome.Metadata["cached_prompt_tokens"])
		// 30000 tokens at 0.1 and 2 at 1.0 a million.
		require.Equal(t, "0.003002", outcome.Metadata["cost"])
	}
}

// A read keeps the prompt in the provider's cache, so the session's cache
// receipt and its routing memory date the cache from the read, not from the
// last answer. A policy that weighs a move would take it for expired otherwise.
func TestAReadDatesTheSessionsCache(t *testing.T) {
	h, _ := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 1}"), withSessionPolicy)
	answer := h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...)
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	routerWarmPrompts.mu.Lock()
	require.Len(t, routerWarmPrompts.byThread, 1)
	session := routerWarmPrompts.order.Front().Value.(*warmPrompt).session
	routerWarmPrompts.mu.Unlock()

	receipts := func() (out []time.Time) {
		for _, key := range session.keys {
			if snapshot, ok := sessiontelemetry.PeekRouterSessionSnapshot(key, time.Now()); ok && snapshot.LastCacheReceipt != nil {
				out = append(out, snapshot.LastCacheReceipt.At)
			}
		}
		return out
	}
	memory := func() *sessionpolicy.Memory {
		entry, ok := routerRoutingMemories.peekLocal(session.memory, time.Now())
		require.True(t, ok)
		memory, err := sessionpolicy.Decode([]byte(entry.value))
		require.NoError(t, err)
		require.Len(t, memory.Warm, 1)
		return memory
	}
	answered := receipts()
	require.NotEmpty(t, answered)
	aged := memory()
	aged.Warm[0].LastUsedAt -= 600
	(&routingMemoryRequest{key: session.memory, policy: session.policy, memory: aged}).store()

	require.Eventually(t, func() bool { return memory().Warm[0].LastUsedAt > aged.Warm[0].LastUsedAt }, 5*time.Second, 5*time.Millisecond)
	require.WithinDuration(t, time.Now(), time.Unix(memory().Warm[0].LastUsedAt, 0), 10*time.Second)
	for index, at := range receipts() {
		require.True(t, at.After(answered[index]), "the receipt still dates from the answer")
	}
}

// After a compaction the old prompt can still be read, but the session's cache
// is the compacted prompt's. No read of the old one dates it, not even one that
// starts later than an earlier read.
func TestReadsOfAnOldPromptLeaveTheCompactedOneAlone(t *testing.T) {
	h, _ := newWarmHarness(t, keepWarm("{enabled: true}"), withSessionPolicy)
	answer := h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...)
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	routerWarmPrompts.mu.Lock()
	require.Len(t, routerWarmPrompts.byThread, 1)
	prompt := routerWarmPrompts.order.Front().Value.(*warmPrompt)
	routerWarmPrompts.mu.Unlock()
	routerWarmPrompts.drop(prompt.thread)
	session, model, keys := prompt.session, prompt.model, slices.Clone(prompt.session.keys)

	compacted := session.dated.Add(time.Minute)
	for _, key := range keys {
		sessiontelemetry.RecordSessionUsage(sessiontelemetry.SessionUsageParams{
			SessionID: key, Model: model, PromptTokens: 2000, CacheWriteTokens: 1800, CacheReported: true, Timestamp: compacted,
		})
	}
	entry, ok := routerRoutingMemories.peekLocal(session.memory, time.Now())
	require.True(t, ok)
	memory, err := sessionpolicy.Decode([]byte(entry.value))
	require.NoError(t, err)
	memory.LastAt = compacted.Unix()
	memory.Warm[0].LastUsedAt = compacted.Unix()
	(&routingMemoryRequest{key: session.memory, policy: session.policy, memory: memory}).store()

	for read := 1; read <= 3; read++ {
		session.readAt(model, compacted.Add(time.Duration(read)*4*time.Minute))
		for _, key := range keys {
			snapshot, found := sessiontelemetry.PeekRouterSessionSnapshot(key, compacted)
			require.True(t, found)
			require.True(t, snapshot.LastCacheReceipt.At.Equal(compacted), "read %d dated the compacted prompt's receipt", read)
		}
		entry, _ = routerRoutingMemories.peekLocal(session.memory, time.Now())
		memory, err = sessionpolicy.Decode([]byte(entry.value))
		require.NoError(t, err)
		require.Equal(t, compacted.Unix(), memory.Warm[0].LastUsedAt, "read %d dated the compacted prompt's memory", read)
	}
}

// A session's next request, or its answer's end, leaves nothing to keep warm.
func TestTheNextRequestStopsTheReads(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true}"))
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...).status)
	provider.set(func(p *warmProvider) { p.stop = "end_turn" })
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", true, nil), warmSession(t)...).status)
	time.Sleep(4 * warmTestInterval)
	require.Empty(t, provider.reads())
	require.Zero(t, routerWarmPrompts.held(), "the Router still holds the request")
}

// A subagent of the session goes on while the main agent waits for it, so
// only a thread's own requests stop its reads.
func TestASubagentsRequestsLeaveTheMainAgentsPromptWarm(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 1}"))
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...).status)
	provider.set(func(p *warmProvider) { p.stop = "end_turn" })
	subagent := append(warmSession(t), routing.HeaderField{Name: "x-claude-code-agent-id", Value: "agent-1"})
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG read the log", false, nil), subagent...).status)
	require.Eventually(t, func() bool { return len(provider.reads()) == 1 }, 5*time.Second, 5*time.Millisecond)
	require.Contains(t, fmt.Sprint(provider.reads()[0].body["messages"]), "build it")
}

// The session's next request may reach another Router, which the shared
// session memory tells this one of.
func TestARequestOnAnotherRouterStopsTheReads(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true}"))
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...).status)
	routerWarmPrompts.mu.Lock()
	require.Len(t, routerWarmPrompts.byThread, 1)
	for thread := range routerWarmPrompts.byThread {
		routerWarmThreads.put(thread, "a later turn", "", warmThreadTTL, time.Now())
	}
	routerWarmPrompts.mu.Unlock()
	time.Sleep(4 * warmTestInterval)
	require.Empty(t, provider.reads())
}

// The prompt of the model that answered is kept, not that of one that failed.
func TestAFallbacksPromptIsKeptWarm(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 1}"))
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "HANDOFFMSG build it", false, nil), warmSession(t)...).status)
	require.Eventually(t, func() bool { return len(provider.reads()) == 1 }, 5*time.Second, 5*time.Millisecond)
	require.Equal(t, "plain-msg", provider.reads()[0].body["model"])
}

// A backend that takes each user's own credential gets the request's again.
func TestAReadPresentsTheRequestsCredential(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true, max_reads: 1}"), func(document string) string {
		document = strings.Replace(document, "{name: fake-plain-msg, ", "{name: fake-plain-msg, auth: {credential: delegated}, ", 1)
		return strings.Replace(document, "  services:\n", "  services:\n    authz: {delegated_credential: {enabled: true}}\n", 1)
	})
	header := append(warmSession(t),
		routing.HeaderField{Name: "x-authz-user-id", Value: "user-1"},
		routing.HeaderField{Name: "x-vsr-delegated-credential", Value: "the-users-key"})
	answer := h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), header...)
	require.Equal(t, http.StatusOK, answer.status, string(answer.body))
	require.Eventually(t, func() bool { return len(provider.reads()) == 1 }, 5*time.Second, 5*time.Millisecond)
	read := provider.reads()[0].header
	require.Equal(t, "the-users-key", read.Get("x-api-key"))
	require.Empty(t, read.Get("x-vsr-delegated-credential"))
	require.Empty(t, read.Get("x-claude-code-session-id"), "the read carries none of the client's own headers")
}

func TestAReadThatFailsOrFindsNothingIsTheLast(t *testing.T) {
	for name, check := range map[string]struct {
		change  func(*warmProvider)
		verdict string
	}{
		"the provider dropped the prompt": {func(p *warmProvider) { p.cached = 4000 }, "rewritten"},
		"the provider answers an error":   {func(p *warmProvider) { p.status = http.StatusServiceUnavailable }, "failed"},
	} {
		t.Run(name, func(t *testing.T) {
			h, provider := newWarmHarness(t, keepWarm("{enabled: true}"))
			provider.set(check.change)
			answer := h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...)
			require.Eventually(t, func() bool { return len(warmOutcomes(t, h, answer.record.ID)) == 1 }, 5*time.Second, 5*time.Millisecond)
			time.Sleep(4 * warmTestInterval)
			require.Len(t, provider.reads(), 1)
			require.Equal(t, check.verdict, warmOutcomes(t, h, answer.record.ID)[0].Verdict)
		})
	}
}

func TestPromptsNotWorthAReadAreLeftAlone(t *testing.T) {
	hour := map[string]any{"system": []any{map[string]any{
		"type": "text", "text": "You build software.", "cache_control": map[string]any{"type": "ephemeral", "ttl": "1h"},
	}}}
	for name, check := range map[string]struct {
		settings, question string
		stop               string
		extra              map[string]any
	}{
		"keep_warm is off":           {settings: "{enabled: false}", question: "PLAINMSG build it"},
		"the turn ended":             {settings: "{enabled: true}", question: "PLAINMSG build it", stop: "end_turn"},
		"a small prompt":             {settings: "{enabled: true, min_prompt_tokens: 30001}", question: "PLAINMSG build it"},
		"cached for an hour":         {settings: "{enabled: true}", question: "PLAINMSG build it", extra: hour},
		"a model without the switch": {settings: "{enabled: true}", question: "SILENTANSWER build it"},
		"a thinking budget": {
			settings: "{enabled: true}", question: "PLAINMSG build it",
			extra: map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 1024}},
		},
	} {
		t.Run(name, func(t *testing.T) {
			h, provider := newWarmHarness(t, keepWarm(check.settings))
			provider.set(func(p *warmProvider) { p.stop = check.stop })
			require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, check.question, false, check.extra), warmSession(t)...).status)
			time.Sleep(4 * warmTestInterval)
			require.Empty(t, provider.reads())
		})
	}
}

// A reload that turns keep_warm off ends the reads of the prompts held.
func TestAReloadCanTurnTheReadsOff(t *testing.T) {
	h, provider := newWarmHarness(t, keepWarm("{enabled: true}"))
	routerWarmPrompts.interval = 10 * warmTestInterval
	service := NewRouterService(h.router)
	parsed, err := config.ParseYAMLBytes([]byte(strings.ReplaceAll(servedModelConfig, "BACKEND", "127.0.0.1:9")))
	require.NoError(t, err)
	off := newLooperRouter(t, parsed)
	require.Equal(t, http.StatusOK, h.send(t, "/v1/messages", warmRequest(t, "PLAINMSG build it", false, nil), warmSession(t)...).status)
	require.NotZero(t, routerWarmPrompts.held())
	require.NoError(t, service.Swap(off, nil))
	require.Eventually(t, func() bool { return routerWarmPrompts.held() == 0 }, 5*time.Second, 5*time.Millisecond)
	require.Empty(t, provider.reads())
}

func TestTheOldestPromptsGiveWayPastTheBudget(t *testing.T) {
	prompts := newWarmPrompts(time.Hour, 100)
	add := func(name string, size int) {
		prompts.add(&warmPrompt{sentPrompt: sentPrompt{thread: sessionMemoKey{scope: "s", id: name}, body: make([]byte, size), at: time.Now()}})
	}
	held := func() string {
		var names []string
		for element := prompts.order.Front(); element != nil; element = element.Next() {
			names = append(names, element.Value.(*warmPrompt).thread.id)
		}
		return strings.Join(names, " ")
	}
	add("a", 40)
	add("b", 40)
	add("c", 40)
	require.Equal(t, "b c", held())
	add("b", 60)
	require.Equal(t, "c b", held())
	require.Equal(t, 100, prompts.held())
	add("d", 101)
	require.Empty(t, held())
	require.Zero(t, prompts.held())
}

func TestWarmReadBodyChangesOnlyTheOutput(t *testing.T) {
	for name, check := range map[string]struct{ body, want string }{
		"a streamed request": {`{"model":"m","max_tokens":64000,"messages":[],"stream":true}`, `{"model":"m","max_tokens":0,"messages":[]}`},
		"a required tool":    {`{"max_tokens":9,"tool_choice":{"type":"any"}}`, `{"max_tokens":1,"tool_choice":{"type":"any"}}`},
		"a named tool":       {`{"max_tokens":9,"tool_choice":{"type":"tool","name":"t"}}`, `{"max_tokens":1,"tool_choice":{"type":"tool","name":"t"}}`},
		"an output format":   {`{"max_tokens":9,"output_config":{"format":{"type":"json_schema"}}}`, `{"max_tokens":1,"output_config":{"format":{"type":"json_schema"}}}`},
		"an effort, and no format": {
			`{"max_tokens":9,"output_config":{"effort":"high"},"thinking":{"type":"adaptive"}}`,
			`{"max_tokens":0,"output_config":{"effort":"high"},"thinking":{"type":"adaptive"}}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			body := []byte(check.body)
			got, err := warmReadBody(body)
			require.NoError(t, err)
			require.JSONEq(t, check.want, string(got))
			require.Equal(t, check.body, string(body), "the request held changed")
		})
	}
	_, err := warmReadBody([]byte(`{"max_tokens":9000,"thinking":{"type":"enabled","budget_tokens":8000}}`))
	require.ErrorIs(t, err, errWarmReadThinking)
}

// A call the Router makes itself carries as large a body as a client may send:
// a long session with pictures has to reach a fallback, and have its prompt
// read again, as it reached its first model.
func TestTheRoutersOwnCallsCarryALargeConversation(t *testing.T) {
	harness, provider := newWarmHarness(t)
	dispatch, err := harness.router.resolveProviderDispatch("plain-msg", "", false)
	require.NoError(t, err)
	body, err := json.Marshal(map[string]any{
		"model": "plain-msg", "max_tokens": 0, "messages": []any{map[string]any{"role": "user", "content": strings.Repeat("picture ", 20<<20/8)}},
	})
	require.NoError(t, err)
	caller := &RequestContext{RequestID: "large", TraceContext: t.Context(), Headers: map[string]string{}}
	_, status, err := harness.router.dispatchProviderHTTP(t.Context(), caller, dispatch, providerCall{name: "large", body: body, timeout: time.Minute})
	require.NoError(t, err)
	require.Equal(t, http.StatusOK, status)
	require.Len(t, provider.reads(), 1)
}
