package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// loopSummary is what a client puts in place of its older turns. By itself it
// matches no keyword of loopConfig, so it would be routed by the default
// decision.
const loopSummary = "Earlier turns, shortened: the files were read and the tests pass. Go on with the next step."

// loopClients are the clients of a loop on model, which another decision than
// their summary's holds. A client of chat-a holds ids the Router shortened, and
// a Messages client of chat-b ids the codec made.
var loopClients = []struct {
	name   string
	client llmprotocol.WireFormat
	model  string
}{
	{"messages", llmprotocol.AnthropicMessagesV1, "claude-a"},
	{"messages on chat-a", llmprotocol.AnthropicMessagesV1, "chat-a"},
	{"messages on chat-b", llmprotocol.AnthropicMessagesV1, "chat-b"},
	{"responses", llmprotocol.OpenAIResponsesV1, "gpt-a"},
	{"chat", llmprotocol.OpenAIChatV1, "chat-a"},
}

// conversationKey is the digest of the key protection holds the request's
// conversation under.
func conversationKey(call servedCall) string {
	return call.record.Learning.Protection.Identity.MemoryKeyHash
}

// requireHeld checks that a turn went on with its loop, on the work decision
// and model, asking no routing question.
func requireHeld(t *testing.T, call servedCall, model string) {
	t.Helper()
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Equal(t, []string{model}, call.called)
	require.Equal(t, "work", call.record.Decision)
	require.Equal(t, toolTurnHoldReason, protectionReason(call))
}

// secondLoop runs a session to the middle of the loop of its second
// instruction, and returns the key of its conversation.
func (agent *loopAgent) secondLoop(t *testing.T, model string) string {
	t.Helper()
	key := conversationKey(agent.instruct(t, "WORK through the files"))
	agent.answer("package a")
	agent.say("The files are read.")
	require.Equal(t, []string{model}, agent.instruct(t, "WORK on the tests too").called)
	requireHeld(t, agent.toolTurn(t, "ok"), model)
	return key
}

// A client that puts a summary in place of its older turns in the middle of a
// loop changes how its conversation starts and how many turns it counts. The
// loop is known by the tool call it answers: it keeps its decision and model,
// and the conversation its key, on the requests after it as well.
func TestALoopIsKnownByTheCallItAnswers(t *testing.T) {
	for _, tc := range loopClients {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tc.name, stream), func(t *testing.T) {
				agent := newLoopAgent(t, tc.client, withLoopModels(tc.model, "claude-b"))
				agent.stream = stream
				key := agent.secondLoop(t, tc.model)

				agent.answer("package b")
				agent.shorten(loopSummary)
				rewritten := agent.send(t)
				requireHeld(t, rewritten, tc.model)
				require.Equal(t, key, conversationKey(rewritten))
				for range 2 {
					requireHeld(t, agent.toolTurn(t, "package c"), tc.model)
				}

				agent.answer("ok")
				agent.say("The tests are written.")
				next := agent.instruct(t, "Write the notes")
				require.Equal(t, "default", next.record.Decision, "a new instruction is decided")
				require.Equal(t, key, conversationKey(next), "as the conversation's next turn")
			})
		}
	}
}

// A client may drop turns from the middle of its history only: the
// conversation starts as before, but counts fewer turns than when the loop's
// instruction was decided.
func TestALoopKeepsItsStepWhenItsClientDropsEarlierTurns(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.instruct(t, "Say what the repository is for")
	agent.answer("A router.")
	agent.say("It routes requests.")
	agent.instruct(t, "WORK through the files")
	agent.answer("package a")
	agent.history = append(agent.history[:1:1], agent.history[agent.reply:]...)
	requireHeld(t, agent.send(t), "claude-a")
	requireHeld(t, agent.toolTurn(t, "package b"), "claude-a")
}

// A turn the agent's harness wrote, such as the notice that a background task
// ended, goes on with the loop before it, in a shortened history as well.
func TestAHarnessTurnAfterAShortenedHistoryGoesOnWithItsLoop(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	key := agent.secondLoop(t, "claude-a")
	agent.answer("package b")
	agent.shorten(loopSummary)
	agent.say("Waiting for the build.")
	notified := agent.instruct(t, "<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n</task-notification>")
	require.Equal(t, []string{"claude-a"}, notified.called)
	require.Equal(t, harnessTurnHoldReason, protectionReason(notified))
	require.Equal(t, key, conversationKey(notified))
	requireHeld(t, agent.toolTurn(t, "ok"), "claude-a")
}

// The user's words end a loop, also when they come with the result of its last
// call: they are decided, in a shortened history as in a whole one.
func TestTheUsersWordsAfterAShortenedHistoryAreDecided(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	key := agent.secondLoop(t, "claude-a")
	agent.answer("package b")
	agent.shorten(loopSummary)
	requireHeld(t, agent.send(t), "claude-a")
	agent.answer("package c")
	next := agent.instruct(t, "Now write the notes")
	require.Equal(t, "default", next.record.Decision)
	require.NotEqual(t, toolTurnHoldReason, protectionReason(next))
	require.Equal(t, key, conversationKey(next))
}

// Two conversations of one session, in turns, whose client gives both the same
// new opening. Each loop goes on as its own, and so does each conversation's
// next instruction: what tells them apart is the calls in their histories.
func TestConversationsShortenedAlikeStayApart(t *testing.T) {
	a := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	b := a.beside()
	keyA := conversationKey(a.instruct(t, "WORK through the files"))
	keyB := conversationKey(b.instruct(t, "Say what the repository is for"))
	require.NotEqual(t, keyA, keyB)

	a.answer("package a")
	b.answer("A router.")
	a.shorten(loopSummary)
	b.shorten(loopSummary)
	for range 2 {
		requireHeld(t, a.send(t), "claude-a")
		answered := b.send(t)
		require.Equal(t, []string{"chat-b"}, answered.called, string(answered.body))
		require.Equal(t, "default", answered.record.Decision)
		require.Equal(t, toolTurnHoldReason, protectionReason(answered))
		require.Equal(t, keyB, conversationKey(answered))
		a.answer("package b")
		b.answer("Go code.")
	}

	a.say("The files are read.")
	b.say("It is a router.")
	require.Equal(t, keyA, conversationKey(a.instruct(t, "WORK on the tests too")))
	require.Equal(t, keyB, conversationKey(b.instruct(t, "And what is it written in?")))
	requireHeld(t, a.toolTurn(t, "ok"), "claude-a")
	require.Equal(t, keyB, conversationKey(b.toolTurn(t, "Go")))
}

// answerWithNumberedCalls has every model number its calls from the start of
// the conversation, as some providers do, so two conversations hold the same
// ids.
func answerWithNumberedCalls(t *testing.T) func(http.ResponseWriter, *http.Request, map[string]any) bool {
	var replies atomic.Int64
	return func(w http.ResponseWriter, _ *http.Request, body map[string]any) bool {
		calls := strings.Count(mustEncode(t, body["messages"]), `"tool_calls"`)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": fmt.Sprintf("chatcmpl-%d", replies.Add(1)), "object": "chat.completion", "created": 1, "model": body["model"],
			"usage": map[string]any{"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
			"choices": []any{map[string]any{"index": 0, "finish_reason": "tool_calls", "message": map[string]any{
				"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{
					"id": fmt.Sprintf("functions.read:%d", calls), "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":"a.go"}`},
				}},
			}}},
		})
		return true
	}
}

func mustEncode(t *testing.T, value any) string {
	t.Helper()
	encoded, err := json.Marshal(value)
	require.NoError(t, err)
	return string(encoded)
}

// An id that two conversations of a session hold names neither of them: a
// shortened loop is then decided, not taken for the other one. Agents of one
// session have calls of their own, whatever their ids.
func TestACallIDTwoConversationsHoldNamesNeither(t *testing.T) {
	for _, subagent := range []bool{false, true} {
		t.Run(fmt.Sprintf("subagent=%t", subagent), func(t *testing.T) {
			a := newLoopAgent(t, llmprotocol.OpenAIChatV1, withLoopModels("chat-a", "claude-b"))
			a.h.backend.answer = answerWithNumberedCalls(t)
			b := a.beside()
			if subagent {
				b.extra = []routing.HeaderField{{Name: "x-claude-code-agent-id", Value: "a6f5e4d69556090f8"}}
			}
			a.instruct(t, "WORK through the files")
			b.instruct(t, "WORK through the tests")
			require.Equal(t, a.calls, b.calls)

			for index, agent := range []*loopAgent{a, b} {
				agent.answer("package a")
				agent.shorten(fmt.Sprintf("%s This is conversation %d.", loopSummary, index))
				if subagent {
					requireHeld(t, agent.send(t), "chat-a")
					continue
				}
				decided := agent.send(t)
				require.Equal(t, "default", decided.record.Decision)
				require.NotEqual(t, toolTurnHoldReason, protectionReason(decided))
			}
		})
	}
}

// What another Router learned of an id, or of the start of a history, counts
// more than this Router's own copy: that two conversations have it.
func TestAnotherRouterSaysThatAnIDNamesNeither(t *testing.T) {
	publishSharedMemoStore(t)
	onAnotherRouter()
	t.Cleanup(onAnotherRouter)
	now, call, start := time.Now(), loopCallKey("session", "functions.read:0"), sessionMemoKey{scope: "session", id: "start"}
	routerLoopCalls.put(call, `{"k":"a","t":1}`, "", time.Hour, now)
	routerCompactionContinuity.put(start, "a", "", time.Hour, now)
	newSessionMemo(routerLoopCalls.name, 1, sessionMemoBytes).put(call, "", "", time.Hour, now)
	newSessionMemo(routerCompactionContinuity.name, 1, sessionMemoBytes).put(start, "", "", time.Hour, now)

	loop, held := readLoopCall(call, time.Hour, now)
	require.True(t, held)
	require.Empty(t, loop)
	continued, found := readContinuedStart(start, time.Hour, now)
	require.True(t, found)
	require.Empty(t, continued)
}

// Some clients strip the punctuation from the ids they keep.
func TestALoopIsKnownByAnIDItsClientStripped(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.OpenAIResponsesV1, withLoopModels("gpt-a", "claude-b"))
	agent.secondLoop(t, "gpt-a")
	agent.answer("package b")
	agent.shorten(loopSummary)
	require.Equal(t, []string{"call_gpt-a_3"}, agent.calls)
	require.NoError(t, json.Unmarshal([]byte(strings.ReplaceAll(mustEncode(t, agent.history), "call_gpt-a_3", "callgpta3")), &agent.history))
	requireHeld(t, agent.send(t), "gpt-a")
}

// A conversation its client names keeps its key, whoever's call a turn answers.
func TestAConversationItsClientNamesKeepsItsKey(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.extra = []routing.HeaderField{{Name: "x-conversation-id", Value: "one"}}
	key := agent.secondLoop(t, "claude-a")
	agent.answer("package b")
	agent.shorten(loopSummary)
	requireHeld(t, agent.send(t), "claude-a")

	agent.extra[0].Value = "two"
	other := agent.toolTurn(t, "package c")
	require.NotEqual(t, key, conversationKey(other))
	require.NotEqual(t, toolTurnHoldReason, protectionReason(other))
}

// A Codex thread keeps its key through a compaction in the middle of a turn.
// The loop that goes on from the summary is known by its calls as well, when
// the client then drops turns.
func TestALoopAfterACodexCompactionIsKnownByTheCallItAnswers(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.OpenAIResponsesV1, withLoopModels("gpt-a", "claude-b"))
	for name, value := range map[string]string{"session-id": codexThread, "thread-id": codexThread, "originator": "codex_exec"} {
		agent.extra = append(agent.extra, routing.HeaderField{Name: name, Value: value})
	}
	agent.secondLoop(t, "gpt-a")
	agent.history = agent.history[:1]
	compacted := agent.instruct(t, codexSummary)
	require.Equal(t, []string{"gpt-a"}, compacted.called)
	require.Equal(t, compactionContinuationReason, protectionReason(compacted))
	agent.answer("package b")
	agent.shorten(loopSummary)
	requireHeld(t, agent.send(t), "gpt-a")
}

// A side request on a shortened conversation, such as Claude Code's for a line
// on what the agent is doing, finds the model the agent is held on.
func TestASideRequestFindsItsAgentsShortenedConversation(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.secondLoop(t, "claude-a")
	agent.answer("package b")
	agent.shorten(loopSummary)
	requireHeld(t, agent.send(t), "claude-a")

	agent.answer("package c")
	agent.history = append(agent.history, map[string]any{"role": "user", "content": "Describe your work in five words."})
	agent.extra = []routing.HeaderField{{Name: "x-claude-code-request-class", Value: "auxiliary"}}
	held, ok := agent.h.router.protectionHeldCandidate(agent.context(t))
	require.True(t, ok)
	require.Equal(t, "claude-a", held.Model)
}

// The calls of a fallback the Router sends itself, as it does behind Envoy,
// belong to the loop too.
func TestAFallbacksCallsBelongToItsLoop(t *testing.T) {
	resetLoopCallsForTesting()
	t.Cleanup(resetLoopCallsForTesting)
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	ctx.VSRSelectedCandidate, ctx.UpstreamStatusCode = &ctx.VSREligibleModelRefs[0], http.StatusServiceUnavailable
	ctx.compactionContinuity = &compactionContinuity{key: "conversation", calls: "session"}
	ctx.committedSessionDecision = &sessiontelemetry.SessionDecisionParams{SessionID: "conversation", DecisionTurn: 2}
	router.fallbackCaller = func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
		return []byte(`{"id":"c1","object":"chat.completion","created":1,"model":"` + model + `","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,
			"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]}}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}`), http.StatusOK, nil
	}
	require.NotNil(t, router.maybeExecuteFallback(nil, true, ctx))
	loop, _ := readLoopCall(loopCallKey("session", "call_1"), time.Hour, time.Now())
	require.Equal(t, toolLoop{Key: "conversation", Turn: 2}, loop)
}

// Two OpenClaw conversations of one session, in turns, whose users say the
// same. A conversation the Router knows is never taken for the one in flight.
func TestAKnownConversationIsNotTheOneInFlight(t *testing.T) {
	router, _ := compactionRouter(t, "start", "start", "keep", "keep", "keep", "keep")
	openings, keys := []string{"Plan the cache migration.", "Write the release notes."}, map[string]string{}
	route := func(opening string, more ...map[string]any) string {
		history := append([]map[string]any{chatUser(opening)}, more...)
		return routeHarnessTurn(t, router, openClawClient, history).ctx.compactionContinuity.key
	}
	for _, opening := range openings {
		keys[opening] = route(opening)
	}
	next := []map[string]any{chatAssistant("Done."), chatUser("Go on.")}
	loop := append(slices.Clone(next), chatAssistant("Done."), chatUser("Go on."), chatToolCall("call_unknown"), chatToolResult("call_unknown"))
	for _, more := range [][]map[string]any{next, loop} {
		for _, opening := range openings {
			require.Equal(t, keys[opening], route(opening, more...), opening)
		}
	}
}

// A client that names no session has its conversation for one, which a new
// opening changes too. Its loops are known by their calls as well, among the
// calls of its user.
func TestASessionlessLoopIsKnownByTheCallItAnswers(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
		replacing(t, "hold_decision_on_tool_turns: true", "hold_decision_on_tool_turns: true, identity: {synthesize: conversation_start}"))
	agent.session = ""
	for _, user := range []string{"alice", ""} {
		agent.extra, agent.history = []routing.HeaderField{{Name: "x-authz-user-id", Value: user}}, nil
		key := agent.secondLoop(t, "claude-a")
		agent.answer("package b")
		agent.shorten(loopSummary)
		rewritten := agent.send(t)
		if user == "" {
			require.NotEqual(t, key, conversationKey(rewritten), "a call of nobody's is remembered for nobody")
			continue
		}
		requireHeld(t, rewritten, "claude-a")
		require.Equal(t, key, conversationKey(rewritten))
	}
}

// A fallback took the loop over before its client shortened the history. The
// loop stays on the model that answered, and the next instruction starts
// again from the model its instruction was held on.
func TestAShortenedLoopStaysOnTheModelThatTookItOver(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
		replacing(t, "modelRefs: [{model: claude-a}, {model: claude-b}]\n", "modelRefs: [{model: claude-a}, {model: claude-b}]\n        fallback: {enabled: true, max_attempts: 2}\n"))
	answer, failing := agent.h.backend.answer, atomic.Bool{}
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		if failing.Load() && body["model"] == "claude-a" {
			w.WriteHeader(http.StatusServiceUnavailable)
			return true
		}
		return answer(w, r, body)
	}
	agent.secondLoop(t, "claude-a")
	failing.Store(true)
	require.Equal(t, []string{"claude-a", "claude-b"}, agent.toolTurn(t, "package b").called)
	failing.Store(false)

	agent.answer("package c")
	agent.shorten(loopSummary)
	requireHeld(t, agent.send(t), "claude-b")
	requireHeld(t, agent.toolTurn(t, "package d"), "claude-b")
	agent.answer("ok")
	agent.say("The tests are written.")
	require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK on the notes").called)
}

// storeLog lists the keys the Router reads from and writes to the shared
// store one by one.
type storeLog struct {
	mu            sync.Mutex
	reads, writes []string
}

func (log *storeLog) DialHook(next redis.DialHook) redis.DialHook { return next }

func (log *storeLog) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func (log *storeLog) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, command redis.Cmder) error {
		log.mu.Lock()
		switch command.Name() {
		case "get", "getex":
			log.reads = append(log.reads, fmt.Sprint(command.Args()[1]))
		case "set":
			log.writes = append(log.writes, fmt.Sprint(command.Args()[1]))
		}
		log.mu.Unlock()
		return next(ctx, command)
	}
}

// during returns the keys that step reads and writes, of the named memo or of
// everything the store keeps.
func (log *storeLog) during(memo string, step func()) (reads, writes []string) {
	log.mu.Lock()
	log.reads, log.writes = nil, nil
	log.mu.Unlock()
	step()
	log.mu.Lock()
	defer log.mu.Unlock()
	others := func(key string) bool { return memo != "" && !strings.Contains(key, ":memo:"+memo+":") }
	return slices.DeleteFunc(log.reads, others), slices.DeleteFunc(log.writes, others)
}

// A loop is asked for by its call only when its history was rewritten, and
// then once, however many calls the history holds. Any other turn reads only
// whether the call it hands out is new to the session.
func TestALoopIsAskedForOnlyWhenItsHistoryWasRewritten(t *testing.T) {
	log := &storeLog{}
	publishSharedMemoStore(t, log)
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.instruct(t, "WORK through the files")
	for range 5 {
		reads, writes := log.during("loop-calls", func() { requireHeld(t, agent.toolTurn(t, "package a"), "claude-a") })
		require.Len(t, writes, 1)
		require.Equal(t, writes, reads)
	}
	starts, _ := log.during("compaction-continuity", func() { requireHeld(t, agent.toolTurn(t, "package b"), "claude-a") })
	require.Empty(t, starts)
	agent.answer("package c")
	ctx := agent.context(t)
	reads, _ := log.during("", func() {
		_, ok := agent.h.router.protectionIdentity(ctx, agent.h.router.Config.RouterLearning.Protection)
		require.True(t, ok)
	})
	require.Empty(t, reads, "a turn this Router remembers asks the store for nothing")

	_, answered := log.during("loop-calls", func() { requireHeld(t, agent.send(t), "claude-a") })
	agent.answer("package d")
	agent.shorten(loopSummary)
	reads, writes := log.during("loop-calls", func() { requireHeld(t, agent.send(t), "claude-a") })
	require.Equal(t, append(answered, writes...), reads, "the call it answers, then the one it hands out")
}

// Where protection holds no loop, its calls are neither remembered nor asked
// for: under a decision that only observes it, for a request that names its
// model, and with protection off.
func TestCallsAreRememberedOnlyWhereALoopIsHeld(t *testing.T) {
	log := &storeLog{}
	publishSharedMemoStore(t, log)
	for name, edit := range map[string]func(string) string{
		"observed":       replacing(t, "      - name: work\n", "      - name: work\n        adaptations: {protection: {mode: observe}}\n"),
		"protection off": replacing(t, "protection: {enabled: true", "protection: {enabled: false"),
		"named model":    replacing(t, "- {model_names: [vllm-sr/auto]", "- {model_names: [other/auto]"),
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), edit)
			agent.extra = []routing.HeaderField{{Name: "x-claude-code-session-id", Value: "session"}}
			if name == "named model" {
				agent.model = "claude-a"
			}
			agent.instruct(t, "WORK through the files")
			reads, writes := log.during("loop-calls", func() {
				for range 2 {
					require.Equal(t, []string{"claude-a"}, agent.toolTurn(t, "package a").called)
				}
			})
			require.Empty(t, reads)
			require.Empty(t, writes)
			if name == "observed" {
				return
			}
			reads, writes = log.during("compaction-continuity", func() { agent.toolTurn(t, "package a") })
			require.Empty(t, reads)
			require.Empty(t, writes)
		})
	}
}

// context is the agent's next request as the Router reads it, before it is
// routed.
func (agent *loopAgent) context(t *testing.T) *RequestContext {
	t.Helper()
	_, body := agent.request(t)
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(agent.client, []byte(body))
	require.NoError(t, err)
	ctx := &RequestContext{TraceContext: context.Background(), SourceFormat: agent.client, SemanticRequest: &request, Headers: map[string]string{}}
	for _, field := range agent.headers() {
		ctx.Headers[field.Name] = field.Value
	}
	agent.h.router.resolveEntrypointForRequest("vllm-sr/auto", ctx)
	return ctx
}

// Preview finds the loop as live routing does, and leaves no trace of it.
func TestAPreviewRecognizesALoopAndRemembersNothing(t *testing.T) {
	log := &storeLog{}
	publishSharedMemoStore(t, log)
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.secondLoop(t, "claude-a")
	router := agent.h.router
	live, ok := router.protectionIdentity(agent.context(t), router.Config.RouterLearning.Protection)
	require.True(t, ok)

	agent.answer("package b")
	agent.shorten(loopSummary)
	ctx := agent.context(t)
	var err error
	ctx.learningPreview, err = router.newLearningPreview(0)
	require.NoError(t, err)
	_, writes := log.during("", func() {
		preview, ok := router.protectionIdentity(ctx, router.Config.RouterLearning.Protection)
		require.True(t, ok)
		require.Equal(t, live.memoryKey, preview.memoryKey)
	})
	require.Empty(t, writes)
}

// onAnotherRouter forgets what this Router remembers of its sessions, so that
// the next request is served as by another one, which has the shared store
// alone.
func onAnotherRouter() {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	sessiontelemetry.ResetLastModelForTesting()
	resetToolCallIDsForTesting()
	resetReasoningSignersForTesting()
	resetHeldFailoversForTesting()
	resetCompactionContinuityForTesting()
	resetLoopCallsForTesting()
}

// A tool can run for most of a day, or wait that long for a person, and end
// on another Router. The loop goes on with its decision and model, and the
// model gets the ids it gave its calls, which carry its state: whatever the
// client did to its history meanwhile, and long after protection's idle
// timeout.
func TestALoopWaitsADayForItsToolOnAnyRouter(t *testing.T) {
	for _, tc := range loopClients {
		for _, shortened := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/shortened=%t", tc.name, shortened), func(t *testing.T) {
				server := publishSharedMemoStore(t)
				agent := newLoopAgent(t, tc.client, withLoopModels(tc.model, "claude-b"))
				agent.secondLoop(t, tc.model)
				agent.answer("package b")
				if shortened {
					agent.shorten(loopSummary)
				}
				server.FastForward(23 * time.Hour)
				onAnotherRouter()
				late := agent.send(t)
				requireHeld(t, late, tc.model)
				if tc.model == "chat-a" {
					require.Contains(t, mustEncode(t, late.bodies[0]), signedCallID("chat-a", 3), "the provider's own id")
				}

				server.FastForward(23 * time.Hour)
				onAnotherRouter()
				requireHeld(t, agent.toolTurn(t, "package c"), tc.model)
			})
		}
	}
}
