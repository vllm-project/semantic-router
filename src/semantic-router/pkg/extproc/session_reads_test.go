package extproc

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// storeCalls counts what the Router asks of the shared store and writes there,
// by what it is: a session's state, or a memo by its name. Each is one round
// trip; any other command counts under its own name.
type storeCalls struct {
	mu     sync.Mutex
	counts map[string]int
}

func (c *storeCalls) DialHook(next redis.DialHook) redis.DialHook { return next }

func (c *storeCalls) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return func(ctx context.Context, commands []redis.Cmder) error {
		c.count(commands...)
		return next(ctx, commands)
	}
}

func (c *storeCalls) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, command redis.Cmder) error {
		c.count(command)
		return next(ctx, command)
	}
}

func (c *storeCalls) count(commands ...redis.Cmder) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, command := range commands {
		what, key := " read", 1
		switch command.Name() {
		case "get", "getex":
		case "set":
			what = " written"
		case "evalsha":
			what, key = " written", 3
		case "hello", "client": // the greeting on a new connection
			continue
		default:
			c.counts[command.Name()]++
			continue
		}
		of := "session"
		if _, memo, found := strings.Cut(fmt.Sprint(command.Args()[key]), ":memo:"); found {
			of, _, _ = strings.Cut(memo, ":")
		}
		c.counts[of+what]++
	}
}

func (c *storeCalls) during(step func()) map[string]int {
	c.mu.Lock()
	c.counts = map[string]int{}
	c.mu.Unlock()
	step()
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.counts
}

// A request reads each of its sessions once while it is routed, however many
// stages look at it: the routing session and the conversation protection holds,
// and for a side request its agent's. When the answer ends, its usage is added
// to both as they are then. A stage that asks the shared store again shows here.
func TestARequestReadsItsSessionsOnce(t *testing.T) {
	calls := &storeCalls{counts: map[string]int{}}
	publishSharedMemoStore(t, calls)
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
		replacing(t, "  - name: agent\n", "  - name: agent\n    fallback: {enabled: true, max_attempts: 2}\n"),
		replacing(t, "protection: {enabled: true,", "protection: {enabled: true, session_policy: {enabled: true, failover: {enabled: true}},"))
	agent.extra = []routing.HeaderField{{Name: "x-claude-code-session-id", Value: agent.session}}
	before := agent.beside() // gives the store the scripts, which it then knows
	before.session = "before"
	before.instruct(t, "WORK through the files")

	require.Equal(t, map[string]int{
		"session read": 5, "session written": 4, // the conversation is new, so its first decision reads it once more, and its model's first answer is stored
		"compaction-continuity read": 2, "held-failovers read": 1, "routing-memory read": 3, "routing-memory written": 2,
		"compaction-continuity written": 2, // when it comes, and when its reply calls a tool
		"reasoning-signers written":     2, "loop-calls read": 1, "loop-calls written": 1,
	}, calls.during(func() { agent.instruct(t, "WORK through the files") }), "a first instruction")
	require.Equal(t, map[string]int{
		"session read": 4, "session written": 3,
		"held-failovers read": 1, "routing-memory read": 2, "routing-memory written": 1,
		"reasoning-signers written": 2, "loop-calls read": 1, "loop-calls written": 1,
	}, calls.during(func() { requireHeld(t, agent.toolTurn(t, "package a"), "claude-a") }), "a held step")

	agent.answer("ok")
	agent.say("The files are read.")
	require.Equal(t, map[string]int{
		"session read": 4, "session written": 3,
		"held-failovers read": 1, "routing-memory read": 3, "routing-memory written": 2,
		"reasoning-signers read":    5, // the last reply is none that this Router gave
		"reasoning-signers written": 2, "loop-calls read": 1, "loop-calls written": 1, "compaction-continuity written": 2,
	}, calls.during(func() { agent.instruct(t, "WORK on the notes") }), "the next instruction")

	side := agent.beside()
	side.extra = []routing.HeaderField{{Name: "x-claude-code-request-class", Value: "auxiliary"}}
	require.Equal(t, map[string]int{
		"session read": 6, "session written": 4, // a session of its own
		"compaction-continuity read": 1, "held-failovers read": 1, "routing-memory read": 3, "routing-memory written": 2,
	}, calls.during(func() { side.instruct(t, "Give this session a title") }), "a side call")
}

// What a request reads of a memo again is what it left there itself, and a store
// that did not answer is asked again.
func TestARequestReadsAMemoOnce(t *testing.T) {
	calls := &storeCalls{counts: map[string]int{}}
	server := publishSharedMemoStore(t, calls)
	key, now := sessionMemoKey{scope: "session", id: "note"}, time.Now()
	memo, elsewhere := newSessionMemo("held-failovers", 8, sessionMemoBytes), newSessionMemo("held-failovers", 8, sessionMemoBytes)
	elsewhere.put(key, "first", "", time.Hour, now)
	read := func(ctx *RequestContext) string {
		entry, _ := memo.getStoredFor(ctx, key, time.Hour, now)
		return entry.value
	}

	ctx := &RequestContext{}
	server.SetError("LOADING")
	require.Empty(t, read(ctx))
	server.SetError("")
	require.Equal(t, "first", read(ctx), "the store did not answer the first time")
	require.Equal(t, map[string]int{"held-failovers written": 1}, calls.during(func() {
		elsewhere.put(key, "second", "", time.Hour, now)
		require.Equal(t, "first", read(ctx), "another Router's change is the next request's to see")
	}))
	require.Equal(t, "second", read(&RequestContext{}))
	memo.put(key, "own", "", time.Hour, now)
	require.Equal(t, "own", read(ctx))
	memo.drop(key)
	require.Empty(t, read(ctx))
}

// A session id that the recipe named default knows, too, is another session in
// this one. The model it had there is not this session's.
func TestAnotherRecipesSessionIsNotRead(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)
	theirs := sessiontelemetry.RoutingSessionKey("default", agent.session)
	sessiontelemetry.RecordLastModel(theirs, "claude-b")
	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{SessionID: theirs, SelectedModel: "claude-b", Timestamp: time.Now()})

	agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
	ctx := agent.context(t)
	ctx.Routing = RequestRoutingContext{}
	populateSessionTransitionFields(ctx)
	require.Empty(t, ctx.PreviousModel)
	require.False(t, ctx.SessionIdleKnown)
}

// Another Router served the session's last turn. Its model is the previous one,
// for a request and for its preview, and not the one that this Router remembers
// from a turn before.
func TestThePreviousModelIsTheOneAnotherRouterServed(t *testing.T) {
	publishSharedMemoStore(t)
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
	ctx := agent.context(t)
	ctx.SessionID = agent.session
	key := routingSessionStateKey(ctx)
	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{SessionID: key, SelectedModel: "claude-b", Timestamp: time.Now()})
	onAnotherRouter()
	sessiontelemetry.RecordLastModel(key, "claude-a")

	populateSessionTransitionFields(ctx)
	require.Equal(t, "claude-b", ctx.PreviousModel)
	recipe := ctx.Routing.SelectedRecipe()
	preview, err := agent.h.router.prepareEvalRequest(services.EvalModelSelectionInput{
		Recipe: recipe.Name, PreviewContext: &services.PreviewContext{SessionID: agent.session},
	}, &recipe.Profile.Decisions[0])
	require.NoError(t, err)
	require.Equal(t, "claude-b", preview.PreviousModel)
}
