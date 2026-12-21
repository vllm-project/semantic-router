package extproc

import (
	"context"
	"fmt"
	"net"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// sharedRoutingMemory publishes a Redis learning state store at address and
// gives every Router of the test a fresh process memory, as replicas have.
func sharedRoutingMemory(t *testing.T, router *OpenAIRouter, address, prefix string) {
	t.Helper()
	router.Config.RouterLearning.StateStore = config.RouterLearningStateStoreConfig{
		Backend: "redis", TimeoutMS: 2000,
		Redis: config.RouterLearningRedisStateStoreConfig{Address: address, KeyPrefix: prefix},
	}
	slot := buildRouterLearningStateStore(router.Config)
	require.NotNil(t, slot)
	sessiontelemetry.PublishRouterSessionStateStore(slot)
	saved := routerRoutingMemories
	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	t.Cleanup(func() {
		sessiontelemetry.SetRouterSessionStateStore(nil)
		routerRoutingMemories = saved
	})
}

// checkASharedRoutingMemory runs two instructions of a session on two
// Routers that share only the state store at address: the second reads the
// memory the first kept. The store holds it under a hashed key, with the
// policy's sliding TTL, and never with the session's text.
func checkASharedRoutingMemory(t *testing.T, address, prefix string, ttl func(key string) time.Duration, value func(key string) string, keys func() []string) {
	router, decider := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"}, [2]string{"continues", "positive"})
	sharedRoutingMemory(t, router, address, prefix)
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)

	// Another Router, with nothing of the session in its process memory.
	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	messages = append(messages, agentAssistantText("Here is the plan."), agentUserText("Good. Continue with the tests."))
	answered(t, router, session, messages, 6000, 4000)
	require.Len(t, decider.states, 2)
	require.Contains(t, decider.states[1], "Session tasks:\nActive task (1 instruction): decision=work model=fast\n"+
		`  opened with: "Plan a TTL cache module."`)

	var memos []string
	for _, key := range keys() {
		if strings.HasPrefix(key, prefix+"memo:routing-memory:") {
			memos = append(memos, key)
		}
	}
	require.Len(t, memos, 1, "one routing memory for the session")
	require.NotContains(t, memos[0], session)
	stored := value(memos[0])
	require.Contains(t, stored, `\"instr\":2`)
	for _, word := range []string{"Plan", "TTL", "module", "tests"} {
		require.NotContains(t, stored, word, "the store holds instruction text")
	}
	require.Greater(t, ttl(memos[0]), 7000*time.Second, "the memory lives for the policy's TTL")
}

// Two Routers that share a Redis state store share each session's routing
// memory.
func TestTheRoutingMemoryIsSharedAcrossRouters(t *testing.T) {
	server := miniredis.RunT(t)
	checkASharedRoutingMemory(t, server.Addr(), "vsr:test:routing-memory:",
		server.TTL,
		func(key string) string { value, _ := server.Get(key); return value },
		server.Keys)
}

// A late write of an earlier instruction's memory, such as the usage of a
// slow response another Router served, does not roll the stored memory back.
func TestALateWriteDoesNotRollTheMemoryBack(t *testing.T) {
	server := miniredis.RunT(t)
	router, _ := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"}, [2]string{"continues", "neutral"})
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	first := answered(t, router, session, messages, 4000, 0)
	stale := *first.ctx.routingMemory
	staleMemory := *first.ctx.routingMemory.memory
	stale.memory = &staleMemory

	messages = append(messages, agentAssistantText("Here is the plan."), agentUserText("Good. Continue with the tests."))
	second := answered(t, router, session, messages, 6000, 4000)
	require.Equal(t, 2, storedRoutingMemory(t, second).Instructions)

	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	stale.store()
	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	require.Equal(t, 2, storedRoutingMemory(t, second).Instructions, "the earlier instruction's write was dropped")
}

// replicaTurn routes one request of the session on the Router whose process
// memory of routing memories is replica, and records its response; it
// returns the request and how its memory update went.
func replicaTurn(t *testing.T, router *OpenAIRouter, replica *sessionMemo, session string, messages []map[string]any, prompt, cached int) (agentTurn, string) {
	t.Helper()
	routerRoutingMemories = replica
	turn := routeAgentTurn(t, router, session, messages)
	turn.ctx.ProcessingStartTime = time.Now()
	turn.ctx.RequestModel = turn.model
	recordSessionTurn(turn.ctx, responseUsageMetrics{promptTokens: prompt, cachedPromptTokens: cached, completionTokens: 200}, sessiontelemetry.TurnPricing{})
	return turn, turn.ctx.stages.stages[stageMemoryUpdate].outcome
}

// Routers that take turns serving a session each read its latest memory, not
// the copy they kept when they last served it. A serves the first
// instruction, B the next three, and the two then share the rest: each
// instruction is scored and summarized on the memory of all the instructions
// before it, and every update is stored rather than refused as older than the
// store's.
func TestRoutersThatTakeTurnsReadTheSessionsLatestMemory(t *testing.T) {
	script := [][2]string{
		{"new", "neutral"},
		{"continues", "positive"},
		{"continues", "negative-explicit"},
		{"continues", "negative-implicit"},
		{"continues", "negative-explicit"},
		{"new", "neutral"},
		{"returns:1", "neutral"},
		{"continues", "positive"},
	}
	router, decider := sessionMemoryRouter(t, "{enabled: true}", script...)
	server := miniredis.RunT(t)
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	a := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	// The Routers that serve each instruction and then its tool turn.
	serving := [][2]*sessionMemo{{a, a}, {b, b}, {b, b}, {b, b}, {a, a}, {b, a}, {a, b}, {b, b}}
	session := t.Name()
	var messages []map[string]any
	var last agentTurn
	for index, routers := range serving {
		n := index + 1
		messages = append(messages, agentUserText(fmt.Sprintf("Step %d of the job.", n)))
		turn, outcome := replicaTurn(t, router, routers[0], session, messages, 20000+n*1000, 19000)
		require.Equal(t, n, turn.ctx.routingMemory.trace.Instruction, "instruction %d is read on the memory of the ones before it", n)
		require.Equal(t, routerreplay.MemoryUpdateStored, outcome, "instruction %d", n)
		call := fmt.Sprintf("t%d", n)
		messages = append(messages, agentToolCall(call, "Bash"), agentToolResult(call, "ok"))
		last, outcome = replicaTurn(t, router, routers[1], session, messages, 21000+n*1000, 20000)
		require.Equal(t, routerreplay.MemoryUpdateStored, outcome, "the tool turn of instruction %d", n)
		messages = append(messages, agentAssistantText(fmt.Sprintf("Done with step %d.", n)))
	}

	require.Len(t, decider.states, len(serving), "a tool turn asks the decision model nothing")
	require.Contains(t, decider.states[4], "Active task (4 instructions)", "A's summary for the fifth instruction holds the four before it")
	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	stored := storedRoutingMemory(t, last)
	require.Equal(t, len(serving), stored.Instructions)
	var records []string
	for _, record := range stored.Records {
		records = append(records, fmt.Sprintf("%d:%d:%d", record.I, record.Segment, record.Requests))
	}
	require.Equal(t, "1:1:2 2:1:2 3:1:2 4:1:2 5:1:2 6:2:2 7:1:2 8:1:2", strings.Join(records, " "),
		"each instruction once, on its task, with its own request and its tool turn")
}

// A Router whose update finds a later memory in the store, such as the late
// usage of a slow response after another Router served the next instruction,
// keeps the store's memory as its own copy.
func TestARefusedUpdateKeepsTheStoresLaterMemory(t *testing.T) {
	server := miniredis.RunT(t)
	router, _ := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"}, [2]string{"continues", "neutral"})
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	a := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	b := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	session := t.Name()
	messages := []map[string]any{agentUserText("Step 1 of the job.")}
	first, _ := replicaTurn(t, router, a, session, messages, 4000, 0)
	slow := *first.ctx.routingMemory
	slowMemory := *first.ctx.routingMemory.memory
	slow.memory = &slowMemory

	messages = append(messages, agentAssistantText("Done with step 1."), agentUserText("Step 2 of the job."))
	replicaTurn(t, router, b, session, messages, 6000, 4000)
	routerRoutingMemories = a
	require.Equal(t, routerreplay.MemoryUpdateNewer, slow.store())

	local, ok := a.getLocal(slow.key, time.Hour, time.Now())
	require.True(t, ok)
	memory, err := sessionpolicy.Decode([]byte(local.value))
	require.NoError(t, err)
	require.Equal(t, 2, memory.Instructions, "A keeps the memory B stored")
}

// StorageIntegration: redis
func TestTheRoutingMemoryIsSharedThroughValkey(t *testing.T) {
	storagetest.Require(t, "redis")
	host, port := os.Getenv("REDIS_HOST"), os.Getenv("REDIS_PORT")
	if host == "" {
		host = "127.0.0.1"
	}
	if port == "" {
		port = "6379"
	}
	address := net.JoinHostPort(host, port)
	client := redis.NewClient(&redis.Options{Addr: address, Password: os.Getenv("REDIS_PASSWORD")})
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if err := client.Ping(ctx).Err(); err != nil {
		storagetest.Unavailable(t, "redis", err)
	}
	prefix := fmt.Sprintf("vsr:test:routing-memory:%d:", time.Now().UnixNano())
	t.Cleanup(func() {
		keys, _ := client.Keys(context.Background(), prefix+"*").Result()
		if len(keys) > 0 {
			_ = client.Del(context.Background(), keys...).Err()
		}
		_ = client.Close()
	})
	checkASharedRoutingMemory(t, address, prefix,
		func(key string) time.Duration { return client.TTL(ctx, key).Val() },
		func(key string) string { return client.Get(ctx, key).Val() },
		func() []string { return client.Keys(ctx, prefix+"*").Val() })
}
