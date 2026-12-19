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

// A session that returns to a Router after another Router served it reads
// the memory the other Router kept, and its next instruction keeps every
// earlier one; a late response the other Router served rolls nothing back.
func TestASessionReturningToARouterKeepsEveryInstruction(t *testing.T) {
	server := miniredis.RunT(t)
	router, decider := sessionMemoryRouter(t, "{enabled: true}",
		[2]string{"new", "neutral"}, [2]string{"continues", "positive"}, [2]string{"continues", "positive"})
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	session := t.Name()
	routerA := routerRoutingMemories
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)

	routerB := newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	routerRoutingMemories = routerB
	messages = append(messages, agentAssistantText("Here is the plan."), agentUserText("Good. Continue with the tests."))
	second := answered(t, router, session, messages, 6000, 4000)

	routerRoutingMemories = routerA
	messages = append(messages, agentAssistantText("Tests added."), agentUserText("Now wire the eviction metrics."))
	third := answered(t, router, session, messages, 8000, 6000)
	require.Len(t, decider.states, 3)
	require.Contains(t, decider.states[2], "Session tasks:\nActive task (2 instructions): decision=work model=fast\n"+
		`  opened with: "Plan a TTL cache module."`)

	routerRoutingMemories = routerB
	recordRoutingMemoryUsage(second.ctx, responseUsageMetrics{promptTokens: 6000, completionTokens: 200}, 0)

	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	stored := storedRoutingMemory(t, third)
	require.Equal(t, 3, stored.Instructions)
	require.Len(t, stored.Records, 3)
}

// A Router that cannot reach the shared state store routes from the memory
// it holds, and keeps it once the store is back.
func TestARouterKeepsItsOwnMemoryWhileTheSharedStoreIsDown(t *testing.T) {
	server := miniredis.RunT(t)
	router, decider := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"}, [2]string{"continues", "positive"})
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)

	server.SetError("ERR unavailable")
	messages = append(messages, agentAssistantText("Here is the plan."), agentUserText("Good. Continue with the tests."))
	answered(t, router, session, messages, 6000, 4000)
	messages = append(messages, agentAssistantText("Tests added."), agentUserText("Now wire the eviction metrics."))
	answered(t, router, session, messages, 8000, 6000)
	require.Len(t, decider.states, 3)
	require.Contains(t, decider.states[2], "Active task (2 instructions)")

	server.SetError("")
	messages = append(messages, agentAssistantText("Metrics wired."), agentUserText("Add a dashboard panel for them."))
	fourth := answered(t, router, session, messages, 9000, 8000)
	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	require.Equal(t, 4, storedRoutingMemory(t, fourth).Instructions)
}

// A tool loop that moves between Routers counts every turn of its
// instruction.
func TestAToolLoopReturningToARouterCountsEveryTurn(t *testing.T) {
	server := miniredis.RunT(t)
	router, _ := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"})
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	session := t.Name()
	routerA := routerRoutingMemories
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)

	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	messages = append(messages, agentToolCall("t1", "Bash"), agentToolResult("t1", "ok"))
	answered(t, router, session, messages, 6000, 4000)

	routerRoutingMemories = routerA
	messages = append(messages, agentToolCall("t2", "Bash"), agentToolResult("t2", "ok"))
	third := answered(t, router, session, messages, 8000, 6000)

	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	require.Equal(t, 3, storedRoutingMemory(t, third).Records[0].Requests)
}

// A Router whose write to the shared state store was lost keeps the later
// memory it holds itself.
func TestALostSharedWriteKeepsTheRoutersOwnMemory(t *testing.T) {
	server := miniredis.RunT(t)
	router, _ := sessionMemoryRouter(t, "{enabled: true}",
		[2]string{"new", "neutral"}, [2]string{"continues", "positive"}, [2]string{"continues", "positive"})
	sharedRoutingMemory(t, router, server.Addr(), "vsr:test:routing-memory:")
	session := t.Name()
	messages := []map[string]any{agentUserText("Plan a TTL cache module.")}
	answered(t, router, session, messages, 4000, 0)
	var memos []string
	for _, key := range server.Keys() {
		if strings.HasPrefix(key, "vsr:test:routing-memory:memo:routing-memory:") {
			memos = append(memos, key)
		}
	}
	require.Len(t, memos, 1, "one routing memory for the session")
	key := memos[0]
	first, err := server.Get(key)
	require.NoError(t, err)

	messages = append(messages, agentAssistantText("Here is the plan."), agentUserText("Good. Continue with the tests."))
	answered(t, router, session, messages, 6000, 4000)
	require.NoError(t, server.Set(key, first))

	messages = append(messages, agentAssistantText("Tests added."), agentUserText("Now wire the eviction metrics."))
	third := answered(t, router, session, messages, 8000, 6000)
	routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
	require.Equal(t, 3, storedRoutingMemory(t, third).Instructions)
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
