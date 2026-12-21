package extproc

import (
	"context"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// cacheHitChargeReply is a gateway reply whose usage carries the provider's own
// charge (total_cost) for the call the cached body originally answered.
const cacheHitChargeReply = `{"id":"msg_1","type":"message","role":"assistant","model":"provider-model",` +
	`"content":[{"type":"text","text":"done"}],"stop_reason":"end_turn","stop_sequence":null,` +
	`"usage":{"input_tokens":12,"output_tokens":4,"total_cost":0.013}}`

// A response-cache hit replays a stored body and makes no provider call, so it
// must not add the stored body's original charge to the routing session again.
// This drives the real reportCacheHitTelemetry path and reads the session's
// accumulated cost back: without the fix the hit re-charges the session by the
// cached body's total_cost; with it the recorded turn is cost-neutral.
func TestResponseCacheHitDoesNotRechargeTheSession(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)

	router := &OpenAIRouter{}
	ctx := &RequestContext{
		RequestID:    "req-cache-hit-charge",
		SourceFormat: llmprotocol.AnthropicMessagesV1,
		TargetFormat: llmprotocol.AnthropicMessagesV1,
		RequestModel: "public-model",
		SessionID:    "sess-cache-hit-charge",
		TraceContext: context.Background(),
		VSRCacheHit:  true,
	}

	key := routingSessionStateKey(ctx)
	if key == "" {
		t.Fatal("routing session key is empty; the test cannot measure session cost")
	}

	router.reportCacheHitTelemetry(ctx, []byte(cacheHitChargeReply), 2*time.Millisecond)

	snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot(key, time.Now())
	if !ok {
		t.Fatal("a cache hit recorded no session turn, so the test proves nothing")
	}
	if snapshot.CumulativeCost != 0 {
		t.Fatalf("cache hit charged the session %v, want 0 (the hit made no provider call)", snapshot.CumulativeCost)
	}
	if snapshot.CumulativePromptTokens == 0 && snapshot.CumulativeCompletionTokens == 0 {
		t.Fatalf("cache hit recorded no token usage, so cost neutrality is vacuous: %+v", snapshot)
	}
}

// A response-cache hit makes no provider call, so the cached body's original
// charge must not reach session accounting. cacheHitSessionUsage clears it, the
// session counterpart to buildCacheHitReplayUsage forcing the Replay cost to 0
// (see TestBilledCostStandsOnlyForTheCallItBilled). Without this the routing
// session is charged again on every hit.
func TestCacheHitSessionUsageDropsTheProviderCharge(t *testing.T) {
	billed := 0.013
	usage := responseUsageMetrics{promptTokens: 11300, completionTokens: 40, billedCost: &billed}

	hit := cacheHitSessionUsage(usage)
	if hit.billedCost != nil {
		t.Fatalf("cache hit kept the provider charge: %v", *hit.billedCost)
	}
	if got := sessionTurnCost(hit, sessiontelemetry.TurnPricing{}); got != 0 {
		t.Fatalf("cache hit session turn cost = %v, want 0", got)
	}
	// The caller's usage still carries the charge for the token telemetry and
	// Replay paths; only the session turn is made cost-neutral.
	if usage.billedCost == nil || *usage.billedCost != billed {
		t.Fatalf("source usage billed cost mutated: %v", usage.billedCost)
	}
}

// A prompt_cache_key's last model is the one that last served it on any
// Router. Router A served it on model-a; another Router then served it on
// model-b. A's own record still says model-a, and A reads model-b.
func TestAPromptCacheKeysModelIsTheLatestOnAnyRouter(t *testing.T) {
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)
	publishSharedMemoStore(t)
	saved := routerPromptCacheModels
	t.Cleanup(func() { routerPromptCacheModels = saved })
	ctx := &RequestContext{SemanticRequest: &llmprotocol.Request{
		PromptCacheKey: t.Name(),
		Messages:       []llmprotocol.Message{neutralTextMessage(llmprotocol.RoleUser, "hello")},
	}}
	key := promptCacheKeyStateKey(ctx)
	a := newSessionMemo("prompt-cache-models", sessionMemoLimit, sessionMemoBytes)
	routerPromptCacheModels = a
	ctx.RequestModel = "model-a"
	recordSessionLastModel(ctx)

	newSessionMemo("prompt-cache-models", sessionMemoLimit, sessionMemoBytes).
		put(sessionMemoKey{id: key}, "model-b", "", promptCacheModelTTL, time.Now())
	if got := promptCacheKeyModel(ctx); got != "model-b" {
		t.Fatalf("prompt-cache affinity on A = %q, want model-b", got)
	}
}

// A response-cache hit must not refresh provider cache affinity: the model that
// only answered from cache must not become the prompt_cache_key's last model,
// or the next selection is biased toward it. recordSessionLastModel skips the
// prompt-cache writes when VSRCacheHit is set.
func TestResponseCacheHitDoesNotRefreshProviderAffinity(t *testing.T) {
	sessiontelemetry.ResetLastModelForTesting()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)

	ctx := &RequestContext{
		SemanticRequest: &llmprotocol.Request{
			PromptCacheKey: "pck-affinity",
			Messages:       []llmprotocol.Message{neutralTextMessage(llmprotocol.RoleUser, "hello")},
		},
	}
	key := promptCacheKeyStateKey(ctx)
	if key == "" {
		t.Fatal("prompt cache key state key is empty; cannot exercise affinity")
	}

	// A real provider call served by model-a seeds the affinity.
	ctx.RequestModel = "model-a"
	ctx.VSRCacheHit = false
	recordSessionLastModel(ctx)
	if got := promptCacheKeyModel(ctx); got != "model-a" {
		t.Fatalf("seeded prompt-cache affinity = %q, want model-a", got)
	}

	// A cache hit answered by model-b must leave the affinity on model-a.
	ctx.RequestModel = "model-b"
	ctx.VSRCacheHit = true
	recordSessionLastModel(ctx)
	if got := promptCacheKeyModel(ctx); got != "model-a" {
		t.Fatalf("cache hit refreshed prompt-cache affinity to %q, want model-a", got)
	}
}
