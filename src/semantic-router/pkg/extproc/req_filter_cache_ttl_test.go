package extproc

import (
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A semantic hit records the served entry's remaining lifetime the same way
// an exact hit does, so the Replay record's cache_ttl_seconds is set for both.
func TestResponseCacheHitRecordsRemainingTTL(t *testing.T) {
	for _, mode := range []string{"exact", "semantic"} {
		t.Run(mode, func(t *testing.T) {
			backend := &discoveryFreshnessBackend{result: cache.LookupResult{
				Found: true, ResponseBody: []byte(exactCacheHitBody), Similarity: 1,
				Age: time.Second, AgeKnown: true, ExpiresAt: time.Now().Add(time.Hour),
			}}
			decision := config.Decision{
				Name:      "ttl-probe",
				ModelRefs: []config.ModelRef{{Model: "gpt-4o"}},
				Plugins: []config.DecisionPlugin{{
					Type: config.DecisionPluginResponseCache,
					Configuration: config.MustStructuredPayload(map[string]interface{}{
						"enabled": true, "mode": mode,
					}),
				}},
			}
			router := &OpenAIRouter{
				Cache: backend,
				Config: &config.RouterConfig{
					SemanticCache:      config.SemanticCache{InUse: true},
					IntelligentRouting: config.IntelligentRouting{Decisions: []config.Decision{decision}},
				},
				ResponseCache: cache.NewResponseCacheService(
					cache.NewLegacyBackendAdapter(backend, cache.InMemoryCacheType),
					cache.ResponseCacheServiceOptions{L1MaxEntries: -1},
				),
			}
			ctx := &RequestContext{
				Headers:             map[string]string{"x-authz-user-id": "cache-test-user"},
				RequestID:           "ttl-probe",
				SemanticRequest:     testNeutralRequest("gpt-4o", "hello"),
				VSRSelectedDecision: &router.Config.Decisions[0],
			}
			if _, hit := router.handleCaching(ctx, decision.Name, "gpt-4o"); !hit {
				t.Fatalf("expected a %s cache hit", mode)
			}
			if ctx.VSRCacheHitKind != mode {
				t.Fatalf("hit kind = %q, want %q", ctx.VSRCacheHitKind, mode)
			}
			if ctx.VSRCacheTTLSeconds < 3500 || ctx.VSRCacheTTLSeconds > 3600 {
				t.Errorf("%s hit: VSRCacheTTLSeconds = %d, want the entry's remaining ~3600s", mode, ctx.VSRCacheTTLSeconds)
			}
		})
	}
}
