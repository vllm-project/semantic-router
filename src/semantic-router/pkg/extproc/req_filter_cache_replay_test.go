package extproc

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

type replayIdentityCache struct {
	mockStreamingCache
	partition string
}

func (c *replayIdentityCache) LookupSimilar(
	_ context.Context, partition, query string, _ cache.SimilarityBounds,
) (cache.SimilarEntries, error) {
	c.partition = partition
	return similarEntries(cache.LookupResult{Found: true, ResponseBody: c.exactResponse, Similarity: 1}, query), nil
}

func (c *replayIdentityCache) FindExact(
	_ context.Context, partition, _ string,
) (cache.LookupResult, error) {
	c.partition = partition
	return cache.LookupResult{Found: true, ResponseBody: c.exactResponse, Similarity: 1}, nil
}

func TestHandleCaching_ReplayUsesSelectedBackendProvenance(t *testing.T) {
	for _, mode := range []string{config.ResponseCacheModeSemantic, config.ResponseCacheModeExact} {
		for _, responseModel := range []string{"backend", "provider/backend-version"} {
			t.Run(mode+"/"+responseModel, func(t *testing.T) {
				body, err := json.Marshal(map[string]interface{}{
					"id": "cached", "model": responseModel,
					"choices": []interface{}{map[string]interface{}{
						"index": 0, "finish_reason": "stop",
						"message": map[string]interface{}{"role": "assistant", "content": "hello"},
					}},
					"usage": map[string]int{"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
				})
				require.NoError(t, err)
				backend := &replayIdentityCache{mockStreamingCache: mockStreamingCache{exactResponse: body}}
				decision := config.Decision{
					Name: "cached-route", ModelRefs: []config.ModelRef{{Model: "backend"}, {Model: "baseline"}},
					Plugins: []config.DecisionPlugin{{
						Type: config.DecisionPluginResponseCache,
						Configuration: config.MustStructuredPayload(map[string]interface{}{
							"enabled": true, "mode": mode, "scope": "global",
						}),
					}},
				}
				recorder := routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
				router := &OpenAIRouter{
					Cache: backend, ReplayRecorder: recorder,
					Config: &config.RouterConfig{
						SemanticCache:      config.SemanticCache{InUse: true},
						IntelligentRouting: config.IntelligentRouting{Decisions: []config.Decision{decision}},
						BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
							"backend": {
								ExternalModelIDs: map[string]string{"provider": "provider/backend-version"},
								Pricing:          config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 2},
							},
							"baseline": {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 4, CompletionPer1M: 8}},
						}},
					},
				}
				replayConfig := config.DefaultRouterReplayPluginConfig()
				replayConfig.Enabled = true
				ctx := &RequestContext{
					RequestID: "cached-request", TraceContext: context.Background(),
					SourceFormat:        llmprotocol.OpenAIChatV1,
					SemanticRequest:     testNeutralRequest("public-entrypoint", "hello"),
					VSRSelectedDecision: &decision, RouterReplayPluginConfig: &replayConfig,
				}
				ctx.Routing.SelectRecipe(&config.RoutingRecipe{
					Name: "recipe", Profile: config.RoutingProfile{Decisions: []config.Decision{decision}},
				})

				response, hit := router.handleCaching(ctx, decision.Name, "backend")

				require.True(t, hit)
				require.NotNil(t, response.GetImmediateResponse())
				require.NotEmpty(t, ctx.RouterReplayID)
				record, found := recorder.GetRecord(ctx.RouterReplayID)
				require.True(t, found)
				assert.Equal(t, "public-entrypoint", record.OriginalModel)
				assert.Equal(t, "backend", record.SelectedModel)
				require.NotNil(t, record.RouteDiagnostics)
				assert.Equal(t, "backend", record.RouteDiagnostics.SelectedModel)
				assert.Equal(t, "backend", record.RouteDiagnostics.ProposalModel)
				assert.Empty(t, record.SelectionMethod, "cache replay must not invent a fresh algorithm selection")
				assert.True(t, router.Config.ModelNameMatches(record.SelectedModel, responseModel))
				assert.Equal(t, "backend", ctx.CacheIdentity.Partition.SelectedModel)
				identity := router.responseCacheService().ResolveIdentity(ctx.CacheIdentity)
				wantPartition := identity.Partition.Key()
				if mode == config.ResponseCacheModeSemantic {
					wantPartition = identity.SemanticPartitionKey()
				}
				assert.Equal(t, wantPartition, backend.partition)
				assert.True(t, record.FromCache)
				assert.Equal(t, routerreplay.LifecycleCompleted, record.LifecycleState)
				assertApproxFloat64(t, record.ActualCost, 0)
				assertApproxFloat64(t, record.BaselineCost, 0.008)
				assertApproxFloat64(t, record.CostSavings, 0.008)
				require.NotNil(t, record.BaselineModel)
				assert.Equal(t, "baseline", *record.BaselineModel)
				nonCacheUsage := router.buildReplayUsageCost(ctx, responseUsageMetrics{promptTokens: 1000, completionTokens: 500})
				assertApproxFloat64(t, nonCacheUsage.ActualCost, 0.002)
			})
		}
	}
}

func TestCachedChatKeepsAlternativeFinishReason(t *testing.T) {
	stored := []byte(`{
		"id":"cached","object":"chat.completion","created":1,"model":"backend",
		"choices":[
			{"index":0,"message":{"role":"assistant","content":"partial"},"finish_reason":"length"},
			{"index":1,"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}
		],
		"usage":{"prompt_tokens":5,"completion_tokens":9,"total_tokens":14}
	}`)
	decision := config.Decision{
		Name:      "cached-route",
		ModelRefs: []config.ModelRef{{Model: "backend"}},
		Plugins: []config.DecisionPlugin{{
			Type: config.DecisionPluginResponseCache,
			Configuration: config.MustStructuredPayload(map[string]any{
				"enabled": true, "mode": "exact", "scope": "global",
			}),
		}},
	}
	router := &OpenAIRouter{
		Cache: &replayIdentityCache{mockStreamingCache: mockStreamingCache{exactResponse: stored}},
		Config: &config.RouterConfig{
			SemanticCache:      config.SemanticCache{InUse: true},
			IntelligentRouting: config.IntelligentRouting{Decisions: []config.Decision{decision}},
		},
	}
	request := testNeutralRequest("backend", "hello")
	request.CandidateCount = llmprotocol.Int64(2)
	ctx := &RequestContext{
		RequestID: "cached-request", TraceContext: t.Context(),
		SourceFormat: llmprotocol.OpenAIChatV1, SemanticRequest: request,
		VSRSelectedDecision: &decision,
	}

	replayed, hit := router.handleCaching(ctx, decision.Name, "backend")
	require.True(t, hit)
	require.NotNil(t, replayed.GetImmediateResponse())

	var got struct {
		Choices []struct {
			Index        int    `json:"index"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(replayed.GetImmediateResponse().GetBody(), &got))
	require.Len(t, got.Choices, 2)
	require.Equal(t, 0, got.Choices[0].Index)
	require.Equal(t, "length", got.Choices[0].FinishReason)
	require.Equal(t, 1, got.Choices[1].Index)
	require.Equal(t, "stop", got.Choices[1].FinishReason)
}
