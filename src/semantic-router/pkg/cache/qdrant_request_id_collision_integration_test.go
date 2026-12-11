//go:build !windows

package cache

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// These tests drive the Qdrant semantic cache through ResponseCacheService,
// the entry point the router uses, with the partitions the router builds for
// `response_cache: {scope: user}`. The request ID is the client's
// x-request-id header, which Envoy forwards unchanged because the router's
// listener leaves use_remote_address off.

func newQdrantReproService(t *testing.T) *ResponseCacheService {
	t.Helper()
	storagetest.Require(t, "qdrant")
	host := os.Getenv("QDRANT_HOST")
	if host == "" {
		host = "localhost"
	}
	port := 6334
	if configured := os.Getenv("QDRANT_PORT"); configured != "" {
		parsed, err := strconv.Atoi(configured)
		require.NoError(t, err)
		port = parsed
	}
	store, err := NewQdrantCache(QdrantCacheOptions{
		EmbeddingProvider:   cacheTestEmbeddingProvider(),
		Enabled:             true,
		TTLSeconds:          600,
		SimilarityThreshold: 0.8,
		EmbeddingDeployment: "qwen3-embedding",
		Config: &config.QdrantConfig{
			Host: host, Port: port, ConnectTimeout: 30,
			CollectionName: fmt.Sprintf("reqid_collision_%d", time.Now().UnixNano()),
		},
	})
	if err != nil {
		storagetest.Unavailable(t, "qdrant", fmt.Sprintf("Qdrant unavailable: %v", err))
	}
	t.Cleanup(func() {
		_ = store.client.DeleteCollection(context.Background(), store.collectionName)
		_ = store.Close()
	})
	return NewResponseCacheService(NewLegacyBackendAdapter(store, QdrantCacheType), ResponseCacheServiceOptions{})
}

func qdrantReproIdentity(user, query string) CacheIdentity {
	return CacheIdentity{
		Partition: CachePartition{
			Recipe: "default", Decision: "general", RequestModel: "auto",
			SelectedModel: "gemini-2.5-flash", Protocol: "openai:body",
			Namespace: UserScopeNamespace("user:" + user),
		},
		ExactFingerprint:         "exact-" + user + "-" + query,
		CompatibilityFingerprint: "compatible",
		SemanticQuery:            query,
	}
}

func qdrantReproStore(t *testing.T, service *ResponseCacheService, requestID, user, query, answer string) {
	t.Helper()
	require.NoError(t, service.StoreSemantic(context.Background(), CacheWrite{
		Identity:     qdrantReproIdentity(user, query),
		RequestID:    requestID,
		ResponseBody: []byte(fmt.Sprintf(`{"answer":%q}`, answer)),
		TTL:          TTL(10 * time.Minute),
	}))
}

func qdrantReproHit(t *testing.T, service *ResponseCacheService, user, query string) bool {
	t.Helper()
	recall, err := service.LookupSemantic(context.Background(), SemanticLookup{
		Identity: qdrantReproIdentity(user, query),
		Bounds:   SimilarityBounds{MinSimilarity: 0.8, TopK: 1},
	})
	require.NoError(t, err)
	return len(recall.Candidates) > 0
}

// StorageIntegration: qdrant
func TestQdrantSemanticEntriesWithSameRequestIDStayIsolated(t *testing.T) {
	service := newQdrantReproService(t)
	const aliceQuery = "What is the refund policy for enterprise plans?"
	const bobQuery = "How do I rotate my API key?"

	// Control: distinct request IDs, both answers stay cached.
	qdrantReproStore(t, service, "req-ctl-a", "carol", aliceQuery, "carol's answer")
	qdrantReproStore(t, service, "req-ctl-b", "dave", bobQuery, "dave's answer")
	require.True(t, qdrantReproHit(t, service, "carol", aliceQuery), "control: carol's entry must hit")
	require.True(t, qdrantReproHit(t, service, "dave", bobQuery), "control: dave's entry must hit")

	// Two users' requests that carry the same x-request-id.
	qdrantReproStore(t, service, "req-123", "alice", aliceQuery, "alice's answer")
	qdrantReproStore(t, service, "req-123", "bob", bobQuery, "bob's answer")
	require.True(t, qdrantReproHit(t, service, "bob", bobQuery))
	require.True(t, qdrantReproHit(t, service, "alice", aliceQuery),
		"alice's cached answer was replaced by bob's write that reused her x-request-id")
}

// A client or gateway that sends one x-request-id for a whole session keeps
// only its last answer cached.
//
// StorageIntegration: qdrant
func TestQdrantSemanticEntriesOfOneSessionIDAllStayCached(t *testing.T) {
	service := newQdrantReproService(t)
	questions := []string{
		"What is the refund policy for enterprise plans?",
		"How do I rotate my API key?",
		"Which regions does the service run in?",
	}
	for _, question := range questions {
		qdrantReproStore(t, service, "session-42", "alice", question, "answer to "+question)
	}
	for _, question := range questions {
		require.True(t, qdrantReproHit(t, service, "alice", question),
			"%q is no longer cached: a later write with the same x-request-id replaced it", question)
	}
}
