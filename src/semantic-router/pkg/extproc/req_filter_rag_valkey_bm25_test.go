package extproc

import (
	"cmp"
	"context"
	"os"
	"strconv"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// StorageIntegration: valkey
func TestContextSourceRecallsByBM25FromValkey(t *testing.T) {
	storagetest.Require(t, "valkey")
	port, err := strconv.Atoi(cmp.Or(os.Getenv("VALKEY_PORT"), "6379"))
	require.NoError(t, err)
	backend, err := vectorstore.NewValkeyBackend(vectorstore.ValkeyBackendConfig{
		Host: cmp.Or(os.Getenv("VALKEY_HOST"), "localhost"), Port: port, CollectionPrefix: "test_rag_bm25_",
	})
	require.NoError(t, err)
	t.Cleanup(func() { _ = backend.Close() })
	manager := vectorstore.NewManager(backend, vectorstore.NewMemoryMetadataRegistry(), 3, vectorstore.BackendTypeValkey)
	router, storeID := ragVectorStoreOver(t, manager, nil)
	router.Config = &config.RouterConfig{}
	t.Cleanup(func() { _ = manager.DeleteStore(context.Background(), storeID) })

	ctx, request := contextRequestContext(config.ContextPluginConfig{Enabled: true, Sources: []config.ContextSource{
		ragSource(storeID, &config.MatchConfig{Recall: &config.MatchRecall{Method: config.MatchRecallBM25, TopK: 5}}),
	}})
	require.NoError(t, router.retrieveContextSources(ctx, contextQuery, request))
	require.Equal(t, "refunds take 14 business days", ctx.RAGRetrievedContext)
	require.Equal(t, []string{ragContextToolName}, toolExchanges(request))
}
