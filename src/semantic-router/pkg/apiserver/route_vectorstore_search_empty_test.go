//go:build !windows

package apiserver

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// nilSearchBackend answers a search with no hits as the Milvus, Valkey and
// Llama Stack backends do: a nil slice.
type nilSearchBackend struct{ *vectorstore.MemoryBackend }

func (nilSearchBackend) Search(context.Context, string, []float32, int, float32, map[string]interface{}) ([]vectorstore.SearchResult, error) {
	return nil, nil
}

func TestVectorStoreSearchWithoutHitsAnswersAnEmptyArray(t *testing.T) {
	ctx := context.Background()
	backend := nilSearchBackend{vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})}
	manager := vectorstore.NewManager(backend, vectorstore.NewMemoryMetadataRegistry(), 3, vectorstore.BackendTypeMemory)
	store, err := manager.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "search"})
	if err != nil {
		t.Fatal(err)
	}
	registry := routerruntime.NewRegistry(nil)
	registry.SetVectorStoreRuntime(&routerruntime.VectorStoreRuntime{Manager: manager, Embedder: &recordingSearchEmbedder{}})
	server := &ClassificationAPIServer{runtimeRegistry: registry}

	request := httptest.NewRequest(http.MethodPost, apiStorageVectorStoresPath+"/"+store.ID+"/search",
		strings.NewReader(`{"query":"nothing matches this"}`))
	response := httptest.NewRecorder()
	server.handleSearchVectorStore(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("search failed: %d %s", response.Code, response.Body.String())
	}
	var page map[string]json.RawMessage
	if err := json.Unmarshal(response.Body.Bytes(), &page); err != nil {
		t.Fatalf("parse search response: %v (%s)", err, response.Body.String())
	}
	if got := string(page["data"]); got != "[]" {
		t.Fatalf("data = %s, want [] (%s)", got, response.Body.String())
	}
}
