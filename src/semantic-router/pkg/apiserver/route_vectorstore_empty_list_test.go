//go:build !windows

package apiserver

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// rawListData returns the raw "data" member of a list response body.
func rawListData(t *testing.T, body []byte) string {
	t.Helper()
	var page map[string]json.RawMessage
	if err := json.Unmarshal(body, &page); err != nil {
		t.Fatalf("decode list response: %v", err)
	}
	return string(page["data"])
}

// TestListVectorStoreFilesEmptyStoreReturnsArray lists the files of a new
// store. OpenAI-compatible clients iterate "data", so an empty page must be
// [] rather than null.
func TestListVectorStoreFilesEmptyStoreReturnsArray(t *testing.T) {
	ctx := context.Background()
	backend := vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})
	manager := vectorstore.NewManager(backend, vectorstore.NewMemoryMetadataRegistry(), 3, vectorstore.BackendTypeMemory)
	files, err := vectorstore.NewFileStore(t.TempDir(), vectorstore.NewMemoryMetadataRegistry())
	if err != nil {
		t.Fatal(err)
	}
	pipeline := vectorstore.NewIngestionPipeline(backend, files, manager, constantEmbedder{}, vectorstore.PipelineConfig{Workers: 1})
	registry := routerruntime.NewRegistry(nil)
	registry.SetVectorStoreRuntime(&routerruntime.VectorStoreRuntime{
		Manager: manager, FileStore: files, Pipeline: pipeline, Embedder: constantEmbedder{},
	})
	server := &ClassificationAPIServer{runtimeRegistry: registry}

	store, err := manager.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "empty"})
	if err != nil {
		t.Fatal(err)
	}

	response := serveVectorStoreRoute(server.handleListVectorStoreFiles, http.MethodGet, apiStorageVectorStoresPath+"/"+store.ID+"/files", "")
	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", response.Code, response.Body.String())
	}
	if data := rawListData(t, response.Body.Bytes()); data != "[]" {
		t.Fatalf("data = %s, want []: %s", data, response.Body.String())
	}
}

// TestHandleListVectorStoresPastLastPageReturnsArray pages past the last
// store with the after cursor, which is how a client finds the end of the
// listing.
func TestHandleListVectorStoresPastLastPageReturnsArray(t *testing.T) {
	ctx := context.Background()
	registry := vectorstore.NewMemoryMetadataRegistry()
	for _, id := range []string{"vs_a", "vs_b"} {
		if err := registry.SaveStore(ctx, &vectorstore.VectorStore{
			ID: id, Object: "vector_store", CreatedAt: 1, Status: "active",
		}); err != nil {
			t.Fatalf("save store %s: %v", id, err)
		}
	}
	manager := vectorstore.NewManager(
		vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{}),
		registry, 2, vectorstore.BackendTypeMemory,
	)
	if err := manager.LoadFromRegistry(ctx); err != nil {
		t.Fatalf("load stores: %v", err)
	}
	SetVectorStoreManager(manager)
	t.Cleanup(func() { SetVectorStoreManager(nil) })

	server := &ClassificationAPIServer{}
	// Stores sort newest first, then by ID descending, so vs_a is last.
	request := httptest.NewRequest(http.MethodGet, "/api/v1/storage/vector-stores?limit=2&after=vs_a", nil)
	response := httptest.NewRecorder()
	server.handleListVectorStores(response, request)
	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", response.Code, response.Body.String())
	}
	if data := rawListData(t, response.Body.Bytes()); data != "[]" {
		t.Fatalf("data = %s, want []: %s", data, response.Body.String())
	}
}
