//go:build !windows

package apiserver

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// TestListVectorStoreFilesChecksParentStore sends the file-list request for an
// existing store without attachments and for an ID that does not exist. The
// first answers 200 with an empty page; the second answers the same 404 the
// store detail endpoint returns instead of an empty page.
func TestListVectorStoreFilesChecksParentStore(t *testing.T) {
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

	t.Run("existing store without attachments", func(t *testing.T) {
		response := serveVectorStoreRoute(server.handleListVectorStoreFiles, http.MethodGet, apiStorageVectorStoresPath+"/"+store.ID+"/files", "")
		if response.Code != http.StatusOK {
			t.Fatalf("status = %d, want 200: %s", response.Code, response.Body.String())
		}
		var page objectListResponse[*vectorstore.VectorStoreFile]
		if err := json.Unmarshal(response.Body.Bytes(), &page); err != nil {
			t.Fatalf("decode list response: %v", err)
		}
		if page.Object != "list" || len(page.Data) != 0 {
			t.Fatalf("page = %+v, want an empty list", page)
		}
	})

	t.Run("nonexistent store", func(t *testing.T) {
		storePath := apiStorageVectorStoresPath + "/vs_missing"
		detail := serveVectorStoreRoute(server.handleGetVectorStore, http.MethodGet, storePath, "")
		listed := serveVectorStoreRoute(server.handleListVectorStoreFiles, http.MethodGet, storePath+"/files", "")

		if listed.Code != http.StatusNotFound {
			t.Fatalf("status = %d, want 404: %s", listed.Code, listed.Body.String())
		}
		if code := parseErrorResponse(t, listed.Body.Bytes()); code != "NOT_FOUND" {
			t.Fatalf("code = %s, want NOT_FOUND", code)
		}
		// The message matches the store detail endpoint's answer; the two
		// bodies differ only in their per-request timestamp and request ID.
		if listMessage, detailMessage := errorMessage(t, listed.Body.Bytes()), errorMessage(t, detail.Body.Bytes()); listMessage != detailMessage {
			t.Fatalf("message = %q, want the store detail message %q", listMessage, detailMessage)
		}
	})
}

func errorMessage(t *testing.T, body []byte) string {
	t.Helper()
	var response managementErrorResponse
	if err := json.Unmarshal(body, &response); err != nil {
		t.Fatalf("decode error response: %v", err)
	}
	return response.Error.Message
}
