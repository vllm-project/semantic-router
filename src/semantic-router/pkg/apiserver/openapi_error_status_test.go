//go:build !windows

package apiserver

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// TestOpenAPIListsTheErrorStatusesHandlersReturn sends requests that end in
// a handler's own error answer and checks the exact status and code, and that
// the operation's OpenAPI responses list that status.
func TestOpenAPIListsTheErrorStatusesHandlersReturn(t *testing.T) {
	ctx := context.Background()
	backend := vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})
	stores := vectorstore.NewMemoryMetadataRegistry()
	old := vectorstore.NewManager(backend, stores, 3, vectorstore.BackendTypeMemory, vectorstore.WithEmbeddingIdentity("old-model"))
	vs, err := old.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "old"})
	if err != nil {
		t.Fatal(err)
	}
	current := vectorstore.NewManager(backend, stores, 3, vectorstore.BackendTypeMemory, vectorstore.WithEmbeddingIdentity("new-model"))
	if err = current.LoadFromRegistry(ctx); err != nil {
		t.Fatal(err)
	}
	files, err := vectorstore.NewFileStore(t.TempDir(), vectorstore.NewMemoryMetadataRegistry())
	if err != nil {
		t.Fatal(err)
	}
	file, err := files.Save("notes.txt", []byte("hello"), "assistants")
	if err != nil {
		t.Fatal(err)
	}
	registry := routerruntime.NewRegistry(nil)
	registry.SetVectorStoreRuntime(&routerruntime.VectorStoreRuntime{
		Manager: current, FileStore: files, Embedder: forbiddenIdentityEmbedder{t},
		Pipeline: vectorstore.NewIngestionPipeline(backend, files, current, forbiddenIdentityEmbedder{t}, vectorstore.PipelineConfig{}),
	})
	server := &ClassificationAPIServer{runtimeRegistry: registry}
	spec := server.generateOpenAPISpec()
	attach := `{"file_id":"` + file.ID + `"}`
	for _, tc := range []struct {
		name, operation, path, body string
		handle                      http.HandlerFunc
		status                      int
		code                        string
	}{
		{
			"config that does not validate", apiConfigValidatePath, apiConfigValidatePath,
			`{"yaml":"version: v0.5\nproviders:\n  defaults:\n    model: m1\n  models:\n    - name: m1\n      descriptin: typo\nrecipes:\n  - name: default\n"}`,
			server.handleConfigValidate, http.StatusUnprocessableEntity, "CONFIG_VALIDATION_ERROR",
		},
		{
			"search a store of another embedding model", apiStorageVectorStoresPath + "/{id}/search", apiStorageVectorStoresPath + "/" + vs.ID + "/search",
			`{"query":"hello"}`, server.handleSearchVectorStore, http.StatusConflict, "EMBEDDING_REINDEX_REQUIRED",
		},
		{
			"attach to a store of another embedding model", apiStorageVectorStoresPath + "/{id}/files", apiStorageVectorStoresPath + "/" + vs.ID + "/files",
			attach, server.handleAttachFile, http.StatusConflict, "EMBEDDING_REINDEX_REQUIRED",
		},
		{
			"attach to a missing store", apiStorageVectorStoresPath + "/{id}/files", apiStorageVectorStoresPath + "/vs_missing/files",
			attach, server.handleAttachFile, http.StatusNotFound, "NOT_FOUND",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			response := httptest.NewRecorder()
			tc.handle(response, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))
			if code := parseErrorResponse(t, response.Body.Bytes()); response.Code != tc.status || code != tc.code {
				t.Fatalf("answered %d %s, want %d %s: %s", response.Code, code, tc.status, tc.code, response.Body.String())
			}
			responses := spec.Paths[tc.operation].Post.Responses
			if _, listed := responses[strconv.Itoa(tc.status)]; !listed {
				statuses := make([]string, 0, len(responses))
				for status := range responses {
					statuses = append(statuses, status)
				}
				slices.Sort(statuses)
				t.Fatalf("POST %s returns %d, but its OpenAPI responses are %v", tc.operation, tc.status, statuses)
			}
		})
	}
}

func TestOpenAPIAttachmentErrors(t *testing.T) {
	ctx := t.Context()
	backend := vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})
	stores := &unavailableStoreRegistry{StoreRegistry: vectorstore.NewMemoryMetadataRegistry()}
	manager := vectorstore.NewManager(backend, stores, 3, vectorstore.BackendTypeMemory)
	vs, err := manager.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "test"})
	if err != nil {
		t.Fatal(err)
	}
	files, err := vectorstore.NewFileStore(t.TempDir(), vectorstore.NewMemoryMetadataRegistry())
	if err != nil {
		t.Fatal(err)
	}
	started, release := make(chan struct{}, 1), make(chan struct{})
	embedder, err := embedding.NewFuncProvider("test", 3, func(ctx context.Context, text string) ([]float32, error) {
		started <- struct{}{}
		select {
		case <-release:
			return []float32{1, 0, 0}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	pipeline := vectorstore.NewIngestionPipeline(backend, files, manager, embedder, vectorstore.PipelineConfig{Workers: 1, QueueSize: 1})
	defer func() { close(release); _ = pipeline.Stop(ctx) }()
	registry := routerruntime.NewRegistry(nil)
	registry.SetVectorStoreRuntime(&routerruntime.VectorStoreRuntime{Manager: manager, FileStore: files, Pipeline: pipeline, Embedder: embedder})
	server := &ClassificationAPIServer{runtimeRegistry: registry}
	responses := server.generateOpenAPISpec().Paths[apiStorageVectorStoresPath+"/{id}/files"].Post.Responses
	save := func(filename, purpose string) string {
		t.Helper()
		file, saveErr := files.Save(filename, []byte("hello"), purpose)
		if saveErr != nil {
			t.Fatal(saveErr)
		}
		return file.ID
	}
	attach := func(id string, status int, code string) {
		t.Helper()
		response := serveVectorStoreRoute(server.handleAttachFile, http.MethodPost, apiStorageVectorStoresPath+"/"+vs.ID+"/files", fmt.Sprintf("{\"file_id\":%q}", id))
		if response.Code != status || (code != "" && parseErrorResponse(t, response.Body.Bytes()) != code) {
			t.Fatalf("attach answered %d %s, want %d %s", response.Code, response.Body.String(), status, code)
		}
		if _, ok := responses[strconv.Itoa(status)]; !ok {
			t.Fatalf("attach response %d missing from OpenAPI", status)
		}
	}
	text := save("doc.txt", "assistants")
	attach(text, http.StatusServiceUnavailable, "VECTOR_STORE_UNAVAILABLE")
	pipeline.Start()
	attach("file_missing", http.StatusNotFound, "NOT_FOUND")
	attach(save("doc.txt", "vision"), http.StatusBadRequest, "INVALID_FILE_TYPE")
	attach(save("doc.pdf", "assistants"), http.StatusBadRequest, "INVALID_FILE_TYPE")
	stores.down = true
	attach(text, http.StatusInternalServerError, "ATTACH_ERROR")
	stores.down = false
	attach(text, http.StatusOK, "")
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("worker did not start")
	}
	attach(save("queued.txt", "assistants"), http.StatusOK, "")
	attach(text, http.StatusConflict, "FILE_ALREADY_ATTACHED")
	attach(save("full.txt", "assistants"), http.StatusTooManyRequests, "QUEUE_FULL")
	got, err := manager.GetStore(vs.ID)
	if err != nil || got.FileCounts != (vectorstore.FileCounts{InProgress: 2, Total: 2}) || len(pipeline.ListFileStatuses(vs.ID)) != 2 {
		t.Fatalf("rejected attachments changed store: %+v, %v", got, err)
	}
}

func TestOpenAPIDetachErrors(t *testing.T) {
	backend := &flakyDeleteBackend{MemoryBackend: vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})}
	f := newFileDeleteFixture(t, backend)
	responses := f.server.generateOpenAPISpec().Paths[apiStorageVectorStoresPath+"/{id}/files/{file_id}"].Delete.Responses
	store := f.storeIDs[0]
	id := f.listFiles(t, store)[0].ID
	backend.down = true
	for _, tc := range []struct {
		store, id string
		status    int
		code      string
	}{
		{store, "missing", http.StatusNotFound, "NOT_FOUND"},
		{f.storeIDs[1], id, http.StatusNotFound, "NOT_FOUND"},
		{store, id, http.StatusInternalServerError, "DELETE_FAILED"},
	} {
		response := serveVectorStoreRoute(f.server.handleDetachFile, http.MethodDelete, apiStorageVectorStoresPath+"/"+tc.store+"/files/"+tc.id, "")
		if response.Code != tc.status || parseErrorResponse(t, response.Body.Bytes()) != tc.code {
			t.Fatalf("detach answered %d %s, want %d %s", response.Code, response.Body.String(), tc.status, tc.code)
		}
		if _, listed := responses[strconv.Itoa(tc.status)]; !listed {
			t.Fatalf("detach response %d missing from OpenAPI", tc.status)
		}
	}
	if len(f.listFiles(t, store)) != 1 || f.fileCounts(t, store) != (vectorstore.FileCounts{Completed: 1, Total: 1}) {
		t.Fatal("failed detach removed attachment")
	}
	backend.down = false
	response := serveVectorStoreRoute(f.server.handleDetachFile, http.MethodDelete, apiStorageVectorStoresPath+"/"+store+"/files/"+id, "")
	if response.Code != http.StatusOK || len(f.listFiles(t, store)) != 0 || f.fileCounts(t, store) != (vectorstore.FileCounts{}) {
		t.Fatalf("detach retry: %d %s", response.Code, response.Body.String())
	}
}
