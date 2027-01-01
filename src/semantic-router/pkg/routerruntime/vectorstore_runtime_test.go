package routerruntime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/lib/pq"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/postgres"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// The vector store embeds with the openai_embeddings deployment
// embeddings.default names, as it did with the deprecated endpoint block.
func TestVectorStoreEmbedsWithTheEmbeddingsDefaultDeployment(t *testing.T) {
	var requests []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Model string   `json:"model"`
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
			return
		}
		requests = append(requests, request.Model)
		data := make([]map[string]any, len(request.Input))
		for i := range data {
			data[i] = map[string]any{"index": i, "embedding": []float32{0, 1}}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	defer server.Close()

	cfg := &config.RouterConfig{VectorStore: &config.VectorStoreConfig{
		Enabled: true, BackendType: "memory", Embedding: &config.EmbeddingBinding{Dimension: 2},
		FileStorageDir: t.TempDir(), MetadataStore: "memory",
	}}
	cfg.ModelDeployments = map[string]config.ModelDeployment{"remote-embed": {
		Provider: config.OpenAIEmbeddingsProvider, Endpoint: server.URL, Model: "bge-m3",
		Capabilities: &config.DeploymentCapabilities{Dimensions: 2},
	}}
	cfg.EmbeddingDeployment = "remote-embed"
	if copied := vectorStoreEmbeddingConfig(cfg); copied.EmbeddingDeployment != "remote-embed" {
		t.Fatalf("the vector store's configuration lost embeddings.default: %q", copied.EmbeddingDeployment)
	}
	runtime, err := NewVectorStoreRuntime(cfg, nil, nil)
	if err != nil {
		t.Fatalf("the vector store did not prepare the embeddings.default deployment: %v", err)
	}
	t.Cleanup(func() {
		if shutdownErr := runtime.Shutdown(); shutdownErr != nil {
			t.Error(shutdownErr)
		}
	})
	vector, err := runtime.Embedder.Embed(context.Background(), "ingestion query")
	if err != nil || !reflect.DeepEqual(vector, []float32{0, 1}) {
		t.Fatalf("embedded %v (err %v), want the remote deployment's vector", vector, err)
	}
	if len(requests) == 0 || requests[len(requests)-1] != "bge-m3" {
		t.Fatalf("the remote deployment was not asked: %v", requests)
	}
}

func TestVectorStoreResolvesPreparedOmniWidthBeforeSelectingView(t *testing.T) {
	for _, size := range []int{384, 768} {
		provider, _ := embedding.NewFuncProvider("owned-test", size, func(context.Context, string) ([]float32, error) {
			t.Fatal("preparation ran inference")
			return nil, nil
		})
		prepared := embedding.NewSet(map[string]embedding.Provider{"omni": provider}, "omni")
		for _, requested := range []int{0, size} {
			selected, dimension, err := prepareVectorStoreEmbedding(prepared, "omni", requested)
			if err != nil || dimension != size || selected.Dimension() != size {
				t.Fatalf("size %d requested %d: %v", size, requested, err)
			}
		}
		for _, requested := range []int{-1, 128} {
			if _, _, err := prepareVectorStoreEmbedding(prepared, "omni", requested); err == nil {
				t.Fatal("unchecked option view accepted an unsupported dimension")
			}
		}
	}
}

func TestVectorStoreRuntimeUsesEndpointWidthForStorage(t *testing.T) {
	for _, size := range []int{384, 768} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Input []string `json:"input"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Error(err)
					return
				}
				values := make([]float32, size)
				values[0] = 1
				data := make([]map[string]any, len(request.Input))
				for i := range data {
					data[i] = map[string]any{"index": i, "embedding": values}
				}
				_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
			}))
			defer server.Close()
			makeConfig := func(dimension int) *config.RouterConfig {
				cfg := &config.RouterConfig{VectorStore: &config.VectorStoreConfig{Enabled: true, BackendType: "memory", Embedding: &config.EmbeddingBinding{Dimension: dimension}, FileStorageDir: filepath.Join(t.TempDir(), "files"), MetadataStore: "memory"}}
				cfg.EmbeddingDeployment = "prepared"
				cfg.ModelDeployments = map[string]config.ModelDeployment{"prepared": {
					Provider: config.OpenAIEmbeddingsProvider, Endpoint: server.URL, Model: "prepared", Capabilities: &config.DeploymentCapabilities{Dimensions: size},
				}}
				return cfg
			}
			cfg := makeConfig(0)
			runtime, err := NewVectorStoreRuntime(cfg, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if shutdownErr := runtime.Shutdown(); shutdownErr != nil {
					t.Error(shutdownErr)
				}
			})
			if runtime.dimension != size || runtime.Embedder.Dimension() != size {
				t.Fatalf("default width did not resolve to %d", size)
			}
			if _, createErr := runtime.Manager.CreateStore(context.Background(), vectorstore.CreateStoreRequest{Name: "actual-width"}); createErr != nil {
				t.Fatal(createErr)
			}
			values, err := runtime.Embedder.Embed(context.Background(), "document")
			if err != nil || len(values) != size {
				t.Fatalf("full output lost: %d %v", len(values), err)
			}
			bad := makeConfig(128)
			if _, err := NewVectorStoreRuntime(bad, nil, nil); err == nil {
				t.Fatal("explicit mismatch accepted")
			}
			if _, err := os.Stat(bad.VectorStore.FileStorageDir); !os.IsNotExist(err) {
				t.Fatal("invalid width opened storage before rejecting")
			}
		})
	}
}

// runtimeIdentityProvider identifies its vectors as a model runtime
// embedding does, by package digest and view.
type runtimeIdentityProvider struct {
	embedding.Provider
	digest string
}

func (p runtimeIdentityProvider) RepresentationIdentity(options embedding.Options, policy string) (embedding.ContentIdentity, error) {
	return embedding.IdentityForRuntime(embedding.RuntimeDescriptor{
		ModelType: "mmbert", Runtime: "model_runtime", PoolingContract: "mean",
		Artifacts: []embedding.ArtifactDigest{{Role: "package", SHA256: p.digest}},
		Layer:     options.Layer, Dimension: options.Dimension,
	}, policy)
}

func TestVectorStoreRejectsStoresOfAnotherRepresentation(t *testing.T) {
	ctx := context.Background()
	provider, err := embedding.NewFuncProvider(config.ModelRuntimeProvider, 3, func(context.Context, string) ([]float32, error) {
		t.Fatal("identity resolution ran inference")
		return nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	identity, err := resolveVectorStoreEmbeddingIdentity(runtimeIdentityProvider{Provider: provider, digest: strings.Repeat("a", 64)}, config.EmbeddingDefaultDeployment, 3)
	if err != nil || identity.Fingerprint == "" {
		t.Fatalf("runtime embedding has no vector-store identity: %+v %v", identity, err)
	}
	upgraded, err := resolveVectorStoreEmbeddingIdentity(runtimeIdentityProvider{Provider: provider, digest: strings.Repeat("b", 64)}, config.EmbeddingDefaultDeployment, 3)
	if err != nil || upgraded.Fingerprint == identity.Fingerprint {
		t.Fatalf("a changed model package kept the vector-store identity: %+v %v", upgraded, err)
	}

	backend := vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})
	registry := vectorstore.NewMemoryMetadataRegistry()
	old := vectorstore.NewManager(backend, registry, 3, vectorstore.BackendTypeMemory, vectorstore.WithEmbeddingIdentity(identity.Fingerprint))
	store, err := old.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "old package"})
	if err != nil {
		t.Fatal(err)
	}
	chunk := vectorstore.EmbeddedChunk{ID: "old", Content: "historical", Embedding: []float32{1, 0, 0}}
	if err = old.InsertChunks(ctx, store.ID, []vectorstore.EmbeddedChunk{chunk}); err != nil {
		t.Fatal(err)
	}

	current := vectorstore.NewManager(backend, registry, 3, vectorstore.BackendTypeMemory, vectorstore.WithEmbeddingIdentity(upgraded.Fingerprint))
	if err = current.LoadFromRegistry(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err = current.Search(ctx, store.ID, chunk.Embedding, 1, 0, nil); !errors.Is(err, vectorstore.ErrEmbeddingIncompatible) {
		t.Fatalf("a query of the new package compared with vectors of the old one: %v", err)
	}
	if err = current.InsertChunks(ctx, store.ID, []vectorstore.EmbeddedChunk{chunk}); !errors.Is(err, vectorstore.ErrEmbeddingIncompatible) {
		t.Fatalf("a vector of the new package appended to a store of the old one: %v", err)
	}

	fresh, err := current.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "new package"})
	if err != nil {
		t.Fatal(err)
	}
	if fresh.Metadata[vectorstore.EmbeddingIdentityMetadataKey] != upgraded.Fingerprint {
		t.Fatal("new vector store omitted the representation identity")
	}
	if err = current.InsertChunks(ctx, fresh.ID, []vectorstore.EmbeddedChunk{chunk}); err != nil {
		t.Fatal(err)
	}
	restarted := vectorstore.NewManager(backend, registry, 3, vectorstore.BackendTypeMemory, vectorstore.WithEmbeddingIdentity(upgraded.Fingerprint))
	if err = restarted.LoadFromRegistry(ctx); err != nil {
		t.Fatal(err)
	}
	results, err := restarted.Search(ctx, fresh.ID, chunk.Embedding, 1, 0, nil)
	if err != nil || len(results) != 1 {
		t.Fatalf("matching identity could not reuse the new store: %v %v", results, err)
	}
	if _, err = restarted.Search(ctx, store.ID, chunk.Embedding, 1, 0, nil); !errors.Is(err, vectorstore.ErrEmbeddingIncompatible) {
		t.Fatalf("restart adopted the old package's vector store: %v", err)
	}
}

// A provider that cannot state a content identity (a remote endpoint) keeps
// the configured store namespace, whatever the model is called.
func TestVectorStoreProvidersWithoutContentIdentityKeepTheirNamespace(t *testing.T) {
	embed := func(context.Context, string) ([]float32, error) { return []float32{1, 0, 0}, nil }
	for _, backend := range []string{"test", config.EmbeddingBackendOpenAICompatible} {
		provider, err := embedding.NewFuncProvider(backend, 3, embed)
		if err != nil {
			t.Fatal(err)
		}
		for _, deployment := range []string{config.EmbeddingDefaultDeployment, "qwen3-embedding"} {
			identity, err := resolveVectorStoreEmbeddingIdentity(provider, deployment, 3)
			if err != nil || identity.Fingerprint != "" {
				t.Fatalf("%s %s acquired a new namespace: %+v %v", backend, deployment, identity, err)
			}
		}
	}
}

type trackedVectorBackend struct {
	vectorstore.VectorStoreBackend
	closes atomic.Int32
	err    error
}

func (b *trackedVectorBackend) Close() error {
	b.closes.Add(1)
	return b.err
}

func TestVectorStoreShutdownOnce(t *testing.T) {
	backend := &trackedVectorBackend{err: errors.New("backend close")}
	registry := &trackedVectorBackend{err: errors.New("registry close")}
	provider := &trackedVectorBackend{err: errors.New("embedding close")}
	r := &VectorStoreRuntime{Backend: backend, registryCloser: registry, embeddings: embedding.NewSet(nil, "", provider)}
	var wg sync.WaitGroup
	results := make(chan error, 12)
	for range cap(results) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			results <- r.ShutdownContext(t.Context())
		}()
	}
	wg.Wait()
	close(results)
	failures := 0
	for err := range results {
		if err != nil {
			failures++
			if !errors.Is(err, provider.err) || !errors.Is(err, registry.err) || !errors.Is(err, backend.err) {
				t.Fatalf("missing close error: %v", err)
			}
		}
	}
	if err := r.Shutdown(); err != nil || failures != 1 || provider.closes.Load() != 1 || registry.closes.Load() != 1 || backend.closes.Load() != 1 {
		t.Fatalf("retry = %v, failures = %d, closes = %d/%d/%d", err, failures, provider.closes.Load(), registry.closes.Load(), backend.closes.Load())
	}
}

func TestVectorStoreShutdownRetriesAfterTimeout(t *testing.T) {
	ctx := t.Context()
	backend := &trackedVectorBackend{VectorStoreBackend: vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})}
	registry := vectorstore.NewMemoryMetadataRegistry()
	files, err := vectorstore.NewFileStore(t.TempDir(), registry)
	if err != nil {
		t.Fatal(err)
	}
	manager := vectorstore.NewManager(backend, registry, 2, vectorstore.BackendTypeMemory)
	store, err := manager.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "test"})
	if err != nil {
		t.Fatal(err)
	}
	file, err := files.Save("test.txt", []byte("text"), "assistants")
	if err != nil {
		t.Fatal(err)
	}
	started, release := make(chan struct{}), make(chan struct{})
	embedder, err := embedding.NewFuncProvider("test", 2, func(context.Context, string) ([]float32, error) {
		close(started)
		<-release
		return []float32{1, 0}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	pipeline := vectorstore.NewIngestionPipeline(backend, files, manager, embedder, vectorstore.PipelineConfig{Workers: 1})
	pipeline.Start()
	closer := &trackedVectorBackend{}
	r := &VectorStoreRuntime{Pipeline: pipeline, Backend: backend, registryCloser: closer, drainTimeout: 5 * time.Second}
	unblock := sync.OnceFunc(func() { close(release) })
	defer func() { unblock(); _ = r.Shutdown() }()
	if _, err := pipeline.AttachFile(store.ID, file.ID, nil); err != nil {
		t.Fatal(err)
	}
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("embedding did not start")
	}
	stopCtx, cancel := context.WithTimeout(ctx, 20*time.Millisecond)
	defer cancel()
	if err := r.ShutdownContext(stopCtx); !errors.Is(err, context.DeadlineExceeded) || closer.closes.Load() != 0 || backend.closes.Load() != 0 {
		t.Fatalf("premature shutdown: %v, closes = %d/%d", err, closer.closes.Load(), backend.closes.Load())
	}
	unblock()
	if err := r.ShutdownContext(ctx); err != nil || closer.closes.Load() != 1 || backend.closes.Load() != 1 {
		t.Fatalf("retry: %v, closes = %d/%d", err, closer.closes.Load(), backend.closes.Load())
	}
}

type failingStartupRegistry struct {
	*vectorstore.MemoryMetadataRegistry
	storeErr, fileErr, attachmentErr error
	storeCtx, fileCtx, attachmentCtx context.Context
}

func (r *failingStartupRegistry) ListStores(ctx context.Context) ([]*vectorstore.VectorStore, error) {
	r.storeCtx = ctx
	return nil, r.storeErr
}

func (r *failingStartupRegistry) ListFiles(ctx context.Context) ([]*vectorstore.FileRecord, error) {
	r.fileCtx = ctx
	return nil, r.fileErr
}

func (r *failingStartupRegistry) ListVectorStoreFiles(ctx context.Context) ([]*vectorstore.VectorStoreFile, error) {
	r.attachmentCtx = ctx
	return nil, r.attachmentErr
}

func vectorStoreStartupConfig(t *testing.T) *config.RouterConfig {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Input []string `json:"input"`
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
			return
		}
		data := make([]map[string]any, len(request.Input))
		for i := range data {
			data[i] = map[string]any{"index": i, "embedding": []float32{0, 1}}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"data": data})
	}))
	t.Cleanup(server.Close)
	cfg := &config.RouterConfig{VectorStore: &config.VectorStoreConfig{
		Enabled: true, BackendType: "memory", Embedding: &config.EmbeddingBinding{Dimension: 2},
		FileStorageDir: t.TempDir(), MetadataStore: "memory",
	}}
	cfg.EmbeddingDeployment = "remote"
	cfg.ModelDeployments = map[string]config.ModelDeployment{"remote": {
		Provider: config.OpenAIEmbeddingsProvider, Endpoint: server.URL, Model: "test",
		Capabilities: &config.DeploymentCapabilities{Dimensions: 2},
	}}
	return cfg
}

func TestVectorStoreStartupRegistryFailureClosesResources(t *testing.T) {
	failure := errors.New("registry unavailable")
	for _, name := range []string{"stores", "files", "attachments"} {
		t.Run(name, func(t *testing.T) {
			cfg := vectorStoreStartupConfig(t)
			reg := &failingStartupRegistry{}
			switch name {
			case "stores":
				reg.storeErr = failure
			case "files":
				reg.fileErr = failure
			case "attachments":
				reg.attachmentErr = failure
			}
			backend, closer := &trackedVectorBackend{}, &trackedVectorBackend{}
			r, err := newVectorStoreRuntime(cfg, nil, nil, func(*config.RouterConfig) (vectorstore.StoreRegistry, vectorstore.FileRegistry, vectorstore.VectorStoreFileRegistry, io.Closer, error) {
				return reg, reg, reg, closer, nil
			}, func(string, vectorstore.BackendConfigs) (vectorstore.VectorStoreBackend, error) {
				return backend, nil
			})
			if r != nil || !errors.Is(err, failure) || backend.closes.Load() != 1 || closer.closes.Load() != 1 {
				t.Fatalf("runtime = %v, error = %v, closes = %d/%d", r, err, backend.closes.Load(), closer.closes.Load())
			}
			if deadline, ok := reg.storeCtx.Deadline(); !ok || time.Until(deadline) > 15*time.Second || !errors.Is(reg.storeCtx.Err(), context.Canceled) {
				t.Fatalf("unexpected load context: %v", reg.storeCtx)
			}
			if name == "stores" && reg.fileCtx != nil || name != "stores" && reg.fileCtx != reg.storeCtx {
				t.Fatalf("unexpected file registry load: %v", reg.fileCtx)
			}
			if name == "attachments" && reg.attachmentCtx != reg.storeCtx || name != "attachments" && reg.attachmentCtx != nil {
				t.Fatalf("unexpected attachment registry load: %v", reg.attachmentCtx)
			}
		})
	}
}

func TestVectorStoreRuntimeRestoresAttachments(t *testing.T) {
	cfg := vectorStoreStartupConfig(t)
	reg := vectorstore.NewMemoryMetadataRegistry()
	backend := vectorstore.NewMemoryBackend(vectorstore.MemoryBackendConfig{})
	testRuntimeAttachmentRestart(t, func() (*VectorStoreRuntime, error) {
		return newVectorStoreRuntime(cfg, nil, nil, func(*config.RouterConfig) (vectorstore.StoreRegistry, vectorstore.FileRegistry, vectorstore.VectorStoreFileRegistry, io.Closer, error) {
			return reg, reg, reg, nil, nil
		}, func(string, vectorstore.BackendConfigs) (vectorstore.VectorStoreBackend, error) {
			return backend, nil
		})
	}, reg)
}

// StorageIntegration: postgres
func TestVectorStoreRuntimePostgresRestart(t *testing.T) {
	storagetest.Require(t, "postgres")
	path := os.Getenv("VSR_TEST_POSTGRES_CONFIG")
	if path == "" {
		storagetest.Unavailable(t, "postgres", "set VSR_TEST_POSTGRES_CONFIG to a disposable database config file")
	}
	raw, err := os.ReadFile(path)
	require.NoError(t, err)
	cfg := vectorStoreStartupConfig(t)
	cfg.VectorStore.MetadataStore = "postgres"
	pg := &config.VectorStoreMetadataPostgresConfig{}
	require.NoError(t, json.Unmarshal(raw, pg))
	cfg.VectorStore.MetadataPostgres = pg
	rc, err := postgres.NewRuntimeConfig(buildVectorStorePostgresConfig(pg), "vector_store_registry")
	require.NoError(t, err)
	db, err := postgres.OpenDB(t.Context(), rc)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, db.Close()) })
	schema := "vsr_" + strings.ReplaceAll(uuid.NewString(), "-", "")
	_, err = db.ExecContext(t.Context(), "CREATE SCHEMA "+pq.QuoteIdentifier(schema))
	require.NoError(t, err)
	t.Cleanup(func() {
		_, dropErr := db.Exec("DROP SCHEMA " + pq.QuoteIdentifier(schema) + " CASCADE")
		require.NoError(t, dropErr)
	})
	t.Setenv("PGOPTIONS", "-c search_path="+schema)
	reg, err := vectorstore.NewPostgresMetadataRegistry(buildVectorStorePostgresConfig(pg))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, reg.Close()) })
	testRuntimeAttachmentRestart(t, func() (*VectorStoreRuntime, error) {
		return NewVectorStoreRuntime(cfg, nil, nil)
	}, reg)
}

func testRuntimeAttachmentRestart(t *testing.T, open func() (*VectorStoreRuntime, error), reg vectorstore.VectorStoreFileRegistry) {
	t.Helper()
	ctx := t.Context()
	first, err := open()
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, first.Shutdown()) })
	store, err := first.Manager.CreateStore(ctx, vectorstore.CreateStoreRequest{Name: "restart"})
	require.NoError(t, err)
	file, err := first.FileStore.Save("ready.txt", []byte("indexed"), "assistants")
	require.NoError(t, err)
	attached, err := first.Pipeline.AttachFile(store.ID, file.ID, nil)
	require.NoError(t, err)
	require.Eventually(t, func() bool {
		got, statusErr := first.Pipeline.GetFileStatus(attached.ID)
		return statusErr == nil && got.Status == "completed"
	}, 5*time.Second, 10*time.Millisecond)
	pending, err := first.FileStore.Save("pending.txt", []byte("interrupted"), "assistants")
	require.NoError(t, err)
	require.NoError(t, first.Shutdown())
	interrupted := &vectorstore.VectorStoreFile{ID: "vsf_interrupted", VectorStoreID: store.ID, FileID: pending.ID, Status: "in_progress"}
	require.NoError(t, reg.SaveVectorStoreFile(ctx, interrupted))
	second, err := open()
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, second.Shutdown()) })
	got, err := second.Pipeline.GetFileStatus(attached.ID)
	require.NoError(t, err)
	require.Equal(t, "completed", got.Status)
	_, err = second.Pipeline.AttachFile(store.ID, file.ID, nil)
	require.ErrorIs(t, err, vectorstore.ErrFileAlreadyAttached)
	failed, err := second.Pipeline.GetFileStatus(interrupted.ID)
	require.NoError(t, err)
	require.Equal(t, "failed", failed.Status)
	require.NotNil(t, failed.LastError)
	require.Equal(t, "interrupted", failed.LastError.Code)
	savedFiles, err := reg.ListVectorStoreFiles(ctx)
	require.NoError(t, err)
	require.ElementsMatch(t, []*vectorstore.VectorStoreFile{got, failed}, savedFiles)
	restored, err := second.Manager.GetStore(store.ID)
	require.NoError(t, err)
	require.Equal(t, vectorstore.FileCounts{Completed: 1, Failed: 1, Total: 2}, restored.FileCounts)
}
