package routerruntime

import (
	"context"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/serving"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/postgres"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

// VectorStoreRuntime owns the vector-store services shared by the API server
// and request-time RAG retrieval.
type VectorStoreRuntime struct {
	FileStore *vectorstore.FileStore
	Backend   vectorstore.VectorStoreBackend
	Manager   *vectorstore.Manager
	Pipeline  *vectorstore.IngestionPipeline
	Embedder  vectorstore.Embedder
	// deployment embeds documents and queries at dimension.
	deployment     string
	dimension      int
	registryCloser io.Closer
	embeddings     *embedding.Set
	lease          *modelservice.Lease
	// drainTimeout bounds how long Shutdown waits for in-flight ingestion jobs
	// to drain before cancelling them. Sourced from
	// vector_store.ingestion_drain_timeout_seconds.
	drainTimeout time.Duration
	shutdownMu   sync.Mutex
	closed       bool
}

// defaultDrainTimeout is the fallback shutdown drain bound used when a runtime
// is constructed without a configured drain timeout, so Stop is never
// unbounded.
const defaultDrainTimeout = 25 * time.Second

// vectorStoreEmbeddingConfig is the part of cfg the vector store embeds with:
// the shared embedding consumer and what it resolves through, the
// deployment embeddings.default names included. Recipe classifier and
// safety bindings require their signal declarations and do not belong to
// this service's preparation scope.
func vectorStoreEmbeddingConfig(cfg *config.RouterConfig) *config.RouterConfig {
	embeddingConfig := &config.RouterConfig{VectorStore: cfg.VectorStore}
	embeddingConfig.ModelDeployments = cfg.ModelDeployments
	embeddingConfig.GlobalModelBindings = cfg.GlobalModelBindings
	embeddingConfig.EmbeddingDeployment = cfg.EmbeddingDeployment
	embeddingConfig.ModelAdmission = cfg.ModelAdmission
	return embeddingConfig
}

// NewVectorStoreRuntime builds the vector store. Its embeddings come from the
// model runtime processes of runtimes (nil: only an OpenAI-compatible endpoint
// can serve them); the vector store holds its own lease on them until Shutdown.
func NewVectorStoreRuntime(cfg *config.RouterConfig, runtimes *modelservice.Manager, pool *binding.Pool) (*VectorStoreRuntime, error) {
	return newVectorStoreRuntime(cfg, runtimes, pool, buildMetadataRegistries, vectorstore.NewBackend)
}

func newVectorStoreRuntime(
	cfg *config.RouterConfig, runtimes *modelservice.Manager, pool *binding.Pool,
	openRegistries func(*config.RouterConfig) (vectorstore.StoreRegistry, vectorstore.FileRegistry, vectorstore.VectorStoreFileRegistry, io.Closer, error),
	openBackend func(string, vectorstore.BackendConfigs) (vectorstore.VectorStoreBackend, error),
) (*VectorStoreRuntime, error) {
	if cfg == nil {
		return nil, fmt.Errorf("vector store runtime requires config")
	}
	if err := cfg.VectorStore.Validate(); err != nil {
		return nil, err
	}
	cfg.VectorStore.ApplyDefaults()
	success := false
	// Ingestion outlives individual request generations and owns independent
	// embedding references until all its workers have stopped.
	embeddingConfig := vectorStoreEmbeddingConfig(cfg)
	runtime := serving.New(nil, pool)
	var lease *modelservice.Lease
	if runtimes != nil {
		var err error
		if lease, err = runtimes.Acquire(embeddingConfig); err != nil {
			return nil, fmt.Errorf("acquire vector store embedding runtime: %w", err)
		}
		runtime = serving.New(lease, pool)
		defer func() {
			if !success {
				_ = lease.Close()
			}
		}()
	}
	prepared, err := modelruntime.PrepareOwnedGlobalServiceEmbeddings(context.Background(), embeddingConfig, runtime)
	if err != nil {
		return nil, fmt.Errorf("prepare vector store embedding: %w", err)
	}
	deployment, width := cfg.VectorStoreEmbedding()
	embedder, dimension, err := prepareVectorStoreEmbedding(prepared, deployment, width)
	if err != nil {
		_ = prepared.Close()
		return nil, err
	}
	defer func() {
		if !success {
			_ = prepared.Close()
		}
	}()
	identity, err := resolveVectorStoreEmbeddingIdentity(embedder, deployment, dimension)
	if err != nil {
		return nil, err
	}

	storeReg, fileReg, vsfReg, regCloser, err := openRegistries(cfg)
	if err != nil {
		return nil, fmt.Errorf("failed to create metadata registry: %w", err)
	}
	defer func() {
		if !success && regCloser != nil {
			_ = regCloser.Close()
		}
	}()
	emitMetadataStoreWarning(cfg)

	fileStore, err := vectorstore.NewFileStore(cfg.VectorStore.FileStorageDir, fileReg)
	if err != nil {
		return nil, fmt.Errorf("failed to create vector store file store: %w", err)
	}

	backend, err := openBackend(cfg.VectorStore.BackendType, buildVectorStoreBackendConfigs(cfg, dimension))
	if err != nil {
		return nil, fmt.Errorf("failed to create vector store backend: %w", err)
	}

	defer func() {
		if !success {
			_ = backend.Close()
		}
	}()
	manager := vectorstore.NewManager(backend, storeReg, dimension, cfg.VectorStore.BackendType, vectorstore.WithEmbeddingIdentity(identity.Fingerprint))

	loadCtx, loadCancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer loadCancel()
	if err := manager.LoadFromRegistry(loadCtx); err != nil {
		return nil, fmt.Errorf("initialize vector stores: %w", err)
	}
	if err := fileStore.LoadFromRegistry(loadCtx); err != nil {
		return nil, fmt.Errorf("initialize vector store files: %w", err)
	}

	pipeline := vectorstore.NewIngestionPipeline(backend, fileStore, manager, embedder, vectorstore.PipelineConfig{
		Registry:  vsfReg,
		Workers:   cfg.VectorStore.IngestionWorkers,
		QueueSize: 100,
	})
	if err := pipeline.LoadFromRegistry(loadCtx); err != nil {
		return nil, fmt.Errorf("initialize vector store attachments: %w", err)
	}
	pipeline.Start()
	success = true

	return &VectorStoreRuntime{
		FileStore:      fileStore,
		Backend:        backend,
		Manager:        manager,
		Pipeline:       pipeline,
		Embedder:       embedder,
		deployment:     deployment,
		dimension:      dimension,
		registryCloser: regCloser,
		embeddings:     prepared,
		lease:          lease,
		drainTimeout:   time.Duration(cfg.VectorStore.IngestionDrainTimeoutSeconds) * time.Second,
	}, nil
}

// Resolve output width before opening a backend or creating collection metadata.
// Request a full provider first so an unchecked option view cannot masquerade
// as support for a dimension that the model does not actually produce.
func prepareVectorStoreEmbedding(prepared *embedding.Set, deployment string, width int) (embedding.Provider, int, error) {
	provider, err := prepared.Get(deployment, 0, 0)
	if err != nil {
		return nil, 0, err
	}
	dimension, err := embedding.ResolveDimension(provider, width)
	if err != nil {
		return nil, 0, fmt.Errorf("vector store output dimension: %w", err)
	}
	return embedding.WithOptions(provider, embedding.Options{Dimension: dimension}), dimension, nil
}

func resolveVectorStoreEmbeddingIdentity(embedder embedding.Provider, deployment string, dimension int) (embedding.ContentIdentity, error) {
	identity, err := embedding.ResolveProviderIdentity(embedder, embedding.ConsumerSettings{
		ModelType: deployment, Dimension: dimension,
		InputPolicy: "vectorstore-chunk-content-and-query-v1",
	})
	if err != nil && !errors.Is(err, embedding.ErrIdentityUnsupported) {
		return embedding.ContentIdentity{}, fmt.Errorf("bind vector store embedding representation: %w", err)
	}
	return identity, nil
}

func buildMetadataRegistries(cfg *config.RouterConfig) (vectorstore.StoreRegistry, vectorstore.FileRegistry, vectorstore.VectorStoreFileRegistry, io.Closer, error) {
	switch cfg.VectorStore.MetadataStore {
	case "postgres":
		pgCfg := buildVectorStorePostgresConfig(cfg.VectorStore.MetadataPostgres)
		reg, err := vectorstore.NewPostgresMetadataRegistry(pgCfg)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		return reg, reg, reg, reg, nil
	default:
		reg := vectorstore.NewMemoryMetadataRegistry()
		return reg, reg, reg, nil, nil
	}
}

func buildVectorStorePostgresConfig(src *config.VectorStoreMetadataPostgresConfig) *postgres.Config {
	return &postgres.Config{
		Host:            src.Host,
		Port:            src.Port,
		Database:        src.Database,
		User:            src.User,
		Password:        src.Password,
		SSLMode:         src.SSLMode,
		MaxOpenConns:    src.MaxOpenConns,
		MaxIdleConns:    src.MaxIdleConns,
		ConnMaxLifetime: src.ConnMaxLifetime,
		TableName:       src.TableName,
	}
}

func emitMetadataStoreWarning(cfg *config.RouterConfig) {
	if cfg.VectorStore.MetadataStore != "memory" {
		return
	}
	bt := cfg.VectorStore.BackendType
	if bt == "milvus" || bt == "valkey" || bt == "qdrant" {
		logging.Warnf(
			"vector_store.metadata_store is 'memory' but backend_type is '%s'; "+
				"store metadata will be lost on restart — set metadata_store to 'postgres' for durability",
			bt,
		)
	}
}

func (r *VectorStoreRuntime) Shutdown() error {
	return r.ShutdownContext(context.Background())
}

func (r *VectorStoreRuntime) ShutdownContext(ctx context.Context) error {
	if r == nil {
		return nil
	}
	r.shutdownMu.Lock()
	defer r.shutdownMu.Unlock()
	if r.closed {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if r.Pipeline != nil {
		// Fall back to a bounded default if drainTimeout was not configured
		// (e.g. a hand-constructed runtime), so Stop is never unbounded.
		drain := r.drainTimeout
		if drain <= 0 {
			drain = defaultDrainTimeout
		}
		stopCtx, cancel := context.WithTimeout(ctx, drain)
		defer cancel()
		if err := r.Pipeline.Stop(stopCtx); err != nil {
			logging.Warnf("Ingestion pipeline did not drain within %s: %v", drain, err)
			// Workers may still be inside backend or registry calls after a bounded
			// timeout. Closing their dependencies here would create a use-after-close
			// race, so leave ownership with the still-stopping pipeline and report the
			// shutdown failure to the caller.
			return fmt.Errorf("stop vector store ingestion pipeline: %w", err)
		}
	}
	r.closed = true
	var closeErr error
	if r.embeddings != nil {
		closeErr = errors.Join(closeErr, r.embeddings.Close())
	}
	closeErr = errors.Join(closeErr, r.lease.Close())
	if r.registryCloser != nil {
		if err := r.registryCloser.Close(); err != nil {
			logging.Warnf("Failed to close metadata registry: %v", err)
			closeErr = errors.Join(closeErr, fmt.Errorf("close metadata registry: %w", err))
		}
	}
	if r.Backend != nil {
		if err := r.Backend.Close(); err != nil {
			closeErr = errors.Join(closeErr, fmt.Errorf("close vector store backend: %w", err))
		}
	}
	return closeErr
}

func (r *VectorStoreRuntime) LogInitialized(component string, cfg *config.RouterConfig) {
	if r == nil || cfg == nil {
		return
	}
	logging.ComponentEvent(component, "vector_store_initialized", map[string]interface{}{
		"backend":   cfg.VectorStore.BackendType,
		"embedding": r.deployment,
		"dim":       r.dimension,
		"workers":   cfg.VectorStore.IngestionWorkers,
	})
}

func buildVectorStoreBackendConfigs(cfg *config.RouterConfig, dimension int) vectorstore.BackendConfigs {
	switch cfg.VectorStore.BackendType {
	case "memory":
		maxEntries := 100000
		if cfg.VectorStore.Memory != nil && cfg.VectorStore.Memory.MaxEntriesPerStore > 0 {
			maxEntries = cfg.VectorStore.Memory.MaxEntriesPerStore
		}
		return vectorstore.BackendConfigs{
			Memory: vectorstore.MemoryBackendConfig{MaxEntriesPerStore: maxEntries},
		}
	case "milvus":
		return vectorstore.BackendConfigs{
			Milvus: vectorstore.MilvusBackendConfig{
				Address: fmt.Sprintf("%s:%d", cfg.VectorStore.Milvus.Connection.Host, cfg.VectorStore.Milvus.Connection.Port),
			},
		}
	case "llama_stack":
		lsCfg := cfg.VectorStore.LlamaStack
		return vectorstore.BackendConfigs{
			LlamaStack: vectorstore.LlamaStackBackendConfig{
				Endpoint:              lsCfg.Endpoint,
				AuthToken:             lsCfg.AuthToken,
				EmbeddingModel:        lsCfg.EmbeddingModel,
				EmbeddingDimension:    dimension,
				RequestTimeoutSeconds: lsCfg.RequestTimeoutSeconds,
				SearchType:            lsCfg.SearchType,
			},
		}
	case "valkey":
		vCfg := cfg.VectorStore.Valkey
		return vectorstore.BackendConfigs{
			Valkey: vectorstore.ValkeyBackendConfig{
				Host:             vCfg.Host,
				Port:             vCfg.Port,
				Password:         vCfg.Password,
				Database:         vCfg.Database,
				CollectionPrefix: vCfg.CollectionPrefix,
				MetricType:       vCfg.MetricType,
				IndexM:           vCfg.IndexM,
				IndexEf:          vCfg.IndexEfConstruction,
				ConnectTimeout:   vCfg.ConnectTimeout,
			},
		}
	case "qdrant":
		qCfg := cfg.VectorStore.Qdrant
		return vectorstore.BackendConfigs{
			Qdrant: vectorstore.QdrantBackendConfig{
				Host:             qCfg.Host,
				Port:             qCfg.Port,
				APIKey:           qCfg.APIKey,
				UseTLS:           qCfg.UseTLS,
				CollectionPrefix: qCfg.CollectionPrefix,
				ConnectTimeout:   qCfg.ConnectTimeout,
			},
		}
	default:
		return vectorstore.BackendConfigs{}
	}
}
