package routerruntime

import (
	"crypto/rand"
	"sync"
	"sync/atomic"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/memory"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pluginruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
)

// MemoryUnavailableReason identifies why the memory store cannot currently serve traffic.
type MemoryUnavailableReason string

const (
	MemoryReasonStarting           MemoryUnavailableReason = "starting"
	MemoryReasonDisabledByConfig   MemoryUnavailableReason = "disabled_by_config"
	MemoryReasonBackendUnavailable MemoryUnavailableReason = "backend_unavailable"
)

// MemoryStatus records the operational status and diagnosis of the memory store.
type MemoryStatus struct {
	Reason  MemoryUnavailableReason
	Backend string
}

// Registry is the narrow runtime-owned dependency seam shared by startup,
// reload, extproc, and the API server.
type Registry struct {
	modelPool              *binding.Pool
	configPublicationMu    sync.Mutex
	parsedConfig           parsedConfigSlot
	mu                     sync.RWMutex
	config                 *config.RouterConfig
	classificationService  *services.ClassificationService
	acquireGeneration      AcquireClassification
	memoryStore            memory.Store
	memoryStatus           MemoryStatus
	vectorStore            *VectorStoreRuntime
	modelSelector          *selection.Registry
	learningRuntime        LearningRuntime
	replayRuntime          ReplayRuntime
	responseCache          *cache.ResponseCacheService
	contextCompression     *contextcompression.Service
	compressionRecovery    contextcompression.RecoveryStore
	plugins                pluginruntime.Capabilities
	nativeRouter           systemone.Router
	responseStoreReady     func() bool
	responseStoreSeen      atomic.Bool
	configActivation       ConfigActivation
	configRejection        *ConfigActivation
	configSnapshot         *configsnapshot.Snapshot
	activeClientAuth       func() *clientauth.Policy
	configLifecycle        *configsnapshot.Manager
	configAttemptListeners []func(configsnapshot.Attempt)
	instanceID             string
	startupStatus          *localStartupSnapshot
	configListeners        []func(*config.RouterConfig)
}

// RouterRuntimeSnapshot is the router-owned management surface published as
// one generation. Keeping these dependencies in one atomic snapshot prevents
// API handlers from observing a new config with an old cache or learning
// runtime during hot reload.
// AcquireClassification registers a reference on the runtime generation that
// owns ClassificationService, so retirement waits for that reference to be
// released. It reports false once that generation is retired.
type AcquireClassification func() (release func(), ok bool)

type RouterRuntimeSnapshot struct {
	Config *config.RouterConfig
	// ConfigSnapshot is the configuration snapshot Config was compiled into.
	ConfigSnapshot *configsnapshot.Snapshot
	// ActiveClientAuth reads the serving owner's current policy, which can
	// advance before this management snapshot is published during a reload.
	ActiveClientAuth      func() *clientauth.Policy
	ClassificationService *services.ClassificationService
	AcquireClassification AcquireClassification
	MemoryStore           memory.Store
	MemoryStatus          MemoryStatus
	ModelSelector         *selection.Registry
	LearningRuntime       LearningRuntime
	ReplayRuntime         ReplayRuntime
	ResponseCache         *cache.ResponseCacheService
	ContextCompression    *contextcompression.Service
	CompressionRecovery   contextcompression.RecoveryStore
	Plugins               pluginruntime.Capabilities
	NativeRouter          systemone.Router
	// ResponseStoreReady reports whether the Responses API store has connected;
	// nil when the generation serves no Redis-backed store.
	ResponseStoreReady func() bool
}

func (r *Registry) ContextCompression() (
	*contextcompression.Service,
	contextcompression.RecoveryStore,
) {
	if r == nil {
		return nil, nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.contextCompression, r.compressionRecovery
}

func (r *Registry) AcquireContextCompression() (
	*contextcompression.Service,
	contextcompression.RecoveryStore,
	func(),
) {
	if r == nil {
		return nil, nil, func() {}
	}
	r.mu.RLock()
	release, acquired := acquireRuntimeLease(r.learningRuntime)
	if !acquired && r.learningRuntime != nil {
		r.mu.RUnlock()
		return nil, nil, func() {}
	}
	service, recovery := r.contextCompression, r.compressionRecovery
	r.mu.RUnlock()
	return service, recovery, release
}

func (r *Registry) SetContextCompression(
	service *contextcompression.Service,
	recovery contextcompression.RecoveryStore,
) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.contextCompression = service
	r.compressionRecovery = recovery
	r.mu.Unlock()
}

func (r *Registry) ResponseCache() *cache.ResponseCacheService {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.responseCache
}

func (r *Registry) AcquireResponseCache() (*cache.ResponseCacheService, func()) {
	if r == nil {
		return nil, func() {}
	}
	r.mu.RLock()
	release, acquired := acquireRuntimeLease(r.learningRuntime)
	if !acquired && r.learningRuntime != nil {
		r.mu.RUnlock()
		return nil, func() {}
	}
	service := r.responseCache
	r.mu.RUnlock()
	return service, release
}

// LearningRuntime is the narrow API-server seam for Router Learning state.
// The implementation lives with the router runtime; the API server only needs
// to forward typed outcomes and read typed experience without depending on
// extproc internals.
type LearningRuntime interface {
	OutcomeRuntime
	ExperienceRuntime
}

func NewRegistry(cfg *config.RouterConfig) *Registry {
	r := &Registry{config: cfg, modelPool: binding.NewPool(), instanceID: rand.Text()}
	r.memoryStatus = defaultInitialMemoryStatus(cfg)
	return r
}

func defaultInitialMemoryStatus(cfg *config.RouterConfig) MemoryStatus {
	if cfg == nil {
		return MemoryStatus{Reason: MemoryReasonStarting}
	}
	backend := cfg.Memory.Backend
	if backend == "" {
		backend = "milvus"
	}
	if !isMemoryConfigEnabled(cfg) {
		return MemoryStatus{Reason: MemoryReasonDisabledByConfig, Backend: backend}
	}
	return MemoryStatus{Reason: MemoryReasonStarting, Backend: backend}
}

func isMemoryConfigEnabled(cfg *config.RouterConfig) bool {
	return cfg.UsesMemory()
}

func (r *Registry) CurrentConfig() *config.RouterConfig {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.config
}

func (r *Registry) UpdateConfig(cfg *config.RouterConfig) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.config = cfg
	r.mu.Unlock()
	r.notifyConfig(cfg)
}

// OnConfigPublished registers a listener that runs after every config
// publication (startup, reload, refresh) with the published config.
func (r *Registry) OnConfigPublished(listener func(*config.RouterConfig)) {
	if r == nil || listener == nil {
		return
	}
	r.mu.Lock()
	r.configListeners = append(r.configListeners, listener)
	r.mu.Unlock()
}

func (r *Registry) notifyConfig(cfg *config.RouterConfig) {
	if cfg == nil {
		return
	}
	r.mu.RLock()
	listeners := append([]func(*config.RouterConfig){}, r.configListeners...)
	r.mu.RUnlock()
	for _, listener := range listeners {
		listener(cfg)
	}
}

func (r *Registry) ClassificationService() *services.ClassificationService {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.classificationService
}

// AcquireClassificationRuntime returns one generation's config and
// classification service and keeps that generation alive until release runs.
func (r *Registry) AcquireClassificationRuntime() (
	*config.RouterConfig,
	*services.ClassificationService,
	func(),
	bool,
) {
	if r == nil {
		return nil, nil, nil, false
	}
	r.mu.RLock()
	cfg := r.config
	service := r.classificationService
	if service == nil {
		r.mu.RUnlock()
		return nil, nil, nil, false
	}
	acquire := r.acquireGeneration
	if acquire == nil {
		r.mu.RUnlock()
		return cfg, service, func() {}, true
	}
	release, ok := acquire()
	r.mu.RUnlock()
	if !ok {
		return nil, nil, nil, false
	}
	return cfg, service, release, true
}

// AcquireClassificationService returns the live classification service together
// with a release function that must be called when the caller is done with it.
// Holding the reference keeps the owning runtime generation from closing the
// service mid-call. It reports false when no live service is available.
func (r *Registry) AcquireClassificationService() (*services.ClassificationService, func(), bool) {
	_, service, release, ok := r.AcquireClassificationRuntime()
	return service, release, ok
}

func (r *Registry) SetClassificationService(service *services.ClassificationService) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.classificationService = service
	r.mu.Unlock()
}

func (r *Registry) MemoryStore() memory.Store {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.memoryStore
}

// AcquireMemoryStore returns one generation's memory store and keeps that
// generation alive until release runs.
func (r *Registry) AcquireMemoryStore() (memory.Store, func(), bool) {
	if r == nil {
		return nil, nil, false
	}
	r.mu.RLock()
	store := r.memoryStore
	if store == nil {
		r.mu.RUnlock()
		return nil, nil, false
	}
	acquire := r.acquireGeneration
	if acquire == nil {
		r.mu.RUnlock()
		return store, func() {}, true
	}
	release, ok := acquire()
	r.mu.RUnlock()
	if !ok {
		return nil, nil, false
	}
	return store, release, true
}

func (r *Registry) SetMemoryStore(store memory.Store) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.memoryStore = store
	if store != nil {
		r.memoryStatus = MemoryStatus{}
	}
	r.mu.Unlock()
}

func (r *Registry) MemoryStatus() MemoryStatus {
	if r == nil {
		return MemoryStatus{Reason: MemoryReasonStarting}
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	if r.memoryStatus.Reason == "" {
		if r.memoryStore != nil {
			return MemoryStatus{}
		}
		return MemoryStatus{Reason: MemoryReasonStarting}
	}
	return r.memoryStatus
}

func (r *Registry) SetMemoryStatus(status MemoryStatus) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.memoryStatus = status
	r.mu.Unlock()
}

func (r *Registry) VectorStoreRuntime() *VectorStoreRuntime {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.vectorStore
}

func (r *Registry) SetVectorStoreRuntime(runtime *VectorStoreRuntime) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.vectorStore = runtime
	r.mu.Unlock()
}

func (r *Registry) ModelSelector() *selection.Registry {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.modelSelector
}

func (r *Registry) SetModelSelector(registry *selection.Registry) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.modelSelector = registry
	r.mu.Unlock()
}

func (r *Registry) LearningRuntime() LearningRuntime {
	if r == nil {
		return nil
	}
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.learningRuntime
}

// AcquireReplayRuntime returns the currently published replay runtime and a
// release function that keeps its router generation alive for the duration of
// one authenticated management request.
func (r *Registry) AcquireReplayRuntime() (ReplayRuntime, func()) {
	if r == nil {
		return nil, func() {}
	}
	r.mu.RLock()
	runtime := r.replayRuntime
	if runtime == nil {
		r.mu.RUnlock()
		return nil, func() {}
	}
	release, acquired := acquireRuntimeLease(runtime)
	r.mu.RUnlock()
	if !acquired {
		return nil, func() {}
	}
	return runtime, release
}

func (r *Registry) SetReplayRuntime(runtime ReplayRuntime) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.replayRuntime = runtime
	r.mu.Unlock()
}

// AcquireLearningRuntime returns the currently published learning runtime and
// a release function that keeps its router generation alive for the duration
// of a management request. Legacy test/runtime implementations that do not
// own closeable resources retain the previous no-op lease behavior.
func (r *Registry) AcquireLearningRuntime() (LearningRuntime, func()) {
	if r == nil {
		return nil, func() {}
	}
	r.mu.RLock()
	runtime := r.learningRuntime
	if runtime == nil {
		r.mu.RUnlock()
		return nil, func() {}
	}
	release, acquired := acquireRuntimeLease(runtime)
	r.mu.RUnlock()
	if !acquired {
		return nil, func() {}
	}
	return runtime, release
}

func acquireRuntimeLease(runtime interface{}) (func(), bool) {
	if runtime == nil {
		return func() {}, true
	}
	if leased, ok := runtime.(interface {
		AcquireLease() (func(), bool)
	}); ok {
		return leased.AcquireLease()
	}
	return func() {}, true
}

func (r *Registry) SetLearningRuntime(runtime LearningRuntime) {
	if r == nil {
		return
	}
	r.mu.Lock()
	r.learningRuntime = runtime
	r.mu.Unlock()
}

func (r *Registry) PublishRouterRuntime(
	cfg *config.RouterConfig,
	classificationService *services.ClassificationService,
	memoryStore memory.Store,
) {
	if r == nil {
		return
	}
	r.mu.Lock()
	if cfg != nil {
		r.config = cfg
	}
	r.classificationService = classificationService
	r.memoryStore = memoryStore
	r.acquireGeneration = nil
	r.mu.Unlock()
	r.notifyConfig(cfg)
}

func (r *Registry) PublishRouterRuntimeSnapshot(snapshot RouterRuntimeSnapshot) {
	if r == nil {
		return
	}
	r.mu.Lock()
	if snapshot.Config != nil {
		r.config = snapshot.Config
	}
	r.configSnapshot = snapshot.ConfigSnapshot
	r.activeClientAuth = snapshot.ActiveClientAuth
	r.classificationService = snapshot.ClassificationService
	r.acquireGeneration = snapshot.AcquireClassification
	r.memoryStore = snapshot.MemoryStore
	r.memoryStatus = snapshot.MemoryStatus
	r.modelSelector = snapshot.ModelSelector
	r.learningRuntime = snapshot.LearningRuntime
	r.replayRuntime = snapshot.ReplayRuntime
	r.responseCache = snapshot.ResponseCache
	r.contextCompression = snapshot.ContextCompression
	r.compressionRecovery = snapshot.CompressionRecovery
	r.plugins = snapshot.Plugins
	r.nativeRouter = snapshot.NativeRouter
	r.responseStoreReady = snapshot.ResponseStoreReady
	r.mu.Unlock()
	r.notifyConfig(snapshot.Config)
}

// ResponseStoreReady reports whether the Responses API store lets the Router
// take traffic. A starting Router waits until its store has answered, so a
// rollout with a wrong address stops. After that it stays ready: a reload opens
// the store again, and a store that is away then would take every Router out of
// service at once, while most requests need no store. A generation without such
// a store is always ready.
func (r *Registry) ResponseStoreReady() bool {
	if r == nil || r.responseStoreSeen.Load() {
		return true
	}
	r.mu.RLock()
	ready := r.responseStoreReady
	r.mu.RUnlock()
	if ready != nil && !ready() {
		return false
	}
	r.responseStoreSeen.Store(true)
	return true
}

func (r *Registry) RefreshRuntimeConfig(newCfg *config.RouterConfig) {
	if r == nil {
		return
	}
	if service := r.ClassificationService(); service != nil {
		if err := service.TryRefreshRuntimeConfig(newCfg); err != nil {
			logging.Errorf(
				"Runtime config refresh rejected; retaining previous registry snapshot: %v",
				err,
			)
			return
		}
	}
	r.UpdateConfig(newCfg)
}

// ModelPool shares immutable resources between service-owned consumers and
// router generations. References, rather than the registry, own their close.
func (r *Registry) ModelPool() *binding.Pool {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.modelPool == nil {
		r.modelPool = binding.NewPool()
	}
	return r.modelPool
}
