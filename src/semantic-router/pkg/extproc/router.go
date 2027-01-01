package extproc

import (
	"encoding/json"
	"errors"
	"sync"
	"sync/atomic"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/embedding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/kvtransfer"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/maskingregistry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/memory"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/retention"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/graph"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/lookuptable"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
	httputil "github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/http"
)

// OpenAIRouter is an Envoy ExtProc server that routes OpenAI API requests.
type OpenAIRouter struct {
	runtimeMetrics runtimemetrics.Registry
	// KVHandoff is an optional trusted deployment adapter; nil disables transfer.
	KVHandoff KVHandoffPlanner
	// RetentionAdapters is a trusted, immutable deployment table. Nil disables
	// all backend retention operations. Only exact post-selection targets match.
	RetentionAdapters map[RetentionTarget]retention.Binding

	nativeExecutors map[string]*systemone.Executor
	// maskingIdentities are the opened masking identity namespaces by name.
	maskingIdentities map[string]*maskingregistry.Identity
	// signals is the signal runtime this router extracts signals with; a
	// later generation can share it.
	signals *signalRuntime
	// decisionDecider answers decision selectors; nil uses the process-wide model runtime manager.
	decisionDecider modelservice.Decider
	// systemOneDecider answers decision selectors on systemone deployments.
	systemOneDecider modelservice.Remote
	// tokenizers loads the tokenizers that count prompts for the context
	// window check; nil uses the process-wide registry.
	tokenizers           *tokencount.Registry
	decisionCards        map[string]modelservice.ModelCard
	Embeddings           *embedding.Set
	serviceEmbeddings    *embedding.Set
	cacheEmbeddings      *embedding.Set
	Config               *config.RouterConfig
	CategoryDescriptions []string
	Classifier           *classification.Classifier
	// RecipeClassifiers selects the isolated classifier graph for each routing
	// request. Classifier is the default-recipe accessor.
	RecipeClassifiers      *classification.RecipeClassifiers
	ClassificationService  *services.ClassificationService
	Cache                  cache.CacheBackend
	ResponseCache          *cache.ResponseCacheService
	responseCacheMu        sync.Mutex
	kvAddressRegistryStore kvtransfer.AddressRegistry
	kvAddressRegistryMu    sync.Mutex
	ContextCompression     *contextcompression.Service
	CompressionRecovery    contextcompression.RecoveryStore
	contextCompressionMu   sync.Mutex
	// toolCatalogs are the catalogs the tools plugin's add mode chooses from,
	// by tools_db_path, read when the generation was built.
	toolCatalogs      map[string]*toolCatalog
	ResponseAPIFilter *ResponseAPIFilter
	ReplayRecorder    *routerreplay.Recorder
	ReplayStoreShared bool
	// ShadowDispatcher runs bounded, fail-open shadow model calls after the
	// primary dispatch is finalized. nil disables router_replay shadows.
	ShadowDispatcher *shadowDispatcher
	// ModelSelector is the registry of advanced model selection algorithms
	// initialized from config.IntelligentRouting.ModelSelection.
	ModelSelector *selection.Registry
	// RecipeModelSelectors keeps mutable algorithm state (Elo, RL, ML adapters,
	// and similar selectors) isolated even when recipes reuse decision names.
	RecipeModelSelectors map[config.RecipeName]*selection.Registry
	LookupTable          lookuptable.LookupTable
	ReplayRecorders      map[string]*routerreplay.Recorder
	MemoryStore          memory.Store
	MemoryStatus         routerruntime.MemoryStatus
	MemoryExtractor      *memory.MemoryExtractor
	ProtocolCodecs       *protocolcodec.Registry
	// toolEvents are the tool calls harness plugins report, which the run
	// view joins to its tool calls; nil while replay records nothing.
	toolEvents *store.ToolEventStore
	// hopCaller, when set, sends Looper hops instead of the configuration
	// snapshot's upstream set.
	hopCaller graph.Caller

	memoryPersistence *memory.PersistenceRunner

	// CredentialResolver resolves per-user LLM API keys from multiple sources
	// (ext_authz injected headers -> static config fallback).
	CredentialResolver *authz.CredentialResolver

	// RateLimiter enforces per-user/model rate limits from multiple sources
	// (Envoy RLS -> local limiter).
	RateLimiter *ratelimit.RateLimitResolver

	// RuntimeRegistry exposes runtime-owned services without forcing request-time
	// paths back through package-global API-server state.
	RuntimeRegistry *routerruntime.Registry

	// FallbackOrchestrator manages bounded execution and fallback across model candidates.
	FallbackOrchestrator        *fallback.Orchestrator
	RecipeFallbackOrchestrators map[config.RecipeName]*fallback.Orchestrator
	fallbackCaller              fallbackTransportCaller

	// replayAggregates keeps this generation's recent answers to the replay
	// aggregate, which scans the whole history, replayRuns its last scan of
	// each window the runs list reads, replayRunTrees its last read of each
	// session's run tree, and routingMemory its last scan of each window the
	// routing-memory API reads.
	replayAggregates replayReadCache[routerReplayAggregateResponse]
	replayRuns       replayWindowScans[replayRunList]
	replayRunTrees   replayWindowScans[routerreplay.RunResponse]
	routingMemory    replayWindowScans[routingMemoryScan]

	routerLearningMu      sync.Mutex
	routerLearningRuntime *routerLearningRuntime
	generation            *routerGeneration
	// fileClientAuth serves NewOpenAIRouter, which has no configuration snapshot.
	fileClientAuth *clientauth.Policy
	// configVersion is the version of the configuration snapshot this router
	// serves, 0 when it serves without the lifecycle.
	configVersion atomic.Uint64
	// configTag is the operator-chosen tag (top-level tag) of the
	// document that snapshot was compiled from, "" when it sets none.
	configTag atomic.Value
	// extensions holds the decoded payloads of extension plugins by their
	// configuration, so a generation decodes each one once.
	extensions              sync.Map
	lookupTableCancel       func()
	routerSessionStateStore *sessiontelemetry.RouterSessionStateStoreSlot

	// WorkflowStateService owns the shared workflow tool-state store so that
	// pause/resume works across independent HTTP requests without leaking
	// backend connections. Closed with the rest of the generation resources.
	WorkflowStateService *looper.WorkflowStateService

	resources *resourceScope
}

func (r *OpenAIRouter) Close() error {
	if r == nil {
		return nil
	}
	return r.resources.close()
}

func closeReplayRecorders(
	replayRecorder *routerreplay.Recorder,
	replayRecorders map[string]*routerreplay.Recorder,
	replayStoreShared bool,
) error {
	if replayStoreShared {
		if replayRecorder == nil {
			return nil
		}
		return replayRecorder.Close()
	}

	seen := make(map[*routerreplay.Recorder]struct{}, len(replayRecorders)+1)
	var errs []error
	for _, recorder := range replayRecorders {
		if recorder == nil {
			continue
		}
		if _, duplicate := seen[recorder]; duplicate {
			continue
		}
		seen[recorder] = struct{}{}
		if err := recorder.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if replayRecorder != nil {
		if _, duplicate := seen[replayRecorder]; !duplicate {
			errs = append(errs, replayRecorder.Close())
		}
	}
	return errors.Join(errs...)
}

// Ensure OpenAIRouter implements the ext_proc calls.
var _ ext_proc.ExternalProcessorServer = (*OpenAIRouter)(nil)

const routerReplayAPIBasePath = "/api/v1/observability/replays"

// createJSONResponseWithBody creates a direct response with pre-marshaled JSON
// body. When responsePath is non-empty, the v0.4 keystone headers
// (x-vsr-schema-version + x-vsr-response-path) are emitted for that path; pass
// "" for unrouted replies such as model discovery. See issue #2203.
func (r *OpenAIRouter) createJSONResponseWithBody(statusCode int, jsonBody []byte, responsePath string) *ext_proc.ProcessingResponse {
	setHeaders := []*core.HeaderValueOption{
		{
			Header: &core.HeaderValue{
				Key:      "content-type",
				RawValue: []byte("application/json"),
			},
		},
	}
	if responsePath != "" {
		setHeaders = append(setHeaders, httputil.KeystoneHeaderOptions(responsePath)...)
	}

	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_ImmediateResponse{
			ImmediateResponse: &ext_proc.ImmediateResponse{
				Status: &typev3.HttpStatus{
					Code: statusCodeToImmediateResponseCode(statusCode),
				},
				Headers: &ext_proc.HeaderMutation{
					SetHeaders: setHeaders,
				},
				Body: jsonBody,
			},
		},
	}
}

// createJSONResponse creates a direct response with JSON content.
func (r *OpenAIRouter) createJSONResponse(statusCode int, data interface{}) *ext_proc.ProcessingResponse {
	jsonData, err := json.Marshal(data)
	if err != nil {
		logging.Errorf("Failed to marshal JSON response: %v", err)
		return r.createErrorResponse(500, "Internal server error")
	}

	// Local JSON replies such as model discovery carry no response-path.
	return r.createJSONResponseWithBody(statusCode, jsonData, "")
}

// createErrorResponse creates a direct error response.
func (r *OpenAIRouter) createErrorResponse(statusCode int, message string) *ext_proc.ProcessingResponse {
	return r.createErrorResponseOnPath(statusCode, message, headers.ResponsePathError)
}

// createErrorResponseOnPath creates a direct error response that names
// responsePath, such as a guard's refusal on the blocked path.
func (r *OpenAIRouter) createErrorResponseOnPath(statusCode int, message, responsePath string) *ext_proc.ProcessingResponse {
	statusCode = errorResponseStatusCode(statusCode)
	errorType := "invalid_request_error"
	if statusCode >= 500 {
		errorType = "api_error"
	}
	errorResp := map[string]interface{}{
		"error": map[string]interface{}{
			"message": message,
			"type":    errorType,
			"code":    statusCode,
		},
	}

	jsonData, err := json.Marshal(errorResp)
	if err != nil {
		logging.Errorf("Failed to marshal error response: %v", err)
		jsonData = []byte(`{"error":{"message":"Internal server error","type":"internal_error","code":500}}`)
		statusCode = 500
	}

	return r.createJSONResponseWithBody(statusCode, jsonData, responsePath)
}

// shouldClearRouteCache checks if route cache should be cleared.
func (r *OpenAIRouter) shouldClearRouteCache() bool {
	return r.Config.ClearRouteCache
}

func (r *OpenAIRouter) fallbackOrchestratorForContext(ctx *RequestContext) *fallback.Orchestrator {
	if r == nil {
		return nil
	}
	orch := r.FallbackOrchestrator
	if ctx != nil && ctx.Routing.RecipeName() != "" && r.RecipeFallbackOrchestrators != nil {
		if recipe, ok := r.RecipeFallbackOrchestrators[ctx.Routing.RecipeName()]; ok && recipe != nil {
			orch = recipe
		}
	}
	return orch.For(fallbackOverrides(ctx)...)
}

// fallbackOverrides are the layers a request sets over its recipe's fallback
// policy, the least specific first: the matched decision's, then, for a
// request-graph hop, its step's.
func fallbackOverrides(ctx *RequestContext) []*fallback.FallbackOverride {
	if ctx == nil {
		return nil
	}
	var overrides []*fallback.FallbackOverride
	if ctx.VSRSelectedDecision != nil {
		overrides = append(overrides, ctx.VSRSelectedDecision.Fallback)
	}
	if ctx.Hop != nil {
		overrides = append(overrides, ctx.Hop.Fallback)
	}
	return overrides
}
