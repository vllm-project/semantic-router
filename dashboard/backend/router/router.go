package router

import (
	"context"
	"errors"
	"log"
	"net/http"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/basepath"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	"github.com/vllm-project/semantic-router/dashboard/backend/configprojection"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
	"github.com/vllm-project/semantic-router/dashboard/backend/mcp"
	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
	"github.com/vllm-project/semantic-router/dashboard/backend/statusstore"
	"github.com/vllm-project/semantic-router/dashboard/backend/workflowstore"
)

// configViewWarmInterval is how often the config file is checked for a new
// revision whose views to build ahead of the first request.
const configViewWarmInterval = 15 * time.Second

// Server bundles the dashboard mux with lifecycle hooks for durable stores.
type Server struct {
	Handler       http.Handler
	Close         func() error
	routePolicies *auth.PolicyMux
	mcpManager    *mcp.Manager
}

// Setup configures all routes and returns the dashboard server bundle.
//
// setupResolver is built by main, not here, so that the process has exactly one
// resolver and one cache over the config file.
func Setup(cfg *config.Config, setupResolver *setupmode.Resolver) *Server {
	mux := auth.NewPolicyMux()

	// The bootstrap gate consults the resolver on every unauthenticated
	// can-register / register call, so it must be wired before any request
	// arrives. Wiring it later compiles but panics at request time.
	authSvc := setupAuthRoutes(mux, cfg, setupResolver)

	wf, err := workflowstore.Open(cfg.WorkflowDBPath)
	if err != nil {
		log.Fatalf("workflow store: %v", err)
	}

	var cp *configprojection.Store
	if opened, openErr := configprojection.Open(cfg.ConfigProjectionDBPath); openErr != nil {
		log.Printf(
			"Warning: config projection store unavailable at %s: %v; deploy/update projection refresh and projection APIs will be degraded",
			cfg.ConfigProjectionDBPath,
			openErr,
		)
	} else {
		cp = opened
		handlers.SetConfigProjectionStore(cp)
	}

	registerRouteFunc(mux, auth.ProtectedRoute("/api/workflows/health", auth.PermConfigRead, auth.SensitivityOperational, auth.ResourceOwnerWorkflow, http.MethodGet), handlers.WorkflowHealthHandler(wf))
	log.Printf("Workflow health API registered: /api/workflows/health")

	recipeStore := newDashboardRecipeStore(cfg)
	handlers.ConfigureRouterVerdict(cfg.RouterAPIURL, recipeStore)
	statusHistory, err := statusstore.Open(cfg.StatusDBPath)
	if err != nil {
		log.Printf("Warning: status history is unavailable: %v", err)
		statusHistory = nil
	}
	statusMonitor := handlers.NewStatusMonitor(cfg.RouterAPIURL, cfg.EnvoyURL, cfg.ConfigDir, stackState(cfg, setupResolver), statusHistory, recipeStore)
	statusMonitor.Start()
	warmCtx, stopWarming := context.WithCancel(context.Background())
	go handlers.WarmConfigViews(warmCtx, cfg.AbsConfigPath, configViewWarmInterval, cfg.ReadonlyMode)

	var clientNetworks handlers.ClientNetworkResolver
	if authSvc != nil {
		clientNetworks = authSvc
	}
	registerCoreRoutes(mux, cfg, setupResolver, coreRouteOptions{
		recipeStore:              recipeStore,
		modelVerificationAuditor: authSvc,
		statusHandler:            statusMonitor.Handler(),
		clientNetworks:           clientNetworks,
	})
	registerSRBenchRoutes(mux, cfg)
	rsiHandler := registerRSIRoutes(mux, cfg)
	mcpManager := SetupMCP(mux, cfg, wf)
	setupTrainingRoutes(mux, cfg, wf)
	registerProxyRoutes(mux, cfg, authSvc, setupResolver, recipeStore)
	capabilityProber := handlers.NewCapabilityProber(cfg, statusMonitor)
	capabilityProber.Start()
	registerCapabilityRoutes(mux, cfg, setupResolver, capabilityProber)
	registerOpenAPIRoute(mux, mux)

	// Static frontend must be registered last.
	mux.HandleFallback("/", handlers.StaticFileServer(cfg.StaticDir))
	mux.Seal()
	handler := handlers.TrainingErrorEnvelope(wrapWithAuth(mux, authSvc, mux))
	if cfg.ReadonlyMode {
		handler = readonlyGuard(handler, mux)
	}
	return &Server{
		Handler:       compressResponses(basepath.Mount(cfg.BasePath, handler)),
		routePolicies: mux,
		mcpManager:    mcpManager,
		Close: func() error {
			stopWarming()
			if mcpManager != nil {
				mcpManager.Close()
			}
			var projectionClose error
			if cp != nil {
				projectionClose = cp.Close()
			}
			return errors.Join(statusMonitor.Close(), capabilityProber.Close(), rsiHandler.Close(), statusHistory.Close(), projectionClose, wf.Close())
		},
	}
}
