package router

import (
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/config"
	"github.com/vllm-project/semantic-router/dashboard/backend/handlers"
)

func registerRSIRoutes(mux routeRegistrar, cfg *config.Config) *handlers.RSIHandler {
	h := handlers.NewRSIHandler(handlers.RSIOptions{
		ConfigPath:   cfg.AbsConfigPath,
		RouterAPIURL: cfg.RouterAPIURL,
		RoutingURL:   cfg.RoutingURL,
		PythonBin:    cfg.PythonPath,
		Readonly:     cfg.ReadonlyMode || !cfg.RuntimeConfigWritable,
	})

	registerRouteFunc(
		mux,
		auth.ProtectedRoute("/api/rsi/status", auth.PermConfigRead, auth.SensitivityOperational, auth.ResourceOwnerConfig, http.MethodGet),
		h.StatusHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/intent", auth.PermConfigWrite, "rsi.intent.update", auth.SensitivityOperational, auth.ResourceOwnerConfig, 1<<20, http.MethodPut),
		h.SaveIntentHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/run", auth.PermConfigDeploy, "rsi.run", auth.SensitivityOperational, auth.ResourceOwnerConfig, 64<<10, http.MethodPost),
		h.RunOnceHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/loop/start", auth.PermConfigDeploy, "rsi.loop.start", auth.SensitivityOperational, auth.ResourceOwnerConfig, 64<<10, http.MethodPost),
		h.StartLoopHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/loop/stop", auth.PermConfigDeploy, "rsi.loop.stop", auth.SensitivityOperational, auth.ResourceOwnerConfig, 64<<10, http.MethodPost),
		h.StopLoopHandler,
	)
	registerRouteFunc(
		mux,
		auth.ProtectedMutationRoute("/api/rsi/rollback", auth.PermConfigDeploy, "rsi.rollback", auth.SensitivityOperational, auth.ResourceOwnerConfig, 64<<10, http.MethodPost),
		h.RollbackHandler,
	)
	return h
}
