//go:build !windows

package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apiserver"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/extproc"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/logo"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modeldownload"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/startupstatus"
)

// processResourceDrainReserve is the part of the shutdown left after the
// serving drain, for the runtime resources to retire.
const processResourceDrainReserve = 5 * time.Second

// processShutdownTimeout bounds the whole shutdown: the standalone gateway's
// drain (cfg.DrainTimeout), then the reserve after it. It is 30 s unless a
// standalone Router sets global.router.drain_timeout_seconds. Behind Envoy it
// stays 30 s: a routing-disabled config skips the gateway capability checks,
// so it can carry a drain there.
func processShutdownTimeout(mode config.GatewayMode, cfg *config.RouterConfig) time.Duration {
	if mode != config.GatewayStandalone {
		cfg = nil
	}
	return cfg.DrainTimeout() + processResourceDrainReserve
}

func main() {
	opts := parseRuntimeOptions()
	if opts.validateConfig {
		os.Exit(validateConfigFile(opts.configPath, opts.gateway, opts.migrateConfig, os.Stdout))
	}
	logo.PrintVLLMLogo()
	initializeRuntimeLogger()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	runErr := runRouterProcess(ctx, opts)
	stop()

	if runErr != nil {
		logging.ComponentErrorEvent("router", "router_process_failed", map[string]interface{}{
			"error": runErr.Error(),
		})
		os.Exit(1)
	}
}

func runRouterProcess(ctx context.Context, opts runtimeOptions) (runErr error) {
	if opts.gateway == "" {
		opts.gateway = config.GatewayExtProc
	}
	mode, parseErr := config.ParseGatewayMode(string(opts.gateway))
	if parseErr != nil {
		return parseErr
	}
	opts.gateway = mode
	if mode == config.GatewayStandalone {
		logging.RenameComponent("extproc", "router")
	}
	if opts.configHistoryLimit == 0 {
		opts.configHistoryLimit = configsnapshot.DefaultHistoryLimit
	}
	if opts.configHistoryLimit < 1 {
		return fmt.Errorf("-config-history-limit must keep at least one version, not %d", opts.configHistoryLimit)
	}
	cfg := loadRuntimeConfigOrFatal(opts.configPath)
	if err := validateGatewayConfig(cfg, opts.gateway); err != nil {
		return err
	}
	config.Replace(cfg)
	runtimeRegistry := routerruntime.NewRegistry(cfg)

	startupWriter, closeStartupWriter := newStartupWriter(cfg, opts.configPath, runtimeRegistry)
	defer func() { runErr = errors.Join(runErr, closeStartupWriter()) }()
	resolvedOpts, err := resolveRuntimeManagementOptions(opts, cfg)
	if err != nil {
		return recordStartupError(startupWriter, "resolve management API", err)
	}
	opts = resolvedOpts

	// Start the API server early so /startup-status is available during
	// model downloads and initialization.
	apiServer, err := startAPIServerIfEnabled(opts, runtimeRegistry)
	if err != nil {
		return recordStartupError(startupWriter, "start management API", err)
	}
	var (
		routerServer     *extproc.Server
		metricsServer    *http.Server
		servingLifecycle *servingComponentLifecycle
		shutdownHooks    = make([]func(context.Context) error, 0)
		shutdownTracing  = func(context.Context) error { return nil }
	)
	// Return errors below so deferred shutdown can release started resources.
	defer func() {
		// The configuration the standalone gateway drains by.
		shutdownCfg := cfg
		if routerServer != nil {
			shutdownCfg = routerServer.CurrentConfig()
		}
		shutdownCtx, cancel := context.WithTimeout(context.Background(), processShutdownTimeout(opts.gateway, shutdownCfg))
		defer cancel()
		runErr = errors.Join(runErr, shutdownRouterProcess(
			shutdownCtx,
			apiServer,
			routerServer,
			metricsServer,
			servingLifecycle,
			&shutdownHooks,
			shutdownTracing,
		))
	}()

	// Checked before the downloads, which can take minutes, rather than when
	// the first writer opens its directory.
	if !opts.downloadOnly {
		if err = routerruntime.CheckLocalStorage(cfg); err != nil {
			return recordStartupError(startupWriter, "check local storage", err)
		}
	}
	if err = ensureModelsDownloaded(ctx, cfg, startupWriter); err != nil {
		return recordStartupError(startupWriter, "ensure models are downloaded", err)
	}
	if opts.downloadOnly {
		// A serving Router fetches tokenizers in the background; a
		// download-only run, which fills the model volume, waits for them.
		_ = modeldownload.EnsureTokenizers(ctx, cfg.ContextWindowTokenizers())
		logging.ComponentEvent("router", "download_only_complete", map[string]interface{}{
			"mode": "download_only",
		})
		return nil
	}

	shutdownTracing = initializeTracing(cfg)
	initializeWindowedMetricsIfEnabled(cfg)

	// Keep serving process metrics while the router is warming. The circuit
	// collector starts reporting once a serving generation exists.
	var metricsRouter atomic.Pointer[extproc.Server]
	breakers := metrics.NewSystemOneBreakerCollector(func() map[string]string {
		if server := metricsRouter.Load(); server != nil {
			return server.SystemOneBreakerStates()
		}
		return nil
	})
	metricsServer = startMetricsServerIfEnabled(cfg, opts.metricsBind, opts.metricsPort, breakers)
	startProfilingServerIfEnabled(cfg, opts, &shutdownHooks)

	err = initializeRuntimeDependencies(cfg, startupWriter, &shutdownHooks, runtimeRegistry)
	if err != nil {
		return recordStartupError(startupWriter, "initialize runtime dependencies", err)
	}
	serverOpts := []extproc.ServerOption{
		extproc.WithConfigHistoryLimit(opts.configHistoryLimit), extproc.WithGatewayMode(opts.gateway),
		extproc.WithConfigParts(upstreamPart(opts.gateway)),
	}
	stopProgress := reportModelDeploymentProgress(startupWriter, modelservice.DefaultManager())
	routerServer, err = extproc.NewServer(opts.configPath, opts.port, opts.secure, opts.certPath, runtimeRegistry,
		serverOpts...)
	stopProgress()
	if err != nil {
		return recordStartupError(startupWriter, "create ExtProc server", err)
	}

	metricsRouter.Store(routerServer)
	embeddingRuntime := routerServer.EmbeddingRuntimeState()
	logStartupSummary(cfg, opts, embeddingRuntime.AnyReady)
	servingLifecycle, err = runRouterServing(ctx, cfg, opts, routerServer, startupWriter)
	if err != nil {
		return recordStartupError(startupWriter, "serve router", err)
	}
	return nil
}

func shutdownRouterProcess(
	ctx context.Context,
	apiServer *apiserver.Server,
	routerServer *extproc.Server,
	metricsServer *http.Server,
	servingLifecycle *servingComponentLifecycle,
	shutdownHooks *[]func(context.Context) error,
	shutdownTracing func(context.Context) error,
) error {
	var managementShutdown func(context.Context) error
	if apiServer != nil {
		managementShutdown = apiServer.Shutdown
	}
	var resourceShutdown func(context.Context) error
	servingShutdowns := make([]func(context.Context) error, 0, 2)
	if routerServer != nil {
		servingShutdowns = append(servingShutdowns, routerServer.ShutdownServing)
		resourceShutdown = routerServer.ShutdownResources
	}
	if servingLifecycle != nil {
		routerResourceShutdown := resourceShutdown
		resourceShutdown = func(ctx context.Context) error {
			lifecycleErr := servingLifecycle.Shutdown(ctx)
			if routerResourceShutdown != nil {
				return errors.Join(lifecycleErr, routerResourceShutdown(ctx))
			}
			return lifecycleErr
		}
	}
	if metricsServer != nil {
		servingShutdowns = append(servingShutdowns, metricsServer.Shutdown)
	}
	return shutdownRouterComponents(
		ctx,
		managementShutdown,
		resourceShutdown,
		shutdownHooks,
		shutdownTracing,
		servingShutdowns...,
	)
}

func shutdownRouterComponents(
	ctx context.Context,
	managementShutdown func(context.Context) error,
	resourceShutdown func(context.Context) error,
	shutdownHooks *[]func(context.Context) error,
	shutdownTracing func(context.Context) error,
	servingShutdowns ...func(context.Context) error,
) error {
	drainCtx, cancelDrain := processServingDrainContext(ctx)
	defer cancelDrain()
	managementDone := make(chan error, 1)
	go func() {
		if managementShutdown == nil {
			managementDone <- nil
			return
		}
		managementDone <- managementShutdown(drainCtx)
	}()

	servingErr := shutdownConcurrently(drainCtx, servingShutdowns...)
	managementErr := <-managementDone
	shutdownErr := errors.Join(managementErr, servingErr)
	// Retirement rejects new leases, then waits for active consumers before
	// closing their owners. Initiate it even when the HTTP drain timed out.
	if resourceShutdown != nil {
		logging.ComponentEvent("router", "runtime_retirement_started", nil)
		resourceErr := resourceShutdown(ctx)
		if resourceErr == nil {
			logging.ComponentEvent("router", "runtime_retirement_completed", nil)
		} else {
			logging.ComponentErrorEvent("router", "runtime_retirement_failed", map[string]interface{}{"error": resourceErr.Error()})
		}
		shutdownErr = errors.Join(shutdownErr, resourceErr)
		if errors.Is(resourceErr, context.Canceled) || errors.Is(resourceErr, context.DeadlineExceeded) {
			return shutdownErr
		}
	}
	if errors.Is(managementErr, context.Canceled) || errors.Is(managementErr, context.DeadlineExceeded) {
		// Shutdown is idempotent. Confirm API-owned workers have finished before
		// closing global dependencies that are not protected by router leases.
		if ctx.Err() != nil {
			return errors.Join(shutdownErr, ctx.Err())
		}
		if drainErr := managementShutdown(ctx); drainErr != nil {
			return errors.Join(shutdownErr, drainErr)
		}
	}
	shutdownErr = errors.Join(shutdownErr, runShutdownHooks(ctx, shutdownHooks))
	shutdownErr = errors.Join(shutdownErr, shutdownTracing(ctx))
	return shutdownErr
}

func processServingDrainContext(ctx context.Context) (context.Context, context.CancelFunc) {
	if deadline, ok := ctx.Deadline(); ok {
		remaining := max(time.Until(deadline), 0)
		reserve := min(processResourceDrainReserve, remaining/2)
		return context.WithDeadline(ctx, deadline.Add(-reserve))
	}
	return context.WithCancel(ctx)
}

func recordStartupError(writer startupstatus.StatusWriter, operation string, cause error) error {
	err := fmt.Errorf("%s: %w", operation, cause)
	_ = writer.Write(startupstatus.State{
		Phase:   "error",
		Ready:   false,
		Message: err.Error(),
	})
	logging.ComponentErrorEvent("router", "startup_failed", map[string]interface{}{
		"message": err.Error(),
	})
	return err
}

func shutdownConcurrently(ctx context.Context, shutdowns ...func(context.Context) error) error {
	shutdownResults := make(chan error, len(shutdowns))
	for _, shutdown := range shutdowns {
		go func(shutdown func(context.Context) error) {
			shutdownResults <- shutdown(ctx)
		}(shutdown)
	}
	shutdownErrors := make([]error, 0, len(shutdowns))
	for range shutdowns {
		shutdownErrors = append(shutdownErrors, <-shutdownResults)
	}
	return errors.Join(shutdownErrors...)
}

var ensureKubernetesConfigModels = func(ctx context.Context, cfg *config.RouterConfig, writer startupstatus.StatusWriter) error {
	if writer != nil {
		return ensureModelsDownloaded(ctx, cfg, writer)
	}
	return modeldownload.EnsureModelsForConfigWithProgressContext(ctx, cfg, nil)
}

func ensureModelsDownloaded(ctx context.Context, cfg *config.RouterConfig, startupWriter startupstatus.StatusWriter) error {
	if !cfg.RoutingEnabled() {
		return nil
	}
	reporter := func(progress modeldownload.ProgressState) {
		state := startupstatus.State{
			Ready:            false,
			DownloadingModel: progress.DownloadingModel,
			PendingModels:    progress.PendingModels,
			ReadyModels:      progress.ReadyModels,
			TotalModels:      progress.TotalModels,
			Message:          progress.Message,
		}

		switch progress.Phase {
		case "downloading":
			state.Phase = "downloading_models"
		case "completed":
			state.Phase = "initializing_models"
			state.Message = "Required router models downloaded. Continuing startup..."
		case "skipped":
			state.Phase = "initializing_models"
		default:
			state.Phase = "checking_models"
		}

		if err := startupWriter.Write(state); err != nil {
			logging.ComponentWarnEvent("router", "model_download_progress_persist_failed", map[string]interface{}{
				"phase":             state.Phase,
				"downloading_model": state.DownloadingModel,
				"ready_models":      state.ReadyModels,
				"total_models":      state.TotalModels,
				"error":             err.Error(),
			})
		}
	}

	return modeldownload.EnsureModelsForConfigWithProgressContext(ctx, cfg, reporter)
}

// applyKubernetesConfigUpdate prepares a Kubernetes candidate's models, with
// startup progress, and hands it to the lifecycle through activate. Its own
// failures are classified as the stage they belong to.
func applyKubernetesConfigUpdate(ctx context.Context, newConfig *config.RouterConfig, activate func(context.Context, *config.RouterConfig) error, startupWriter startupstatus.StatusWriter, currentConfig ...func() *config.RouterConfig) error {
	if newConfig.RoutingEnabled() && len(currentConfig) > 0 && currentConfig[0] != nil {
		if err := modeldownload.ValidateReloadArtifacts(currentConfig[0](), newConfig); err != nil {
			return configsnapshot.Reject(configsnapshot.StageValidate, configsnapshot.CodeArtifactUnavailable,
				fmt.Errorf("model artifact reload preflight failed: %w", err))
		}
	}
	if err := ensureKubernetesConfigModels(ctx, newConfig, startupWriter); err != nil {
		return configsnapshot.Reject(configsnapshot.StageWarm, configsnapshot.CodeModelUnavailable,
			fmt.Errorf("failed to ensure models for kubernetes config update: %w", err))
	}
	if err := ctx.Err(); err != nil {
		return configsnapshot.Reject(configsnapshot.StageWarm, configsnapshot.CodeCanceled, err)
	}

	if err := activate(ctx, newConfig); err != nil {
		return fmt.Errorf("runtime activation failed: %w", err)
	}
	logging.ComponentEvent("router", "kubernetes_config_applied", map[string]interface{}{
		"config_source":  newConfig.ConfigSource,
		"decision_count": len(newConfig.Decisions),
	})
	return nil
}

func runRouterServing(
	ctx context.Context,
	cfg *config.RouterConfig,
	opts runtimeOptions,
	routerServer *extproc.Server,
	startupWriter startupstatus.StatusWriter,
) (*servingComponentLifecycle, error) {
	serve := startExtProcServer
	if opts.gateway == config.GatewayStandalone {
		serve = func(ctx context.Context, server *extproc.Server, writer startupstatus.StatusWriter) error {
			return startNativeGateway(ctx, server, writer, opts.listenerAddress)
		}
	}
	components := []func(context.Context) error{
		func(ctx context.Context) error {
			return serve(ctx, routerServer, startupWriter)
		},
	}
	if cfg.ConfigSource == config.ConfigSourceKubernetes {
		components = append(components, func(ctx context.Context) error {
			return startKubernetesController(ctx, cfg, opts.kubeconfig, opts.namespace, opts.gateway, routerServer, startupWriter)
		})
	}
	lifecycle := startServingComponents(ctx, components...)
	return lifecycle, lifecycle.Wait(ctx)
}

type servingComponentLifecycle struct {
	cancel context.CancelFunc
	first  <-chan error
	done   <-chan struct{}
}

func startServingComponents(ctx context.Context, components ...func(context.Context) error) *servingComponentLifecycle {
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	results := make(chan error, len(components))
	for _, component := range components {
		go func(component func(context.Context) error) {
			results <- component(runCtx)
		}(component)
	}
	first := make(chan error, 1)
	done := make(chan struct{})
	if len(components) == 0 {
		first <- nil
		close(done)
		return &servingComponentLifecycle{cancel: cancel, first: first, done: done}
	}
	go func() {
		first <- <-results
		cancel()
		for range len(components) - 1 {
			<-results
		}
		close(done)
	}()
	return &servingComponentLifecycle{cancel: cancel, first: first, done: done}
}

func (l *servingComponentLifecycle) Wait(ctx context.Context) error {
	select {
	case <-ctx.Done():
		return nil
	case err := <-l.first:
		return err
	}
}

func (l *servingComponentLifecycle) Shutdown(ctx context.Context) error {
	if l == nil {
		return nil
	}
	l.cancel()
	select {
	case <-l.done:
		return nil
	case <-ctx.Done():
		select {
		case <-l.done:
			return nil
		default:
			return ctx.Err()
		}
	}
}

// startKubernetesController runs the Kubernetes controller until ctx is canceled or it fails.
func startKubernetesController(
	ctx context.Context,
	staticConfig *config.RouterConfig,
	kubeconfig,
	namespace string,
	gatewayMode config.GatewayMode,
	routerServer *extproc.Server,
	startupWriter startupstatus.StatusWriter,
) error {
	logging.ComponentEvent("router", "kubernetes_controller_starting", map[string]interface{}{
		"namespace":      namespace,
		"has_kubeconfig": kubeconfig != "",
	})

	activated := false
	controller, err := k8s.NewController(k8s.ControllerConfig{
		Namespace:    namespace,
		GatewayMode:  gatewayMode,
		Kubeconfig:   kubeconfig,
		StaticConfig: staticConfig,
		OnConfigUpdate: func(updateCtx context.Context, newConfig *config.RouterConfig) error {
			var progressWriter startupstatus.StatusWriter
			if !activated {
				progressWriter = startupWriter
			}
			if err := applyKubernetesConfigUpdate(updateCtx, newConfig, routerServer.ActivateKubernetesConfig, progressWriter, routerServer.CurrentConfig); err != nil {
				_ = routerServer.RejectConfigUpdate(configsnapshot.SourceKubernetes, newConfig, err)
				if !activated {
					writeStartupState(startupWriter, startupstatus.State{Phase: "activation_failed", Ready: false, Message: err.Error()}, "Failed to write activation failure status")
				}
				return err
			}
			activated = true
			markRouterReady(startupWriter, startupEmbeddingProviderStatus(routerServer.EmbeddingRuntimeState()))
			return nil
		},
	})
	if err != nil {
		return fmt.Errorf("create Kubernetes controller: %w", err)
	}

	if err := controller.Start(ctx); err != nil {
		return fmt.Errorf("serve Kubernetes controller: %w", err)
	}
	return nil
}

// logStartupSummary emits a single structured log line summarizing the router
// startup state — making it trivial for agents and log aggregators to determine
// what the router is serving and on which ports.
func logStartupSummary(cfg *config.RouterConfig, opts runtimeOptions, embeddingModelsReady bool) {
	decisionNames := make([]string, 0, len(cfg.Decisions))
	for _, d := range cfg.Decisions {
		decisionNames = append(decisionNames, d.Name)
	}

	logging.ComponentEvent("router", "startup_complete", map[string]interface{}{
		"gateway":             opts.gateway,
		"extproc_port":        opts.port,
		"api_port":            opts.apiPort,
		"metrics_port":        opts.metricsPort,
		"secure":              opts.secure,
		"config_source":       cfg.ConfigSource,
		"decisions":           strings.Join(decisionNames, ","),
		"embedding_ready":     embeddingModelsReady,
		"sem_cache_enabled":   cfg.SemanticCache.InUse,
		"model_selection":     cfg.ModelSelection.Enabled,
		"authz_providers":     len(cfg.Authz.Providers),
		"ratelimit_providers": len(cfg.RateLimit.Providers),
	})
}
