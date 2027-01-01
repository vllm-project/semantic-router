package handlers

import (
	"context"
	"fmt"
	"os"
	"strings"

	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
)

// StackState locates what tells a managed service that does not answer apart:
// the runtime config, whose setup block says the stack waits for first-run
// setup, and the files `vllm-sr serve` and the Dashboard keep beside it (the
// CLI's heartbeat and the pending activation). The Dashboard reads them instead
// of asking a container runtime.
type StackState struct {
	ConfigPath string
	Setup      *setupmode.Resolver
	// RoutingURL is where clients reach routing, such as the Router's own
	// listener, for a deployment without Envoy. Routing access is checked
	// there; with neither it nor Envoy, routing access is not configured.
	RoutingURL string
}

// stoppedService is the state a managed service reports while it does not
// answer its HTTP probe. Only the starting state may mention starting: the
// status history counts a message that does as a start, not an outage.
type stoppedService struct {
	status  string
	message string
}

func (s StackState) stoppedService() stoppedService {
	switch {
	case s.Setup != nil && s.Setup.Active():
		return stoppedService{"standby", "Waiting for setup: activate a config in the Dashboard"}
	case s.ConfigPath == "" || !servedByCLI():
		return stoppedService{"not running", "Not running"}
	case serveRunning(s.ConfigPath):
		return stoppedService{"starting", "Starting: `vllm-sr serve` is starting it"}
	case pendingActivationRecorded(s.ConfigPath):
		return stoppedService{"not running", "Not running: run `vllm-sr serve` to apply the saved configuration"}
	default:
		return stoppedService{"not running", "Not running: run `vllm-sr serve`"}
	}
}

// servedByCLI reports whether `vllm-sr serve` created this stack. It names the
// runtime config on every container it starts; a Kubernetes deployment does
// not, keeps none of the CLI's files, and takes no `vllm-sr serve` hint.
func servedByCLI() bool {
	return strings.TrimSpace(os.Getenv("VLLM_SR_RUNTIME_CONFIG_PATH")) != ""
}

func collectInContainerStatus(ctx context.Context, runtimePath string, stack StackState, routerAPIURL, envoyURL string, credentialProvider ...routerauth.CredentialProvider) SystemStatus {
	return collectManagedStackStatus(ctx, runtimePath, stack, routerAPIURL, envoyURL, credentialProvider...)
}

func collectHostStatus(ctx context.Context, runtimePath, routerAPIURL, envoyURL string, routing routingTarget, credentialProvider ...routerauth.CredentialProvider) SystemStatus {
	if status, ok := collectDirectStatus(ctx, runtimePath, routerAPIURL, envoyURL, routing, credentialProvider...); ok {
		return status
	}
	return collectDashboardOnlyHostStatus(ctx, routerAPIURL, envoyURL, routing)
}

// collectManagedStackStatus reports the stack `vllm-sr serve` runs, from its
// Dashboard container. A service that answers its HTTP probe runs; the state
// of one that does not comes from the stack's files.
func collectManagedStackStatus(ctx context.Context, runtimePath string, stack StackState, routerAPIURL, envoyURL string, credentialProvider ...routerauth.CredentialProvider) SystemStatus {
	routerAPIURL = strings.TrimRight(routerAPIURL, "/")
	status := baseSystemStatus()
	status.DeploymentType = containerDeploymentType()
	status.Overall = "healthy"
	status.Endpoints = []string{"http://localhost:8899"}

	stopped := stack.stoppedService()
	probe := probeServingHealth(ctx, routerAPIURL, credentialProvider...)
	status.ServingMode = probe.mode
	if probe.mode == servingModeEngine {
		return collectModelEngineStatus(routerAPIURL, containerDeploymentType(), "container", probe)
	}
	router := resolveManagedRouterStatus(probe, stopped)
	envoy := resolveManagedEnvoyStatus(ctx, envoyURL, stopped)

	status.RouterRuntime = resolveRouterRuntimeStatus(ctx, runtimePath, routerAPIURL, router.Healthy, credentialProvider...)
	routerReady := resolveRouterReadiness(ctx, routerAPIURL, router.Healthy, status.RouterRuntime, credentialProvider...)
	status.routerReady = routerReady
	router.Message = applyRuntimeMessage(router.Message, status.RouterRuntime)
	status.Models = fetchModelsWhenReady(ctx, routerAPIURL, routerReady, credentialProvider...)
	access, configured := managedRoutingAccess(ctx, stack, envoyURL, routerReady, envoy)
	if configured {
		status.Services = append(status.Services, access)
	} else {
		status.NotConfigured = append(status.NotConfigured, access)
	}
	status.Services = append(status.Services, router)
	// A standalone Router serves the listeners that the routing-access probe
	// reaches; there is no Envoy container to report.
	runsEnvoy := managedStackRunsEnvoy()
	if runsEnvoy {
		status.Services = append(status.Services, envoy)
	}
	status.Services = append(status.Services,
		buildServiceStatus("Dashboard", "running", true, "Running", "container"),
	)
	setDegradedWhenUnhealthy(&status, router.Healthy, routerReady, !runsEnvoy || envoy.Healthy, !configured || access.Healthy)

	return status
}

// managedRoutingAccess checks routing access for the stack `vllm-sr serve`
// runs: at TARGET_ROUTING_URL when it is set; with Envoy, through Envoy's
// health; without Envoy, at TARGET_ENVOY_URL, the Router's listener the
// operator named. A Router config's own listener names an address in the
// Router's container, not this one, so it is not guessed here. With none,
// routing access is not configured and degrades nothing.
func managedRoutingAccess(ctx context.Context, stack StackState, envoyURL string, routerReady bool, envoy ServiceStatus) (ServiceStatus, bool) {
	switch {
	case strings.TrimSpace(stack.RoutingURL) != "":
		return routingAccessAt(ctx, routerReady, routingTarget{URL: strings.TrimSpace(stack.RoutingURL), Source: "TARGET_ROUTING_URL"}), true
	case managedStackRunsEnvoy():
		return buildServiceStatus("Routing access", boolToStatus(routerReady && envoy.Healthy), routerReady && envoy.Healthy, routingAccessMessage(routerReady, envoy.Healthy), "gateway"), true
	case strings.TrimSpace(envoyURL) != "":
		return routingAccessAt(ctx, routerReady, routingTarget{URL: strings.TrimSpace(envoyURL), Source: "TARGET_ENVOY_URL"}), true
	default:
		return notConfiguredRoutingAccess(), false
	}
}

// routingAccessAt checks routing access at a routing target, which any HTTP
// answer below 500 proves reachable (a listener that requires a key answers
// 401), and says in plain words where it looked.
func routingAccessAt(ctx context.Context, routerReady bool, routing routingTarget) ServiceStatus {
	reachable := routingURLReachable(ctx, routing.URL)
	target := strings.TrimRight(routing.URL, "/")
	message := fmt.Sprintf("Ready at %s (from %s)", target, routing.Source)
	switch {
	case !reachable:
		message = fmt.Sprintf("Can't reach the Router at %s (from %s)", target, routing.Source)
	case !routerReady:
		message = fmt.Sprintf("The Router at %s answers but is not ready yet (from %s)", target, routing.Source)
	}
	state := "unavailable"
	if routerReady && reachable {
		state = "running"
	}
	return buildServiceStatus("Routing access", state, routerReady && reachable, message, "gateway")
}

func notConfiguredRoutingAccess() ServiceStatus {
	return buildServiceStatus("Routing access", "not_configured", false,
		"No routing endpoint to check: the Router config names no listener, and neither TARGET_ROUTING_URL nor TARGET_ENVOY_URL is set", "gateway")
}

func collectDirectStatus(ctx context.Context, runtimePath, routerAPIURL, envoyURL string, routing routingTarget, credentialProvider ...routerauth.CredentialProvider) (SystemStatus, bool) {
	routerAPIURL = strings.TrimRight(routerAPIURL, "/")
	if routerAPIURL == "" {
		return SystemStatus{}, false
	}

	probe := probeServingHealth(ctx, routerAPIURL, credentialProvider...)
	if probe.mode == servingModeEngine {
		return collectModelEngineStatus(routerAPIURL, "local (direct)", "process", probe), true
	}
	if !probe.healthy {
		return SystemStatus{}, false
	}
	routerHealthy, routerMsg := probe.healthy, probe.message

	status := baseSystemStatus()
	status.DeploymentType = "local (direct)"
	status.ServingMode = probe.mode
	status.Overall = "healthy"
	status.Endpoints = []string{routerAPIURL}
	status.RouterRuntime = resolveRouterRuntimeStatus(ctx, runtimePath, routerAPIURL, routerHealthy, credentialProvider...)
	routerReady := resolveRouterReadiness(ctx, routerAPIURL, routerHealthy, status.RouterRuntime, credentialProvider...)
	status.routerReady = routerReady
	routerMsg = applyRuntimeMessage(routerMsg, status.RouterRuntime)
	status.Models = fetchModelsWhenReady(ctx, routerAPIURL, routerReady, credentialProvider...)
	status.Services = append(status.Services, buildServiceStatus("Router", "running", true, routerMsg, "process"))

	access, configured := directRoutingAccess(ctx, &status, routerReady, envoyURL, routing)
	if configured {
		status.Services = append([]ServiceStatus{access}, status.Services...)
	} else {
		status.NotConfigured = append(status.NotConfigured, access)
	}
	status.Services = append(status.Services, buildServiceStatus("Dashboard", "running", true, "Running", "process"))
	setDegradedWhenUnhealthy(&status, routerReady, !configured || access.Healthy)

	return status, true
}

// routingTarget is where Status checks routing access, and where that
// address came from.
type routingTarget struct {
	URL    string
	Source string
}

// directRoutingAccess checks routing access for a Router the Dashboard reaches
// directly: at the routing target, which any HTTP answer below 500 proves
// reachable (a listener that requires a key answers 401), else through an
// Envoy that answers. With neither, routing access is not configured: a
// deployment without Envoy is not degraded for lacking one. The message
// names the address it probed.
func directRoutingAccess(ctx context.Context, status *SystemStatus, routerReady bool, envoyURL string, routing routingTarget) (ServiceStatus, bool) {
	envoyRunning, envoyHealthy := appendDirectEnvoyStatus(ctx, status, envoyURL)
	switch {
	case strings.TrimSpace(routing.URL) != "":
		return routingAccessAt(ctx, routerReady, routing), true
	case !envoyRunning && strings.TrimSpace(envoyURL) == "":
		return notConfiguredRoutingAccess(), false
	}
	state := "unavailable"
	if routerReady && envoyHealthy {
		state = "running"
	}
	return buildServiceStatus("Routing access", state, routerReady && envoyHealthy, routingAccessMessage(routerReady, envoyHealthy), "gateway"), true
}

func collectDashboardOnlyHostStatus(ctx context.Context, routerAPIURL, envoyURL string, routing routingTarget) SystemStatus {
	status := baseSystemStatus()
	routerMsg := "Router API URL is not configured"
	if routerAPIURL != "" {
		status.Endpoints = []string{routerAPIURL}
		routerMsg = "Router health check failed"
	}

	access, configured := directRoutingAccess(ctx, &status, false, envoyURL, routing)
	if configured {
		status.Services = append(status.Services, access)
	} else {
		status.NotConfigured = append(status.NotConfigured, access)
	}
	status.Services = append(status.Services,
		buildServiceStatus("Router", "not running", false, routerMsg, "process"),
	)
	status.Services = append(status.Services,
		buildServiceStatus("Dashboard", "running", true, "Running", "process"),
	)

	return status
}

func routingAccessMessage(routerHealthy, envoyHealthy bool) string {
	if routerHealthy && envoyHealthy {
		return "Ready"
	}
	return "Router or gateway is unavailable"
}

// appendDirectEnvoyStatus reports an Envoy that answers its probe, and
// whether it runs and is healthy. A standalone Router serves its listeners
// itself, and TARGET_ENVOY_URL then names one of them, which answers the
// probe as Envoy would: there is no Envoy to report.
func appendDirectEnvoyStatus(ctx context.Context, status *SystemStatus, envoyURL string) (bool, bool) {
	if !managedStackRunsEnvoy() {
		return false, false
	}
	readyURL := "http://localhost:8801/ready"
	if envoyURL != "" {
		readyURL = strings.TrimRight(envoyURL, "/") + "/v1/models"
	}
	envoyRunning, envoyHealthy, envoyMsg := checkEnvoyHealth(ctx, readyURL)
	if !envoyRunning {
		return false, false
	}

	status.Services = append(status.Services, buildServiceStatus("Envoy", boolToStatus(envoyHealthy), envoyHealthy, envoyMsg, "proxy"))
	if !envoyHealthy {
		status.Overall = "degraded"
	}
	return true, envoyHealthy
}

func buildServiceStatus(name, serviceStatus string, healthy bool, message, component string) ServiceStatus {
	return ServiceStatus{
		Name:      name,
		Status:    serviceStatus,
		Healthy:   healthy,
		Message:   message,
		Component: component,
	}
}

func setDegradedWhenUnhealthy(status *SystemStatus, checks ...bool) {
	for _, healthy := range checks {
		if !healthy {
			status.Overall = "degraded"
			return
		}
	}
}

func resolveManagedRouterStatus(probe servingHealthProbe, stopped stoppedService) ServiceStatus {
	if probe.healthy {
		return buildServiceStatus("Router", "running", true, probe.message, "container")
	}
	return buildServiceStatus("Router", stopped.status, false, stopped.message, "container")
}

func resolveManagedEnvoyStatus(ctx context.Context, envoyURL string, stopped stoppedService) ServiceStatus {
	readyURLs := []string{}
	if envoyURL != "" {
		readyURLs = append(readyURLs, strings.TrimRight(envoyURL, "/")+"/v1/models")
	}
	if readyURL := managedEnvoyReadyURL(); readyURL != "" {
		readyURLs = append(readyURLs, readyURL)
	}
	for _, readyURL := range readyURLs {
		if running, healthy, msg := checkEnvoyHealth(ctx, readyURL); running {
			return buildServiceStatus("Envoy", boolToStatus(healthy), healthy, msg, "container")
		}
	}
	return buildServiceStatus("Envoy", stopped.status, false, stopped.message, "container")
}

func applyRuntimeMessage(message string, runtime *RouterRuntimeStatus) string {
	if runtime != nil && runtime.Message != "" {
		return runtime.Message
	}
	return message
}

// Keep process liveness separate from whether the Router can serve requests.
func resolveRouterReadiness(ctx context.Context, routerAPIURL string, routerHealthy bool, runtime *RouterRuntimeStatus, credentialProvider ...routerauth.CredentialProvider) bool {
	if !routerHealthy {
		return false
	}
	if runtime != nil {
		return runtime.Ready
	}
	return checkRouterManagementHealth(ctx, routerAPIURL+"/ready", credentialProvider...)
}

func fetchModelsWhenReady(ctx context.Context, routerAPIURL string, routerReady bool, credentialProvider ...routerauth.CredentialProvider) *RouterModelsInfo {
	if !routerReady {
		return nil
	}

	return fetchRouterModelsInfo(ctx, routerAPIURL, credentialProvider...)
}
