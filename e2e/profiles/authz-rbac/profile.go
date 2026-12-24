package authzrbac

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/tools/clientcmd"

	"github.com/vllm-project/semantic-router/e2e/pkg/framework"
	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	"github.com/vllm-project/semantic-router/e2e/pkg/helpers"
	// Import testcases package to register all test cases via their init() functions
	_ "github.com/vllm-project/semantic-router/e2e/testcases"
)

const (
	profileName = "authz-rbac"

	// Namespace constants
	namespaceSemanticRouter = "vllm-semantic-router-system"
	namespaceEnvoyGateway   = "envoy-gateway-system"
	namespaceAIGateway      = "envoy-ai-gateway-system"

	// Release name constants
	releaseSemanticRouter = "semantic-router"
	releaseEnvoyGateway   = "eg"
	releaseAIGatewayCRD   = "aieg-crd"
	releaseAIGateway      = "aieg"

	// Deployment name constants
	deploymentSemanticRouter = "semantic-router"
	deploymentEnvoyGateway   = "envoy-gateway"
	deploymentAIGateway      = "ai-gateway-controller"

	// Chart and URL constants
	chartPathSemanticRouter = "deploy/helm/semantic-router"
	chartEnvoyGateway       = "oci://docker.io/envoyproxy/gateway-helm"
	chartAIGatewayCRD       = "oci://docker.io/envoyproxy/ai-gateway-crds-helm"
	chartAIGateway          = "oci://docker.io/envoyproxy/ai-gateway-helm"
	envoyGatewayValuesURL   = "https://raw.githubusercontent.com/envoyproxy/ai-gateway/v0.4.0/manifests/envoy-gateway-values.yaml"

	// File path constants
	valuesFile         = "e2e/profiles/authz-rbac/values.yaml"
	gwapiResourcesFile = "e2e/profiles/authz-rbac/gateway-resources/gwapi-resources.yaml"

	// Timeout constants
	timeoutSemanticRouterInstall = "30m"
	timeoutHelmInstall           = "10m"
	timeoutDeploymentWait        = 30 * time.Minute
	timeoutServiceRetry          = 10 * time.Minute
	intervalServiceRetry         = 5 * time.Second

	// Image constants
	imageRepository = "ghcr.io/vllm-project/semantic-router/vllm-sr"
	imagePullPolicy = "Never"

	// Label selector constants
	labelSelectorGateway = "gateway.envoyproxy.io/owning-gateway-namespace=default,gateway.envoyproxy.io/owning-gateway-name=semantic-router"

	// Port mapping constants
	portMapping = "8080:80"
)

// Profile implements the authz-rbac test profile.
// It demonstrates user-level RBAC model routing where different users
// (admin, premium, free) are routed to different models (14B vs 7B)
// based on identity headers extracted from validated JWT tokens.
// SECURITY: Identity headers (x-authz-user-id, x-authz-user-groups) must only
// come from validated auth backends (JWT, Authorino, etc.), not from client requests.
// The Envoy configuration strips any client-supplied identity headers before processing.
type Profile struct {
	verbose bool
}

// NewProfile creates a new authz-rbac profile
func NewProfile() *Profile {
	return &Profile{}
}

// Name returns the profile name
func (p *Profile) Name() string {
	return profileName
}

// Description returns the profile description
func (p *Profile) Description() string {
	return "Tests RBAC-based model routing with JWT-validated user identity headers (admin→14B, premium→14B/7B, free→7B)"
}

// Setup deploys all required components for authz-rbac testing
func (p *Profile) Setup(ctx context.Context, opts *framework.SetupOptions) error {
	p.verbose = opts.Verbose
	p.log("Setting up Authz-RBAC test environment")

	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)

	// Step 1: Deploy Semantic Router with authz-rbac config
	p.log("Step 1/4: Deploying Semantic Router with authz-rbac config")
	if err := p.deploySemanticRouter(ctx, deployer, opts); err != nil {
		return fmt.Errorf("failed to deploy semantic router: %w", err)
	}

	// Step 2: Deploy Envoy Gateway
	p.log("Step 2/4: Deploying Envoy Gateway")
	if err := p.deployEnvoyGateway(ctx, deployer, opts); err != nil {
		return fmt.Errorf("failed to deploy envoy gateway: %w", err)
	}

	// Step 3: Deploy Envoy AI Gateway
	p.log("Step 3/4: Deploying Envoy AI Gateway")
	if err := p.deployEnvoyAIGateway(ctx, deployer, opts); err != nil {
		return fmt.Errorf("failed to deploy envoy ai gateway: %w", err)
	}

	// Step 4: Deploy Demo LLM and Gateway API Resources
	p.log("Step 4/5: Deploying Demo LLM and Gateway API Resources")
	if err := p.deployGatewayResources(ctx, opts); err != nil {
		return fmt.Errorf("failed to deploy gateway resources: %w", err)
	}

	// Step 5: Verify all components are ready
	p.log("Step 5/5: Verifying all components are ready")
	if err := p.verifyEnvironment(ctx, opts); err != nil {
		return fmt.Errorf("failed to verify environment: %w", err)
	}

	p.log("Authz-RBAC test environment setup complete")
	return nil
}

// Teardown cleans up all deployed resources
func (p *Profile) Teardown(ctx context.Context, opts *framework.TeardownOptions) error {
	p.verbose = opts.Verbose
	p.log("Tearing down Authz-RBAC test environment")

	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)

	p.log("Cleaning up Gateway API resources")
	if err := p.cleanupGatewayResources(ctx, opts); err != nil {
		p.log("Warning: failed to cleanup gateway resources: %v", err)
	}

	p.log("Uninstalling Envoy AI Gateway")
	if err := deployer.Uninstall(ctx, releaseAIGatewayCRD, namespaceAIGateway); err != nil {
		p.log("Warning: failed to uninstall %s/%s: %v", namespaceAIGateway, releaseAIGatewayCRD, err)
	}
	if err := deployer.Uninstall(ctx, releaseAIGateway, namespaceAIGateway); err != nil {
		p.log("Warning: failed to uninstall %s/%s: %v", namespaceAIGateway, releaseAIGateway, err)
	}

	p.log("Uninstalling Envoy Gateway")
	if err := deployer.Uninstall(ctx, releaseEnvoyGateway, namespaceEnvoyGateway); err != nil {
		p.log("Warning: failed to uninstall %s/%s: %v", namespaceEnvoyGateway, releaseEnvoyGateway, err)
	}

	p.log("Uninstalling Semantic Router")
	if err := deployer.Uninstall(ctx, releaseSemanticRouter, namespaceSemanticRouter); err != nil {
		p.log("Warning: failed to uninstall %s/%s: %v", namespaceSemanticRouter, releaseSemanticRouter, err)
	}

	p.log("Authz-RBAC test environment teardown complete")
	return nil
}

// GetTestCases returns the list of test cases for this profile.
// The authz-rbac profile validates RBAC routing through the standard
// chat-completions test, which sends model="vllm-sr/auto" requests through
// the full pipeline. Tests should use JWT tokens in the Authorization header;
// Envoy Gateway validates the JWT and extracts claims into identity headers.
// Client-supplied identity headers are stripped by Envoy configuration.
func (p *Profile) GetTestCases() []string {
	return []string{
		// Standard functional test — validates end-to-end routing
		"chat-completions-request",
		// Security test — validates that client-supplied identity headers are stripped
		"authz-header-spoofing",
		// Signal test — validated JWT identities route to their authz decisions
		"authz-routing",
	}
}

// GetServiceConfig returns the service configuration for accessing the deployed service
func (p *Profile) GetServiceConfig() framework.ServiceConfig {
	return framework.ServiceConfig{
		LabelSelector: labelSelectorGateway,
		Namespace:     namespaceEnvoyGateway,
		PortMapping:   portMapping,
	}
}

func (p *Profile) deploySemanticRouter(ctx context.Context, deployer *helm.Deployer, opts *framework.SetupOptions) error {
	installOpts := helm.InstallOptions{
		ReleaseName: releaseSemanticRouter,
		Chart:       chartPathSemanticRouter,
		Namespace:   namespaceSemanticRouter,
		ValuesFiles: []string{valuesFile},
		Set: map[string]string{
			"gateway.mode":     "extproc",
			"image.repository": imageRepository,
			"image.tag":        opts.ImageTag,
			"image.pullPolicy": imagePullPolicy,
			// authz-routing asserts the selected decision and the matched
			// authz rules, which the Router sends no client by default.
			"config.global.router.headers.debug": "any",
		},
		Wait:    true,
		Timeout: timeoutSemanticRouterInstall,
	}

	if err := deployer.Install(ctx, installOpts); err != nil {
		return err
	}

	return deployer.WaitForDeployment(ctx, namespaceSemanticRouter, deploymentSemanticRouter, timeoutDeploymentWait)
}

func (p *Profile) deployEnvoyGateway(ctx context.Context, deployer *helm.Deployer, _ *framework.SetupOptions) error {
	installOpts := helm.InstallOptions{
		ReleaseName: releaseEnvoyGateway,
		Chart:       chartEnvoyGateway,
		Namespace:   namespaceEnvoyGateway,
		Version:     "v1.6.0",
		ValuesFiles: []string{envoyGatewayValuesURL},
		Wait:        true,
		Timeout:     timeoutHelmInstall,
	}

	if err := deployer.Install(ctx, installOpts); err != nil {
		return err
	}

	return deployer.WaitForDeployment(ctx, namespaceEnvoyGateway, deploymentEnvoyGateway, timeoutDeploymentWait)
}

func (p *Profile) deployEnvoyAIGateway(ctx context.Context, deployer *helm.Deployer, _ *framework.SetupOptions) error {
	crdOpts := helm.InstallOptions{
		ReleaseName: releaseAIGatewayCRD,
		Chart:       chartAIGatewayCRD,
		Namespace:   namespaceAIGateway,
		Version:     "v0.4.0",
		Wait:        true,
		Timeout:     timeoutHelmInstall,
	}

	if err := deployer.Install(ctx, crdOpts); err != nil {
		return err
	}

	installOpts := helm.InstallOptions{
		ReleaseName: releaseAIGateway,
		Chart:       chartAIGateway,
		Namespace:   namespaceAIGateway,
		Version:     "v0.4.0",
		Wait:        true,
		Timeout:     timeoutHelmInstall,
	}

	if err := deployer.Install(ctx, installOpts); err != nil {
		return err
	}

	return deployer.WaitForDeployment(ctx, namespaceAIGateway, deploymentAIGateway, timeoutDeploymentWait)
}

func (p *Profile) deployGatewayResources(ctx context.Context, opts *framework.SetupOptions) error {
	// Apply 14B + 7B vLLM simulator backends (two separate deployments/services)
	if err := p.kubectlApply(ctx, opts.KubeConfig, "e2e/profiles/authz-rbac/gateway-resources/backend.yaml"); err != nil {
		return fmt.Errorf("failed to apply authz-rbac backend resources: %w", err)
	}

	// Apply gateway API resources with AIGatewayRoute rules and a JWT
	// validator keyed to a pair generated for this setup.
	if err := p.applyGatewayResourcesWithIssuer(ctx, opts); err != nil {
		return err
	}

	// Wait for both vLLM simulator deployments to be ready
	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)

	p.log("Waiting for vllm-14b deployment to be ready...")
	if err := deployer.WaitForDeployment(ctx, "default", "vllm-14b", timeoutDeploymentWait); err != nil {
		return fmt.Errorf("vllm-14b deployment not ready: %w", err)
	}

	p.log("Waiting for vllm-7b deployment to be ready...")
	if err := deployer.WaitForDeployment(ctx, "default", "vllm-7b", timeoutDeploymentWait); err != nil {
		return fmt.Errorf("vllm-7b deployment not ready: %w", err)
	}

	return nil
}

// applyGatewayResourcesWithIssuer generates the test issuer's key pair,
// renders its public JWKS into the gateway resources, applies them, and
// stores the identities' signed tokens for the authz-routing testcase.
func (p *Profile) applyGatewayResourcesWithIssuer(ctx context.Context, opts *framework.SetupOptions) error {
	issuer, err := newTestIssuer()
	if err != nil {
		return err
	}
	jwks, err := issuer.jwks()
	if err != nil {
		return err
	}
	manifest, err := os.ReadFile(gwapiResourcesFile)
	if err != nil {
		return fmt.Errorf("failed to read gateway API resources: %w", err)
	}
	rendered, err := renderGatewayResources(string(manifest), jwks)
	if err != nil {
		return err
	}
	if err = p.runKubectlWithInput(ctx, opts.KubeConfig, rendered, "apply", "-f", "-"); err != nil {
		return fmt.Errorf("failed to apply gateway API resources: %w", err)
	}

	tokens, err := issuer.tokens(time.Now())
	if err != nil {
		return err
	}
	return storeTokens(ctx, opts.KubeClient, tokens)
}

func (p *Profile) verifyEnvironment(ctx context.Context, opts *framework.SetupOptions) error {
	config, err := clientcmd.BuildConfigFromFlags("", opts.KubeConfig)
	if err != nil {
		return fmt.Errorf("failed to build kubeconfig: %w", err)
	}

	client, err := kubernetes.NewForConfig(config)
	if err != nil {
		return fmt.Errorf("failed to create kube client: %w", err)
	}

	if err := p.waitForEnvoyService(ctx, client); err != nil {
		return err
	}

	if err := p.verifyDeployments(ctx, client); err != nil {
		return err
	}

	p.log("All deployments are healthy")
	return nil
}

func (p *Profile) waitForEnvoyService(ctx context.Context, client *kubernetes.Clientset) error {
	startTime := time.Now()
	p.log("Waiting for Envoy Gateway service to be ready...")

	for {
		envoyService, err := helpers.GetEnvoyServiceName(ctx, client, labelSelectorGateway, p.verbose)
		if err == nil {
			podErr := helpers.VerifyServicePodsRunning(ctx, client, namespaceEnvoyGateway, envoyService, p.verbose)
			if podErr == nil {
				p.log("Envoy Gateway service is ready: %s", envoyService)
				return nil
			}
			if p.verbose {
				p.log("Envoy service found but pods not ready: %v", podErr)
			}
			err = fmt.Errorf("service pods not ready: %w", podErr)
		}

		if time.Since(startTime) >= timeoutServiceRetry {
			return fmt.Errorf("failed to get Envoy service with running pods after %v: %w", timeoutServiceRetry, err)
		}

		if p.verbose {
			p.log("Envoy service not ready, retrying in %v... (elapsed: %v)",
				intervalServiceRetry, time.Since(startTime).Round(time.Second))
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(intervalServiceRetry):
		}
	}
}

func (p *Profile) verifyDeployments(ctx context.Context, client *kubernetes.Clientset) error {
	p.log("Verifying all deployments are healthy...")

	if err := helpers.CheckDeployment(ctx, client, namespaceSemanticRouter, deploymentSemanticRouter, p.verbose); err != nil {
		return fmt.Errorf("semantic-router deployment not healthy: %w", err)
	}

	if err := helpers.CheckDeployment(ctx, client, namespaceEnvoyGateway, deploymentEnvoyGateway, p.verbose); err != nil {
		return fmt.Errorf("envoy-gateway deployment not healthy: %w", err)
	}

	if err := helpers.CheckDeployment(ctx, client, namespaceAIGateway, deploymentAIGateway, p.verbose); err != nil {
		return fmt.Errorf("ai-gateway-controller deployment not healthy: %w", err)
	}

	return nil
}

func (p *Profile) cleanupGatewayResources(ctx context.Context, opts *framework.TeardownOptions) error {
	if err := deleteTokens(ctx, opts.KubeClient); err != nil {
		p.log("Warning: failed to delete test tokens: %v", err)
	}
	if err := p.kubectlDelete(ctx, opts.KubeConfig, gwapiResourcesFile); err != nil {
		p.log("Warning: failed to delete gwapi-resources: %v", err)
	}
	if err := p.kubectlDelete(ctx, opts.KubeConfig, "e2e/profiles/authz-rbac/gateway-resources/backend.yaml"); err != nil {
		p.log("Warning: failed to delete backend resources: %v", err)
	}
	return nil
}

func (p *Profile) kubectlApply(ctx context.Context, kubeConfig, manifest string) error {
	return p.runKubectl(ctx, kubeConfig, "apply", "-f", manifest)
}

func (p *Profile) kubectlDelete(ctx context.Context, kubeConfig, manifest string) error {
	return p.runKubectl(ctx, kubeConfig, "delete", "-f", manifest)
}

func (p *Profile) runKubectl(ctx context.Context, kubeConfig string, args ...string) error {
	return p.runKubectlWithInput(ctx, kubeConfig, "", args...)
}

func (p *Profile) runKubectlWithInput(ctx context.Context, kubeConfig, input string, args ...string) error {
	args = append(args, "--kubeconfig", kubeConfig)
	cmd := exec.CommandContext(ctx, "kubectl", args...)
	if input != "" {
		cmd.Stdin = strings.NewReader(input)
	}
	if p.verbose {
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
	}
	return cmd.Run()
}

func (p *Profile) log(format string, args ...interface{}) {
	if p.verbose {
		fmt.Printf("[Authz-RBAC] "+format+"\n", args...)
	}
}
