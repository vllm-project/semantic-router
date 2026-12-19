package helm

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/e2e/pkg/helpers"
)

// Deployer handles Helm chart deployments
type Deployer struct {
	KubeConfig string
	Verbose    bool
}

// NewDeployer creates a new Helm deployer
func NewDeployer(kubeConfig string, verbose bool) *Deployer {
	return &Deployer{
		KubeConfig: kubeConfig,
		Verbose:    verbose,
	}
}

// Install installs or upgrades a Helm chart (helm upgrade --install) so re-runs and CI
// do not fail with "cannot reuse a name that is still in use" when the release exists.
func (d *Deployer) Install(ctx context.Context, opts InstallOptions) error {
	d.log("Installing Helm chart: %s/%s", opts.Namespace, opts.ReleaseName)

	timeout, err := installTimeoutForRelease(opts.ReleaseName, opts.Timeout)
	if err != nil {
		return err
	}
	opts.Timeout = timeout

	chart, cleanup, err := d.prepareLocalChartWithDeps(ctx, opts.Chart)
	if err != nil {
		return err
	}
	if cleanup != nil {
		defer cleanup()
	}

	args := []string{
		"upgrade", opts.ReleaseName, chart,
		"--install",
		"--namespace", opts.Namespace,
		"--create-namespace",
		"--kubeconfig", d.KubeConfig,
	}

	if opts.Version != "" {
		args = append(args, "--version", opts.Version)
	}
	if opts.ResetThenReuseValues {
		args = append(args, "--reset-then-reuse-values")
	}

	for _, valuesFile := range opts.ValuesFiles {
		args = append(args, "-f", valuesFile)
	}

	for key, value := range opts.Set {
		args = append(args, "--set", fmt.Sprintf("%s=%s", key, value))
	}

	if opts.Atomic || opts.Wait {
		if opts.Atomic {
			args = append(args, "--atomic")
		} else {
			args = append(args, "--wait")
		}
		if opts.Timeout != "" {
			args = append(args, "--timeout", opts.Timeout)
		}
	}

	if err := d.runHelmInstallWithRetry(ctx, chart, args); err != nil {
		return err
	}

	d.log("Chart %s installed/upgraded successfully", opts.ReleaseName)
	return nil
}

// Rollback restores the specified revision and waits for its resources.
func (d *Deployer) Rollback(ctx context.Context, opts InstallOptions, revision string) error {
	output, err := d.runHelmCommand(ctx, []string{
		"rollback", opts.ReleaseName, revision,
		"--namespace", opts.Namespace, "--kubeconfig", d.KubeConfig, "--wait", "--timeout", opts.Timeout,
	})
	if err != nil {
		return fmt.Errorf("roll back Helm release: %w: %s", err, strings.TrimSpace(output))
	}
	return nil
}

func (d *Deployer) runHelmInstallWithRetry(
	ctx context.Context,
	chart string,
	args []string,
) error {
	attempts := 1
	if strings.Contains(chart, "://") {
		attempts = helmNetworkAttempts
	}

	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		output, err := d.runHelmCommand(ctx, args)
		if err == nil {
			return nil
		}
		lastErr = fmt.Errorf(
			"failed to install/upgrade chart: %w: %s",
			err,
			strings.TrimSpace(output),
		)
		if attempt == attempts || !isTransientHelmInstallFailure(output) {
			return lastErr
		}
		d.log("Transient Helm fetch failure; retrying install (%d/%d)", attempt, attempts)
		timer := time.NewTimer(helmRetryDelay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return errors.Join(ctx.Err(), lastErr)
		case <-timer.C:
		}
	}
	return lastErr
}

func (d *Deployer) runHelmCommand(
	ctx context.Context,
	args []string,
) (string, error) {
	var stdout bytes.Buffer
	var stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, "helm", args...)
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if d.Verbose {
		cmd.Stdout = io.MultiWriter(os.Stdout, &stdout)
		cmd.Stderr = io.MultiWriter(os.Stderr, &stderr)
	}
	err := cmd.Run()
	return stdout.String() + "\n" + stderr.String(), err
}

func isTransientHelmInstallFailure(output string) bool {
	lower := strings.ToLower(output)
	for _, marker := range []string{
		`failed to perform "fetch"`,
		"response status code 429",
		"response status code 500",
		"response status code 502",
		"response status code 503",
		"response status code 504",
		"tls handshake timeout",
		"connection reset",
		"unexpected eof",
		"i/o timeout",
		"temporary failure",
		"dial tcp",
	} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

func (d *Deployer) prepareLocalChartWithDeps(ctx context.Context, chartRef string) (string, func(), error) {
	// Remote charts (oci://, http(s)://, repo/chart) are handled by Helm directly.
	if strings.Contains(chartRef, "://") {
		return chartRef, nil, nil
	}

	stat, err := os.Stat(chartRef)
	if err != nil || !stat.IsDir() {
		// Not a local directory; let Helm handle it.
		return chartRef, nil, nil
	}

	// Copy the chart to a temp dir so dependency build doesn't dirty the working tree.
	tmpDir, err := os.MkdirTemp("", "semantic-router-helm-chart-*")
	if err != nil {
		return "", nil, fmt.Errorf("failed to create temp dir for chart copy: %w", err)
	}
	cleanup := func() { _ = os.RemoveAll(tmpDir) }

	tmpChart := filepath.Join(tmpDir, "chart")
	if err := copyDir(chartRef, tmpChart); err != nil {
		cleanup()
		return "", nil, fmt.Errorf("failed to copy chart to temp dir: %w", err)
	}

	// Chart.lock pins every dependency, so a build for the same Chart.yaml and
	// Chart.lock is reused: each profile runs in its own process, and without
	// this every one re-adds five repositories and downloads the same charts.
	cached := chartDepsCacheDir(chartRef)
	if cached != "" {
		// Replace charts/ as dependency build would, so no archive left in the
		// source chart sits beside the cached ones.
		deps := filepath.Join(tmpChart, "charts")
		if err := os.RemoveAll(deps); err == nil {
			if err := copyDir(cached, deps); err == nil {
				return tmpChart, cleanup, nil
			}
		}
	}

	// Ensure required Helm repositories are registered before building dependencies.
	if err := d.ensureHelmRepos(ctx); err != nil {
		cleanup()
		return "", nil, fmt.Errorf("failed to add helm repos: %w", err)
	}

	// Build dependencies for local chart (creates charts/ and Chart.lock in temp copy).
	if err := d.runHelmWithRetry(ctx, "dependency", "build", tmpChart); err != nil {
		cleanup()
		return "", nil, fmt.Errorf("failed to build chart dependencies: %w", err)
	}
	if cached != "" {
		storeChartDeps(filepath.Join(tmpChart, "charts"), cached)
	}

	return tmpChart, cleanup, nil
}

// chartDepsCacheDir names the cache entry for a local chart's built
// dependencies, keyed by its Chart.yaml and Chart.lock. It is empty when the
// chart has no lock, since an unpinned build may resolve differently, and
// when a dependency is a local file:// chart, whose contents the key does not
// cover.
func chartDepsCacheDir(chartDir string) string {
	digest := sha256.New()
	for _, name := range []string{"Chart.yaml", "Chart.lock"} {
		data, err := os.ReadFile(filepath.Join(chartDir, name))
		if err != nil || bytes.Contains(data, []byte("file://")) {
			return ""
		}
		digest.Write(data)
	}
	return filepath.Join(os.TempDir(), "semantic-router-e2e-chart-deps", hex.EncodeToString(digest.Sum(nil))[:16])
}

// storeChartDeps copies built dependencies into the cache. A partial copy is
// never visible: it is written aside and renamed into place, and any failure
// only means the next profile builds again.
func storeChartDeps(built, cached string) {
	staging := cached + fmt.Sprintf(".tmp-%d", os.Getpid())
	_ = os.RemoveAll(staging)
	if err := copyDir(built, staging); err != nil {
		_ = os.RemoveAll(staging)
		return
	}
	if err := os.Rename(staging, cached); err != nil {
		_ = os.RemoveAll(staging)
	}
}

var requiredHelmRepos = []struct{ name, url string }{
	{"bitnami", "https://charts.bitnami.com/bitnami"},
	{"milvus", "https://milvus-io.github.io/milvus-helm/"},
	{"jaegertracing", "https://jaegertracing.github.io/helm-charts"},
	{"prometheus-community", "https://prometheus-community.github.io/helm-charts"},
	{"grafana", "https://grafana.github.io/helm-charts"},
}

func (d *Deployer) ensureHelmRepos(ctx context.Context) error {
	for _, repo := range requiredHelmRepos {
		if err := d.runHelmWithRetry(ctx, "repo", "add", repo.name, repo.url, "--force-update"); err != nil {
			return fmt.Errorf("failed to add helm repo %s: %w", repo.name, err)
		}
	}

	cmd := exec.CommandContext(ctx, "helm", "repo", "update")
	if d.Verbose {
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
	}
	if err := cmd.Run(); err != nil {
		d.log("Warning: helm repo update failed: %v", err)
	}
	return nil
}

const (
	helmNetworkAttempts = 4
	helmRetryDelay      = time.Second
)

// runHelmWithRetry retries idempotent chart setup commands.
func (d *Deployer) runHelmWithRetry(ctx context.Context, args ...string) error {
	return runWithRetry(ctx, helmNetworkAttempts, helmRetryDelay, func() error {
		cmd := exec.CommandContext(ctx, "helm", args...)
		if d.Verbose {
			cmd.Stdout = os.Stdout
			cmd.Stderr = os.Stderr
		}
		return cmd.Run()
	})
}

func runWithRetry(ctx context.Context, attempts int, delay time.Duration, operation func() error) error {
	if attempts < 1 {
		return fmt.Errorf("retry attempts must be positive")
	}

	var lastErr error
	for attempt := 1; attempt <= attempts; attempt++ {
		if err := operation(); err == nil {
			return nil
		} else {
			lastErr = err
		}

		if attempt == attempts {
			break
		}
		timer := time.NewTimer(delay)
		select {
		case <-ctx.Done():
			timer.Stop()
			return errors.Join(ctx.Err(), lastErr)
		case <-timer.C:
		}
	}
	return lastErr
}

func copyDir(src, dst string) error {
	return filepath.WalkDir(src, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}

		rel, err := filepath.Rel(src, path)
		if err != nil {
			return err
		}
		target := filepath.Join(dst, rel)

		info, err := d.Info()
		if err != nil {
			return err
		}

		if d.IsDir() {
			return os.MkdirAll(target, info.Mode())
		}

		// Copy file contents
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}

		return copyFile(path, target, info.Mode())
	})
}

func copyFile(src, dst string, mode os.FileMode) (err error) {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer func() {
		err = errors.Join(err, in.Close())
	}()

	out, err := os.OpenFile(dst, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, mode)
	if err != nil {
		return err
	}
	defer func() {
		err = errors.Join(err, out.Close())
	}()

	if _, err = out.ReadFrom(in); err != nil {
		return err
	}
	return nil
}

// Uninstall uninstalls a Helm release
func (d *Deployer) Uninstall(ctx context.Context, releaseName, namespace string) error {
	d.log("Uninstalling Helm release: %s/%s", namespace, releaseName)

	cmd := exec.CommandContext(ctx, "helm", "uninstall", releaseName,
		"--namespace", namespace,
		"--kubeconfig", d.KubeConfig)

	if d.Verbose {
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
	}

	if err := cmd.Run(); err != nil {
		return fmt.Errorf("failed to uninstall release: %w", err)
	}

	d.log("Release %s uninstalled successfully", releaseName)
	return nil
}

// WaitForDeployment waits for a deployment to be ready
func (d *Deployer) WaitForDeployment(ctx context.Context, namespace, deploymentName string, timeout time.Duration) error {
	d.log("Waiting for deployment %s/%s to be ready", namespace, deploymentName)

	client, err := helpers.NewKubeClient(d.KubeConfig)
	if err != nil {
		return fmt.Errorf("create kube client for deployment wait: %w", err)
	}

	if err := helpers.WaitForDeploymentReady(
		ctx,
		client,
		namespace,
		deploymentName,
		timeout,
		5*time.Second,
		d.Verbose,
	); err != nil {
		return fmt.Errorf("deployment failed to become ready: %w", err)
	}

	d.log("Deployment %s is ready", deploymentName)
	return nil
}

func (d *Deployer) log(format string, args ...interface{}) {
	if d.Verbose {
		fmt.Printf("[Helm] "+format+"\n", args...)
	}
}

// InstallOptions contains options for installing Helm charts
type InstallOptions struct {
	// ReleaseName is the name of the Helm release
	ReleaseName string

	// Chart is the chart reference (can be a path or repo/chart)
	Chart string

	// Namespace is the Kubernetes namespace
	Namespace string

	// Version is the chart version
	Version string

	// ValuesFiles are paths to values files
	ValuesFiles []string

	// Set contains key-value pairs to set
	Set map[string]string

	// Wait waits for resources to be ready
	Wait bool
	// Atomic waits for resources and rolls back a failed upgrade.
	Atomic bool

	// ResetThenReuseValues reapplies the previous release's overrides on top of
	// the new chart's defaults during an upgrade.
	ResetThenReuseValues bool

	// Timeout is the timeout for waiting
	Timeout string
}

// Clone returns a copy that callers can safely mutate without changing shared defaults.
func (o InstallOptions) Clone() InstallOptions {
	cloned := o
	cloned.ValuesFiles = append([]string(nil), o.ValuesFiles...)
	if o.Set != nil {
		cloned.Set = make(map[string]string, len(o.Set))
		for key, value := range o.Set {
			cloned.Set[key] = value
		}
	}
	return cloned
}

const (
	// RouterImageRepository is the Router image the chart deploys.
	RouterImageRepository = "ghcr.io/vllm-project/semantic-router/vllm-sr"
	// DevelopmentRouterImage is the chart's default Router image during a
	// development cycle; release.sh pins the release tag only on the release
	// commit.
	DevelopmentRouterImage = RouterImageRepository + ":latest"
)

var (
	SemanticRouterRelease = InstallOptions{
		ReleaseName: "semantic-router",
		Chart:       "deploy/helm/semantic-router",
		Namespace:   "vllm-semantic-router-system",
		Wait:        true,
		Timeout:     "30m",
	}

	EnvoyGatewayRelease = InstallOptions{
		ReleaseName: "eg",
		Chart:       "oci://docker.io/envoyproxy/gateway-helm",
		Namespace:   "envoy-gateway-system",
		Version:     "v1.6.0",
		ValuesFiles: []string{"https://raw.githubusercontent.com/envoyproxy/ai-gateway/v0.4.0/manifests/envoy-gateway-values.yaml"},
		Wait:        true,
		Timeout:     "10m",
	}

	AIGatewayCRDRelease = InstallOptions{
		ReleaseName: "aieg-crd",
		Chart:       "oci://docker.io/envoyproxy/ai-gateway-crds-helm",
		Namespace:   "envoy-ai-gateway-system",
		Version:     "v0.4.0",
		Wait:        true,
		Timeout:     "10m",
	}

	AIGatewayRelease = InstallOptions{
		ReleaseName: "aieg",
		Chart:       "oci://docker.io/envoyproxy/ai-gateway-helm",
		Namespace:   "envoy-ai-gateway-system",
		Version:     "v0.4.0",
		Wait:        true,
		Timeout:     "10m",
	}
)
