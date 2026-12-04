package testcases

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	dashboardSecretRelease     = "semantic-router-dashboard-secret-upgrade"
	dashboardSecretNamespace   = "vllm-sr-helm-dashboard-secret-upgrade"
	dashboardSecretTokenEnv    = "VLLM_SR_DASHBOARD_RECIPE_TOKEN"
	dashboardSecretKey         = "token"
	dashboardSecretExternalTok = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
)

func init() {
	pkgtestcases.Register("helm-dashboard-management-secret-upgrade", pkgtestcases.TestCase{
		Description:         "rejecting a same-name Dashboard management existingSecret upgrade preserves the chart-managed Secret and its references",
		Tags:                []string{"helm", "kubernetes"},
		Priority:            pkgtestcases.P0,
		MutatesClusterState: true,
		Fn:                  testHelmDashboardManagementSecretUpgrade,
	})
}

// dashboardSecretState is what the case compares before and after each upgrade.
type dashboardSecretState struct {
	uid       types.UID
	token     []byte
	revisions int
}

func testHelmDashboardManagementSecretUpgrade(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) (err error) {
	const independentRelease = dashboardSecretRelease + "-ext"
	managed := dashboardSecretRelease + "-dashboard-management"
	independent := independentRelease + "-dashboard-management"

	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)
	defer func() {
		cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Minute)
		defer cancel()
		for _, name := range []string{dashboardSecretRelease, independentRelease} {
			// A case that failed early never created the later releases;
			// uninstalling them would bury the real failure under "not found".
			if revisions, countErr := helmRevisionCount(cleanupCtx, client, name); countErr == nil && revisions == 0 {
				continue
			}
			if uninstallErr := deployer.Uninstall(cleanupCtx, name, dashboardSecretNamespace); uninstallErr != nil {
				err = errors.Join(err, fmt.Errorf("uninstall release %s: %w", name, uninstallErr))
			}
		}
		if deleteErr := client.CoreV1().Namespaces().Delete(cleanupCtx, dashboardSecretNamespace, metav1.DeleteOptions{}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
			err = errors.Join(err, fmt.Errorf("delete the Dashboard Secret upgrade namespace: %w", deleteErr))
		}
	}()

	// Zero replicas keep the case independent of images and probes: it checks
	// the objects Helm manages, not a running Dashboard.
	release := helm.InstallOptions{
		ReleaseName: dashboardSecretRelease,
		Namespace:   dashboardSecretNamespace,
		Chart:       publishedChart,
		Version:     "0.5.0",
		Set: map[string]string{
			"replicaCount":                  "0",
			"persistence.enabled":           "false",
			"dashboard.enabled":             "true",
			"dashboard.replicaCount":        "0",
			"dashboard.persistence.enabled": "false",
		},
	}
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("install the published chart 0.5.0: %w", installErr)
	}
	baseline, err := readDashboardSecretState(ctx, client, dashboardSecretRelease, managed)
	if err != nil {
		return fmt.Errorf("after installing the published chart: %w", err)
	}
	if err = requireDashboardSecretRefs(ctx, client, dashboardSecretRelease, managed); err != nil {
		return fmt.Errorf("after installing the published chart: %w", err)
	}

	// A same-name existingSecret would drop the Secret from the manifest, so Helm
	// would delete it while both Deployments still reference it.
	release.Chart = helm.SemanticRouterRelease.Chart
	release.Version = ""
	release.Set["dashboard.managementApi.existingSecret"] = managed
	upgradeErr := deployer.Install(ctx, release)
	if upgradeErr == nil {
		return errors.New("upgrade accepted even though Helm would stop managing the Dashboard management Secret it still references")
	}
	for _, want := range []string{"dashboard.managementApi.existingSecret", managed, "this Helm release manages"} {
		if !strings.Contains(upgradeErr.Error(), want) {
			return fmt.Errorf("expected Helm to report the same-name Dashboard management Secret conflict (missing %q): %w", want, upgradeErr)
		}
	}
	if err = requireDashboardSecretUnchanged(ctx, client, baseline, managed, baseline.revisions); err != nil {
		return fmt.Errorf("after rejecting the upgrade: %w", err)
	}

	// Without the conflicting setting the same upgrade succeeds and keeps the token.
	delete(release.Set, "dashboard.managementApi.existingSecret")
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("upgrade without changing Secret ownership: %w", installErr)
	}
	if err = requireDashboardSecretUnchanged(ctx, client, baseline, managed, baseline.revisions+1); err != nil {
		return fmt.Errorf("after the regular upgrade: %w", err)
	}

	// An independently managed Secret with another name hands the reference
	// over and lets Helm retire the chart-managed Secret it no longer renders.
	secrets := client.CoreV1().Secrets(dashboardSecretNamespace)
	external, err := secrets.Create(ctx, dashboardSecret(dashboardSecretNamespace, dashboardSecretRelease+"-external-token"), metav1.CreateOptions{})
	if err != nil {
		return fmt.Errorf("create the independently managed Secret: %w", err)
	}
	release.Set["dashboard.managementApi.existingSecret"] = external.Name
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("upgrade to an independently managed Secret: %w", installErr)
	}
	if err = requireDashboardSecretRefs(ctx, client, dashboardSecretRelease, external.Name); err != nil {
		return fmt.Errorf("after switching to the independently managed Secret: %w", err)
	}
	afterExternal, err := secrets.Get(ctx, external.Name, metav1.GetOptions{})
	if err != nil || afterExternal.UID != external.UID {
		return fmt.Errorf("expected the independently managed Secret to keep UID %s, got %v (error: %v)", external.UID, afterExternal, err)
	}
	if pollErr := wait.PollUntilContextTimeout(ctx, time.Second, 30*time.Second, true, func(ctx context.Context) (bool, error) {
		_, getErr := secrets.Get(ctx, managed, metav1.GetOptions{})
		if apierrors.IsNotFound(getErr) {
			return true, nil
		}
		return false, getErr
	}); pollErr != nil {
		return fmt.Errorf("expected Helm to retire the chart-managed Secret after the handoff: %w", pollErr)
	}

	// A Secret that shares the chart-managed name without belonging to the
	// release stays supported, even when it exists before the install.
	preCreated, err := secrets.Create(ctx, dashboardSecret(dashboardSecretNamespace, independent), metav1.CreateOptions{})
	if err != nil {
		return fmt.Errorf("create the pre-existing Secret: %w", err)
	}
	other := helm.InstallOptions{
		ReleaseName: independentRelease,
		Namespace:   dashboardSecretNamespace,
		Chart:       helm.SemanticRouterRelease.Chart,
		Set: map[string]string{
			"replicaCount":                           "0",
			"persistence.enabled":                    "false",
			"dashboard.enabled":                      "true",
			"dashboard.replicaCount":                 "0",
			"dashboard.persistence.enabled":          "false",
			"dashboard.managementApi.existingSecret": independent,
		},
	}
	for step, name := range []string{"install", "upgrade"} {
		if installErr := deployer.Install(ctx, other); installErr != nil {
			return fmt.Errorf("%s with a pre-existing Secret under the chart-managed name: %w", name, installErr)
		}
		afterPreCreated, getErr := secrets.Get(ctx, independent, metav1.GetOptions{})
		if getErr != nil || afterPreCreated.UID != preCreated.UID || !bytes.Equal(afterPreCreated.Data[dashboardSecretKey], preCreated.Data[dashboardSecretKey]) {
			return fmt.Errorf("expected the pre-existing Secret to survive step %d (%s) unchanged, got %v (error: %v)", step+1, name, afterPreCreated, getErr)
		}
		if err = requireDashboardSecretRefs(ctx, client, independentRelease, independent); err != nil {
			return fmt.Errorf("after the %s with a pre-existing Secret: %w", name, err)
		}
	}
	return nil
}

func dashboardSecret(namespace, name string) *corev1.Secret {
	return &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Namespace: namespace, Name: name},
		Data:       map[string][]byte{dashboardSecretKey: []byte(dashboardSecretExternalTok)},
	}
}

// readDashboardSecretState records the identity of a managed Secret and how
// many Helm revisions its release has.
func readDashboardSecretState(ctx context.Context, client *kubernetes.Clientset, release, name string) (dashboardSecretState, error) {
	secret, err := client.CoreV1().Secrets(dashboardSecretNamespace).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return dashboardSecretState{}, fmt.Errorf("read Dashboard management Secret %s: %w", name, err)
	}
	token := secret.Data[dashboardSecretKey]
	if len(token) == 0 || secret.DeletionTimestamp != nil {
		return dashboardSecretState{}, fmt.Errorf("expected Dashboard management Secret %s to hold a token without pending deletion, got %d bytes, deletion time %v",
			name, len(token), secret.DeletionTimestamp)
	}
	revisions, err := helmRevisionCount(ctx, client, release)
	if err != nil {
		return dashboardSecretState{}, err
	}
	return dashboardSecretState{uid: secret.UID, token: token, revisions: revisions}, nil
}

func requireDashboardSecretUnchanged(ctx context.Context, client *kubernetes.Clientset, want dashboardSecretState, name string, wantRevisions int) error {
	got, err := readDashboardSecretState(ctx, client, dashboardSecretRelease, name)
	if err != nil {
		return err
	}
	if got.uid != want.uid {
		return fmt.Errorf("Dashboard management Secret %s changed UID from %s to %s", name, want.uid, got.uid)
	}
	if !bytes.Equal(got.token, want.token) {
		return fmt.Errorf("Dashboard management Secret %s changed its token", name)
	}
	if got.revisions != wantRevisions {
		return fmt.Errorf("expected %d Helm revisions, got %d", wantRevisions, got.revisions)
	}
	return requireDashboardSecretRefs(ctx, client, dashboardSecretRelease, name)
}

func helmRevisionCount(ctx context.Context, client *kubernetes.Clientset, release string) (int, error) {
	list, err := client.CoreV1().Secrets(dashboardSecretNamespace).List(ctx, metav1.ListOptions{
		LabelSelector: fmt.Sprintf("owner=helm,name=%s", release),
	})
	if err != nil {
		return 0, fmt.Errorf("list Helm revisions of %s: %w", release, err)
	}
	return len(list.Items), nil
}

// requireDashboardSecretRefs checks that the Router and Dashboard Deployments
// of a release read the management token from the named Secret.
func requireDashboardSecretRefs(ctx context.Context, client *kubernetes.Clientset, release, secret string) error {
	for _, name := range []string{release, release + "-dashboard"} {
		deployment, err := client.AppsV1().Deployments(dashboardSecretNamespace).Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			return fmt.Errorf("read Deployment %s: %w", name, err)
		}
		if got := dashboardTokenSecretName(deployment); got != secret {
			return fmt.Errorf("expected Deployment %s to read %s from Secret %q, got %q", name, dashboardSecretTokenEnv, secret, got)
		}
	}
	return nil
}

func dashboardTokenSecretName(deployment *appsv1.Deployment) string {
	for _, container := range deployment.Spec.Template.Spec.Containers {
		for _, env := range container.Env {
			if env.Name == dashboardSecretTokenEnv && env.ValueFrom != nil && env.ValueFrom.SecretKeyRef != nil {
				return env.ValueFrom.SecretKeyRef.Name
			}
		}
	}
	return ""
}
