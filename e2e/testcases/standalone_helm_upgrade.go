package testcases

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// The upgrade case runs its own release beside the profile's. Its name differs
// from the profile's so the chart's cluster-scoped RBAC does not collide.
const (
	upgradeRelease        = "semantic-router-upgrade"
	upgradeNamespace      = "vllm-sr-helm-upgrade"
	publishedChart        = "oci://ghcr.io/vllm-project/charts/semantic-router"
	publishedChartVersion = "0.0.0-latest"
	standaloneValuesFile  = "e2e/profiles/standalone/values.yaml"
)

func init() {
	pkgtestcases.Register("standalone-helm-upgrade", pkgtestcases.TestCase{
		Description:         "helm upgrade from the chart main last published to the source chart rolls the Router out and keeps routing",
		Tags:                []string{"standalone", "helm", "kubernetes"},
		MutatesClusterState: true,
		Fn:                  testStandaloneHelmUpgrade,
	})
}

// testStandaloneHelmUpgrade installs the published chart with the profile's
// values, upgrades that release to the source chart, and requires
// the Router it rolls out to route a chat completion. Both charts default to
// the development image, which the profile points at this run's Router.
func testStandaloneHelmUpgrade(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) (err error) {
	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)
	defer func() {
		err = errors.Join(err, cleanupHelmUpgradeRelease(client, deployer, upgradeRelease, upgradeNamespace))
	}()

	release := helm.InstallOptions{
		ReleaseName: upgradeRelease,
		Chart:       publishedChart,
		Version:     publishedChartVersion,
		Namespace:   upgradeNamespace,
		ValuesFiles: []string{standaloneValuesFile},
	}
	if err = deployer.Install(ctx, release); err != nil {
		return fmt.Errorf("install the published chart: %w", err)
	}
	if err = waitForRollout(ctx, client, upgradeNamespace, upgradeRelease, 30*time.Minute); err != nil {
		return fmt.Errorf("wait for the published chart's Router: %w", err)
	}

	release.Chart = helm.SemanticRouterRelease.Chart
	release.Version = ""
	if err = upgradeStandaloneRouter(ctx, client, deployer, release); err != nil {
		return fmt.Errorf("upgrade to the source chart: %w", err)
	}
	if err = waitForRollout(ctx, client, upgradeNamespace, upgradeRelease, 30*time.Minute); err != nil {
		return fmt.Errorf("wait for the upgraded Router: %w", err)
	}

	upgraded := opts
	upgraded.ServiceConfig.Name = upgradeRelease
	upgraded.ServiceConfig.Namespace = upgradeNamespace
	reply, err := standaloneChat(ctx, client, upgraded, "Which model answers after the upgrade?")
	if err != nil {
		return fmt.Errorf("after the upgrade: %w", err)
	}
	return reply.servedBy(standalonePrimaryModel, standaloneDefaultRoute)
}

func upgradeStandaloneRouter(ctx context.Context, client *kubernetes.Clientset, deployer *helm.Deployer, release helm.InstallOptions) error {
	const component = "app.kubernetes.io/component"
	deployments := client.AppsV1().Deployments(release.Namespace)
	installed, lookupErr := deployments.Get(ctx, release.ReleaseName, metav1.GetOptions{})
	if lookupErr != nil {
		return lookupErr
	}
	if installed.Spec.Selector.MatchLabels[component] != "router" {
		if installed.Spec.Template.Labels[component] != "router" {
			return errors.New("published Router Pods lack the component label required for migration")
		}
		err := deployer.Install(ctx, release)
		if err == nil {
			return errors.New("upgrade unexpectedly accepted the legacy Router selector")
		}
		if !strings.Contains(err.Error(), "legacy immutable selector") {
			return fmt.Errorf("expected the Router selector migration diagnostic: %w", err)
		}
		// Follow the chart's one-time migration, leaving the ReplicaSets in place.
		orphan := metav1.DeletePropagationOrphan
		if err := deployments.Delete(ctx, installed.Name, metav1.DeleteOptions{
			PropagationPolicy: &orphan,
			Preconditions:     &metav1.Preconditions{UID: &installed.UID},
		}); err != nil {
			return fmt.Errorf("orphan the legacy Router Deployment: %w", err)
		}
		if err := wait.PollUntilContextTimeout(ctx, time.Second, 2*time.Minute, true, func(ctx context.Context) (bool, error) {
			_, err := deployments.Get(ctx, installed.Name, metav1.GetOptions{})
			if apierrors.IsNotFound(err) {
				return true, nil
			}
			return false, err
		}); err != nil {
			return fmt.Errorf("wait for the legacy Router Deployment to be deleted: %w", err)
		}
	}
	if err := deployer.Install(ctx, release); err != nil {
		return err
	}
	upgraded, err := deployments.Get(ctx, installed.Name, metav1.GetOptions{})
	if err != nil {
		return err
	}
	if upgraded.Spec.Selector.MatchLabels[component] != "router" {
		return errors.New("upgraded Deployment does not select Router Pods by component")
	}
	return nil
}

func cleanupHelmUpgradeRelease(client *kubernetes.Clientset, deployer *helm.Deployer, release, namespace string) (err error) {
	// Deleting the namespace does not remove the release's cluster-scoped RBAC.
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	if uninstallErr := deployer.Uninstall(ctx, release, namespace); uninstallErr != nil {
		err = fmt.Errorf("uninstall the upgrade release: %w", uninstallErr)
	}
	if deleteErr := client.CoreV1().Namespaces().Delete(ctx, namespace, metav1.DeleteOptions{}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
		err = errors.Join(err, fmt.Errorf("delete the upgrade namespace: %w", deleteErr))
	}
	return err
}
