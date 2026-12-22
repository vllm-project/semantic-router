package testcases

import (
	"context"
	"errors"
	"fmt"
	"strings"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"
	"sigs.k8s.io/yaml"

	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("helm-legacy-config-upgrade", pkgtestcases.TestCase{
		Description:         "the v0.5.0 Helm upgrade refuses a live v0.3 config from the published 0.4.0 chart before changing resources",
		Tags:                []string{"helm", "kubernetes"},
		Priority:            pkgtestcases.P0,
		MutatesClusterState: true,
		Fn:                  testHelmLegacyConfigUpgrade,
	})
}

func testHelmLegacyConfigUpgrade(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) (err error) {
	const releaseName = "semantic-router-legacy-upgrade"
	const namespace = "vllm-sr-helm-legacy-upgrade"
	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)
	defer func() {
		err = errors.Join(err, cleanupHelmUpgradeRelease(client, deployer, releaseName, namespace))
	}()

	release := helm.InstallOptions{
		ReleaseName: releaseName,
		Namespace:   namespace,
		Chart:       publishedChart,
		Version:     "0.4.0",
	}
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("install the published Helm chart 0.4.0: %w", installErr)
	}
	configMaps := client.CoreV1().ConfigMaps(namespace)
	deployments := client.AppsV1().Deployments(namespace)
	beforeConfig, err := configMaps.Get(ctx, releaseName+"-config", metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the 0.4.0 ConfigMap: %w", err)
	}
	var config struct {
		Version string `json:"version"`
	}
	if decodeErr := yaml.Unmarshal([]byte(beforeConfig.Data["config.yaml"]), &config); decodeErr != nil {
		return fmt.Errorf("parse the 0.4.0 ConfigMap: %w", decodeErr)
	}
	if config.Version != "v0.3" {
		return fmt.Errorf("the 0.4.0 chart wrote config version %q, want v0.3", config.Version)
	}
	beforeDeployment, err := deployments.Get(ctx, releaseName, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the 0.4.0 Deployment: %w", err)
	}
	if image := beforeDeployment.Spec.Template.Spec.Containers[0].Image; !strings.HasSuffix(image, ":v0.4.0") {
		return fmt.Errorf("the published 0.4.0 chart used image %q", image)
	}

	release.Chart = helm.SemanticRouterRelease.Chart
	release.Version = ""
	release.ResetThenReuseValues = true
	release.Set = map[string]string{"gateway.mode": "extproc", "image.tag": "v0.5.0"}
	upgradeErr := deployer.Install(ctx, release)
	if upgradeErr == nil {
		return errors.New("the v0.5.0 upgrade accepted a retained v0.3 ConfigMap")
	}
	if message := upgradeErr.Error(); !strings.Contains(message, `unsupported config version "v0.3"`) ||
		!strings.Contains(message, "vllm-sr config migrate") || !strings.Contains(message, "configMap.applyValuesRevision") {
		return fmt.Errorf("the upgrade did not explain how to migrate the retained configuration: %w", upgradeErr)
	}

	afterConfig, err := configMaps.Get(ctx, beforeConfig.Name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the ConfigMap after the rejected upgrade: %w", err)
	}
	if afterConfig.UID != beforeConfig.UID || afterConfig.ResourceVersion != beforeConfig.ResourceVersion {
		return errors.New("the rejected upgrade changed the ConfigMap")
	}
	afterDeployment, err := deployments.Get(ctx, beforeDeployment.Name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the Deployment after the rejected upgrade: %w", err)
	}
	if afterDeployment.UID != beforeDeployment.UID || afterDeployment.Generation != beforeDeployment.Generation {
		return errors.New("the rejected upgrade changed the Deployment spec")
	}

	release.Set["configMap.applyValuesRevision"] = "legacy-upgrade-control"
	if installErr := upgradeStandaloneRouter(ctx, client, deployer, release); installErr != nil {
		return fmt.Errorf("upgrade with an explicit config replacement: %w", installErr)
	}
	replacedConfig, err := configMaps.Get(ctx, beforeConfig.Name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the replacement ConfigMap: %w", err)
	}
	if decodeErr := yaml.Unmarshal([]byte(replacedConfig.Data["config.yaml"]), &config); decodeErr != nil {
		return fmt.Errorf("parse the replacement ConfigMap: %w", decodeErr)
	}
	if config.Version != "v0.5" {
		return fmt.Errorf("the explicit replacement wrote config version %q, want v0.5", config.Version)
	}
	upgradedDeployment, err := deployments.Get(ctx, beforeDeployment.Name, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read the Deployment after the explicit replacement: %w", err)
	}
	if image := upgradedDeployment.Spec.Template.Spec.Containers[0].Image; !strings.HasSuffix(image, ":v0.5.0") {
		return fmt.Errorf("the explicit replacement used image %q, want tag v0.5.0", image)
	}
	return nil
}
