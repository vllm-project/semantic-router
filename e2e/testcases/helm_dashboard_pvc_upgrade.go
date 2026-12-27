package testcases

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("helm-dashboard-pvc-upgrade", pkgtestcases.TestCase{
		Description:         "rejecting a same-name Dashboard existingClaim upgrade preserves the original PVC and PV binding",
		Tags:                []string{"helm", "kubernetes"},
		Priority:            pkgtestcases.P0,
		MutatesClusterState: true,
		Fn:                  testHelmDashboardPVCUpgrade,
	})
}

func testHelmDashboardPVCUpgrade(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) (err error) {
	const releaseName = "semantic-router-dashboard-pvc-upgrade"
	const namespace = "vllm-sr-helm-dashboard-pvc-upgrade"
	claim := types.NamespacedName{Namespace: namespace, Name: releaseName + "-dashboard-data"}
	volumes := client.CoreV1().PersistentVolumes()
	// Prebind a static volume so the test needs no provisioner or application Pods.
	volume, err := volumes.Create(ctx, &corev1.PersistentVolume{
		ObjectMeta: metav1.ObjectMeta{GenerateName: "vsr-dashboard-upgrade-"},
		Spec: corev1.PersistentVolumeSpec{
			Capacity:                      corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("1Mi")},
			AccessModes:                   []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
			PersistentVolumeReclaimPolicy: corev1.PersistentVolumeReclaimRetain,
			ClaimRef:                      &corev1.ObjectReference{Namespace: claim.Namespace, Name: claim.Name},
			PersistentVolumeSource: corev1.PersistentVolumeSource{
				HostPath: &corev1.HostPathVolumeSource{Path: "/tmp/vsr-dashboard-pvc-upgrade"},
			},
		},
	}, metav1.CreateOptions{})
	if err != nil {
		return fmt.Errorf("create the Dashboard test PV: %w", err)
	}

	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)
	defer func() {
		cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Minute)
		defer cancel()
		if uninstallErr := deployer.Uninstall(cleanupCtx, releaseName, namespace); uninstallErr != nil {
			err = errors.Join(err, fmt.Errorf("uninstall the Dashboard upgrade release: %w", uninstallErr))
		}
		if deleteErr := client.CoreV1().Namespaces().Delete(cleanupCtx, namespace, metav1.DeleteOptions{}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
			err = errors.Join(err, fmt.Errorf("delete the Dashboard upgrade namespace: %w", deleteErr))
		}
		if deleteErr := volumes.Delete(cleanupCtx, volume.Name, metav1.DeleteOptions{}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
			err = errors.Join(err, fmt.Errorf("delete the Dashboard test PV: %w", deleteErr))
		}
	}()

	release := helm.InstallOptions{
		ReleaseName: releaseName,
		Namespace:   namespace,
		Chart:       publishedChart,
		Version:     "0.5.0",
		Set: map[string]string{
			"replicaCount":                           "0",
			"persistence.enabled":                    "false",
			"dashboard.enabled":                      "true",
			"dashboard.replicaCount":                 "0",
			"dashboard.persistence.enabled":          "true",
			"dashboard.persistence.size":             "1Mi",
			"dashboard.persistence.storageClassName": "-",
		},
	}
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("install the published chart 0.5.0: %w", installErr)
	}
	claims := client.CoreV1().PersistentVolumeClaims(namespace)
	if pollErr := wait.PollUntilContextTimeout(ctx, time.Second, time.Minute, true, func(ctx context.Context) (bool, error) {
		pvc, getErr := claims.Get(ctx, claim.Name, metav1.GetOptions{})
		return getErr == nil && pvc.Status.Phase == corev1.ClaimBound, getErr
	}); pollErr != nil {
		return fmt.Errorf("wait for the Dashboard PVC to bind: %w", pollErr)
	}
	claimUID, err := boundDashboardClaimUID(ctx, client, claim, volume)
	if err != nil {
		return err
	}

	// The published chart's Router Deployment has the selector the current
	// chart replaced; replace it as the chart README's Router selector
	// migration says, so the upgrade reaches the Dashboard claim check.
	orphan := metav1.DeletePropagationOrphan
	if deleteErr := client.AppsV1().Deployments(namespace).Delete(ctx, releaseName, metav1.DeleteOptions{PropagationPolicy: &orphan}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
		return fmt.Errorf("orphan the published chart's Router Deployment: %w", deleteErr)
	}

	release.Chart = helm.SemanticRouterRelease.Chart
	release.Version = ""
	release.Set["dashboard.persistence.existingClaim"] = claim.Name
	upgradeErr := deployer.Install(ctx, release)
	if upgradeErr == nil {
		return errors.New("upgrade accepted even though Helm would stop managing the Dashboard PVC it still mounts")
	}
	if !strings.Contains(upgradeErr.Error(), "dashboard.persistence.existingClaim") ||
		!strings.Contains(upgradeErr.Error(), claim.Name) ||
		!strings.Contains(upgradeErr.Error(), "this Helm release manages") {
		return fmt.Errorf("expected Helm to report the same-name Dashboard PVC conflict: %w", upgradeErr)
	}
	afterUID, err := boundDashboardClaimUID(ctx, client, claim, volume)
	if err != nil {
		return fmt.Errorf("after rejecting the upgrade: %w", err)
	}
	if afterUID != claimUID {
		return fmt.Errorf("the rejected upgrade replaced PVC UID %s with %s", claimUID, afterUID)
	}

	delete(release.Set, "dashboard.persistence.existingClaim")
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("upgrade without changing PVC ownership: %w", installErr)
	}
	afterUID, err = boundDashboardClaimUID(ctx, client, claim, volume)
	if err != nil {
		return fmt.Errorf("after the regular upgrade: %w", err)
	}
	if afterUID != claimUID {
		return fmt.Errorf("the regular upgrade replaced PVC UID %s with %s", claimUID, afterUID)
	}
	return nil
}

func boundDashboardClaimUID(ctx context.Context, client *kubernetes.Clientset, claim types.NamespacedName, originalVolume *corev1.PersistentVolume) (types.UID, error) {
	pvc, err := client.CoreV1().PersistentVolumeClaims(claim.Namespace).Get(ctx, claim.Name, metav1.GetOptions{})
	if err != nil {
		return "", fmt.Errorf("read Dashboard PVC %s: %w", claim, err)
	}
	if pvc.DeletionTimestamp != nil || pvc.Status.Phase != corev1.ClaimBound || pvc.Spec.VolumeName != originalVolume.Name {
		return "", fmt.Errorf("expected Dashboard PVC %s to remain bound to PV %s without pending deletion, got phase %s, volume %q, deletion time %v",
			claim, originalVolume.Name, pvc.Status.Phase, pvc.Spec.VolumeName, pvc.DeletionTimestamp)
	}
	pv, err := client.CoreV1().PersistentVolumes().Get(ctx, originalVolume.Name, metav1.GetOptions{})
	if err != nil {
		return "", fmt.Errorf("read Dashboard PV %s: %w", originalVolume.Name, err)
	}
	ref := pv.Spec.ClaimRef
	if pv.UID != originalVolume.UID || pv.Status.Phase != corev1.VolumeBound || ref == nil ||
		ref.Namespace != pvc.Namespace || ref.Name != pvc.Name || ref.UID != pvc.UID {
		return "", fmt.Errorf("expected Dashboard PV %s to retain UID %s and bind to PVC %s with UID %s, got phase %s, UID %s, claim %v",
			pv.Name, originalVolume.UID, claim, pvc.UID, pv.Status.Phase, pv.UID, ref)
	}
	return pvc.UID, nil
}
