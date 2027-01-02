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

const (
	routerPVCRelease   = "semantic-router-router-pvc-upgrade"
	routerPVCNamespace = "vllm-sr-helm-router-pvc-upgrade"
)

func init() {
	pkgtestcases.Register("helm-router-pvc-upgrade", pkgtestcases.TestCase{
		Description:         "rejecting a same-name model or Router data existingClaim upgrade preserves the original PVCs and PV bindings",
		Tags:                []string{"helm", "kubernetes"},
		Priority:            pkgtestcases.P0,
		MutatesClusterState: true,
		Fn:                  testHelmRouterPVCUpgrade,
	})
}

// routerClaim is one of the Router's chart-managed PVCs.
type routerClaim struct {
	valuesKey string // Helm value holding the existingClaim override
	volume    string // Router Deployment volume that mounts the claim
	suffix    string // suffix of the chart-managed claim name
}

var routerClaims = []routerClaim{
	{valuesKey: "persistence", volume: "models-volume", suffix: "-models"},
	{valuesKey: "data.persistence", volume: "router-data", suffix: "-data"},
}

func testHelmRouterPVCUpgrade(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) (err error) {
	const independentRelease = routerPVCRelease + "-ext"
	volumes := client.CoreV1().PersistentVolumes()
	claims := client.CoreV1().PersistentVolumeClaims(routerPVCNamespace)

	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)
	var created []*corev1.PersistentVolume
	defer func() {
		cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Minute)
		defer cancel()
		for _, name := range []string{routerPVCRelease, independentRelease} {
			// A case that failed early never created the later releases;
			// uninstalling them would bury the real failure under "not found".
			if revisions, countErr := routerPVCRevisionCount(cleanupCtx, client, name); countErr == nil && revisions == 0 {
				continue
			}
			if uninstallErr := deployer.Uninstall(cleanupCtx, name, routerPVCNamespace); uninstallErr != nil {
				err = errors.Join(err, fmt.Errorf("uninstall release %s: %w", name, uninstallErr))
			}
		}
		if deleteErr := client.CoreV1().Namespaces().Delete(cleanupCtx, routerPVCNamespace, metav1.DeleteOptions{}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
			err = errors.Join(err, fmt.Errorf("delete the Router PVC upgrade namespace: %w", deleteErr))
		}
		for _, volume := range created {
			if deleteErr := volumes.Delete(cleanupCtx, volume.Name, metav1.DeleteOptions{}); deleteErr != nil && !apierrors.IsNotFound(deleteErr) {
				err = errors.Join(err, fmt.Errorf("delete the Router test PV %s: %w", volume.Name, deleteErr))
			}
		}
	}()

	// Prebind a static volume to each chart-managed claim so the test needs no
	// provisioner or application Pods.
	original := map[string]*corev1.PersistentVolume{}
	for _, claim := range routerClaims {
		name := routerPVCRelease + claim.suffix
		volume, createErr := volumes.Create(ctx, &corev1.PersistentVolume{
			ObjectMeta: metav1.ObjectMeta{GenerateName: "vsr-router-pvc-upgrade-"},
			Spec: corev1.PersistentVolumeSpec{
				Capacity:                      corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("1Mi")},
				AccessModes:                   []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
				PersistentVolumeReclaimPolicy: corev1.PersistentVolumeReclaimRetain,
				ClaimRef:                      &corev1.ObjectReference{Namespace: routerPVCNamespace, Name: name},
				PersistentVolumeSource: corev1.PersistentVolumeSource{
					HostPath: &corev1.HostPathVolumeSource{Path: "/tmp/vsr-router-pvc-upgrade" + claim.suffix},
				},
			},
		}, metav1.CreateOptions{})
		if createErr != nil {
			return fmt.Errorf("create the test PV for %s: %w", name, createErr)
		}
		created = append(created, volume)
		original[name] = volume
	}

	// Zero replicas keep the case independent of images and probes: it checks
	// the objects Helm manages, not a running Router.
	release := helm.InstallOptions{
		ReleaseName: routerPVCRelease,
		Namespace:   routerPVCNamespace,
		Chart:       publishedChart,
		Version:     "0.5.0",
		Set: map[string]string{
			"replicaCount":                      "0",
			"persistence.enabled":               "true",
			"persistence.size":                  "1Mi",
			"persistence.storageClassName":      "-",
			"data.persistence.enabled":          "true",
			"data.persistence.size":             "1Mi",
			"data.persistence.storageClassName": "-",
		},
	}
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("install the published chart 0.5.0: %w", installErr)
	}
	uids := map[string]types.UID{}
	for name, volume := range original {
		if pollErr := wait.PollUntilContextTimeout(ctx, time.Second, time.Minute, true, func(ctx context.Context) (bool, error) {
			pvc, getErr := claims.Get(ctx, name, metav1.GetOptions{})
			return getErr == nil && pvc.Status.Phase == corev1.ClaimBound, getErr
		}); pollErr != nil {
			return fmt.Errorf("wait for PVC %s to bind: %w", name, pollErr)
		}
		uid, uidErr := boundClaimUID(ctx, client, types.NamespacedName{Namespace: routerPVCNamespace, Name: name}, volume)
		if uidErr != nil {
			return uidErr
		}
		uids[name] = uid
	}
	revisions, err := routerPVCRevisionCount(ctx, client, routerPVCRelease)
	if err != nil {
		return err
	}
	requireUnchanged := func(step string, wantRevisions int) error {
		for name, volume := range original {
			uid, uidErr := boundClaimUID(ctx, client, types.NamespacedName{Namespace: routerPVCNamespace, Name: name}, volume)
			if uidErr != nil {
				return fmt.Errorf("after %s: %w", step, uidErr)
			}
			if uid != uids[name] {
				return fmt.Errorf("after %s: PVC %s UID changed from %s to %s", step, name, uids[name], uid)
			}
		}
		got, countErr := routerPVCRevisionCount(ctx, client, routerPVCRelease)
		if countErr != nil {
			return fmt.Errorf("after %s: %w", step, countErr)
		}
		if got != wantRevisions {
			return fmt.Errorf("after %s: expected %d Helm revisions, got %d", step, wantRevisions, got)
		}
		return requireRouterClaimNames(ctx, client, routerPVCRelease, map[string]string{
			"models-volume": routerPVCRelease + "-models",
			"router-data":   routerPVCRelease + "-data",
		})
	}
	if err = requireUnchanged("installing the published chart", revisions); err != nil {
		return err
	}

	// Migrate the published chart's immutable selector before checking the
	// handoff so a rejected upgrade can only be attributed to the claim.
	release.Chart = helm.SemanticRouterRelease.Chart
	release.Version = ""
	if err = upgradeStandaloneRouter(ctx, client, deployer, release); err != nil {
		return fmt.Errorf("upgrade without changing PVC ownership: %w", err)
	}
	revisions++
	if err = requireUnchanged("the regular upgrade", revisions); err != nil {
		return err
	}

	for _, claim := range routerClaims {
		key := claim.valuesKey + ".existingClaim"
		name := routerPVCRelease + claim.suffix
		release.Set[key] = name
		upgradeErr := deployer.Install(ctx, release)
		delete(release.Set, key)
		if upgradeErr == nil {
			return fmt.Errorf("upgrade accepted even though Helm would stop managing the PVC %s it still mounts", name)
		}
		for _, want := range []string{key, name, "this Helm release manages"} {
			if !strings.Contains(upgradeErr.Error(), want) {
				return fmt.Errorf("expected Helm to report the same-name %s conflict (missing %q): %w", key, want, upgradeErr)
			}
		}
		if err = requireUnchanged("rejecting the "+key+" upgrade", revisions); err != nil {
			return err
		}
	}

	// Independently managed claims with other names take over the mounts and
	// let Helm retire the chart-managed claims it no longer renders.
	handoff := map[string]string{}
	externals := map[string]*corev1.PersistentVolumeClaim{}
	for _, claim := range routerClaims {
		external, createErr := claims.Create(ctx, routerClaimObject(routerPVCRelease+"-external"+claim.suffix), metav1.CreateOptions{})
		if createErr != nil {
			return fmt.Errorf("create the independently managed PVC: %w", createErr)
		}
		release.Set[claim.valuesKey+".existingClaim"] = external.Name
		handoff[claim.volume] = external.Name
		externals[external.Name] = external
	}
	if installErr := deployer.Install(ctx, release); installErr != nil {
		return fmt.Errorf("upgrade to independently managed PVCs: %w", installErr)
	}
	if err = requireRouterClaimNames(ctx, client, routerPVCRelease, handoff); err != nil {
		return fmt.Errorf("after switching to independently managed PVCs: %w", err)
	}
	if err = requireClaimsKept(ctx, client, externals); err != nil {
		return fmt.Errorf("after switching to independently managed PVCs: %w", err)
	}
	for name := range original {
		if pollErr := wait.PollUntilContextTimeout(ctx, time.Second, time.Minute, true, func(ctx context.Context) (bool, error) {
			_, getErr := claims.Get(ctx, name, metav1.GetOptions{})
			if apierrors.IsNotFound(getErr) {
				return true, nil
			}
			return false, getErr
		}); pollErr != nil {
			return fmt.Errorf("expected Helm to retire the chart-managed PVC %s after the handoff: %w", name, pollErr)
		}
	}

	// Claims that share the chart-managed names without belonging to the
	// release stay supported, even when they exist before the install.
	preCreated := map[string]*corev1.PersistentVolumeClaim{}
	other := helm.InstallOptions{
		ReleaseName: independentRelease,
		Namespace:   routerPVCNamespace,
		Chart:       helm.SemanticRouterRelease.Chart,
		Set: map[string]string{
			"replicaCount":             "0",
			"persistence.enabled":      "true",
			"data.persistence.enabled": "true",
		},
	}
	otherRefs := map[string]string{}
	for _, claim := range routerClaims {
		name := independentRelease + claim.suffix
		pvc, createErr := claims.Create(ctx, routerClaimObject(name), metav1.CreateOptions{})
		if createErr != nil {
			return fmt.Errorf("create the pre-existing PVC %s: %w", name, createErr)
		}
		preCreated[name] = pvc
		other.Set[claim.valuesKey+".existingClaim"] = name
		otherRefs[claim.volume] = name
	}
	for _, step := range []string{"install", "upgrade"} {
		if installErr := deployer.Install(ctx, other); installErr != nil {
			return fmt.Errorf("%s with pre-existing PVCs under the chart-managed names: %w", step, installErr)
		}
		if err = requireClaimsKept(ctx, client, preCreated); err != nil {
			return fmt.Errorf("after the %s with pre-existing PVCs: %w", step, err)
		}
		if err = requireRouterClaimNames(ctx, client, independentRelease, otherRefs); err != nil {
			return fmt.Errorf("after the %s with pre-existing PVCs: %w", step, err)
		}
	}
	return nil
}

func routerClaimObject(name string) *corev1.PersistentVolumeClaim {
	storageClass := ""
	return &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Namespace: routerPVCNamespace, Name: name},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes:      []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
			StorageClassName: &storageClass,
			Resources: corev1.VolumeResourceRequirements{
				Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("1Mi")},
			},
		},
	}
}

// requireClaimsKept checks that each PVC still exists with its original UID
// and no pending deletion.
func requireClaimsKept(ctx context.Context, client *kubernetes.Clientset, want map[string]*corev1.PersistentVolumeClaim) error {
	for name, original := range want {
		pvc, err := client.CoreV1().PersistentVolumeClaims(routerPVCNamespace).Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			return fmt.Errorf("read PVC %s: %w", name, err)
		}
		if pvc.UID != original.UID || pvc.DeletionTimestamp != nil {
			return fmt.Errorf("expected PVC %s to keep UID %s without pending deletion, got UID %s, deletion time %v",
				name, original.UID, pvc.UID, pvc.DeletionTimestamp)
		}
	}
	return nil
}

// requireRouterClaimNames checks the claim each Router Deployment volume mounts.
func requireRouterClaimNames(ctx context.Context, client *kubernetes.Clientset, release string, want map[string]string) error {
	deployment, err := client.AppsV1().Deployments(routerPVCNamespace).Get(ctx, release, metav1.GetOptions{})
	if err != nil {
		return fmt.Errorf("read Deployment %s: %w", release, err)
	}
	got := map[string]string{}
	for _, volume := range deployment.Spec.Template.Spec.Volumes {
		if volume.PersistentVolumeClaim != nil {
			got[volume.Name] = volume.PersistentVolumeClaim.ClaimName
		}
	}
	for volume, claim := range want {
		if got[volume] != claim {
			return fmt.Errorf("expected Deployment %s volume %s to mount PVC %q, got %q", release, volume, claim, got[volume])
		}
	}
	return nil
}

func routerPVCRevisionCount(ctx context.Context, client *kubernetes.Clientset, release string) (int, error) {
	list, err := client.CoreV1().Secrets(routerPVCNamespace).List(ctx, metav1.ListOptions{
		LabelSelector: fmt.Sprintf("owner=helm,name=%s", release),
	})
	if err != nil {
		return 0, fmt.Errorf("list Helm revisions of %s: %w", release, err)
	}
	return len(list.Items), nil
}
