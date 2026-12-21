package testcases

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"
	"sigs.k8s.io/yaml"

	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	"github.com/vllm-project/semantic-router/e2e/pkg/modelruntime"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	pvcRollbackValues     = "e2e/profiles/standalone/model-pvc-rollback-values.yaml"
	pvcRollbackGeneration = "e2e.semantic-router.io/model-generation"
	pvcRollbackSocketDir  = "/tmp/pvc-rollback-runtime"
	pvcRollbackClaim      = "model-cache"
	pvcRollbackContainer  = "semantic-router"
	pvcRollbackRollout    = 15 * time.Minute
	pvcRollbackSamples    = 10
)

type pvcRollbackModel struct {
	generation, artifact, revision, weightsSHA, mirrorEnv string
	dimensions                                            int
}

var (
	pvcRollbackOld = pvcRollbackModel{
		generation: "old", artifact: "vllm-sr/Vela-1.0-Encoder-307M-Embedding",
		revision:   "1e57cebf5a7b7fec6e6973f05bbca97c5cca4436",
		weightsSHA: "42a1761bfd1831661d073729f8d04657bb11f543b233b951d2f4e5db581ece64",
		mirrorEnv:  "E2E_MODEL_PVC_OLD_HF_ENDPOINT", dimensions: 128,
	}
	pvcRollbackNew = pvcRollbackModel{
		generation: "new", artifact: "Qwen/Qwen3-Embedding-0.6B",
		revision:   "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
		weightsSHA: "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
		mirrorEnv:  "E2E_MODEL_PVC_NEW_HF_ENDPOINT", dimensions: 1024,
	}
)

func init() {
	pkgtestcases.Register("standalone-helm-model-pvc-rollback", pkgtestcases.TestCase{
		Description:         "a full shared model PVC preserves old Router traffic and recovers both replicas after manual and atomic Helm rollback",
		Tags:                []string{"standalone", "helm", "kubernetes", "model-runtime"},
		Priority:            pkgtestcases.P2,
		MutatesClusterState: true,
		Fn:                  testStandaloneHelmModelPVCRollback,
	})
}

type pvcRollbackScenario struct {
	name, capacity string
}

func testStandaloneHelmModelPVCRollback(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	server, export := os.Getenv("E2E_MODEL_PVC_NFS_SERVER"), os.Getenv("E2E_MODEL_PVC_NFS_ROOT")
	if server == "" || export == "" || !path.IsAbs(export) {
		return errors.New("set E2E_MODEL_PVC_NFS_SERVER and the absolute E2E_MODEL_PVC_NFS_ROOT for the three bounded NFS exports")
	}
	probe, err := pvcRollbackServiceClient(ctx, client, opts)
	if err != nil {
		return err
	}
	details := map[string]any{}
	if opts.SetDetails != nil {
		defer opts.SetDetails(details)
	}
	for _, scenario := range []pvcRollbackScenario{{"control", "5Gi"}, {"manual", "3Gi"}, {"atomic", "3Gi"}} {
		result := map[string]any{}
		details[scenario.name] = result
		if err := runPVCModelRollout(ctx, client, opts, probe, server, export, scenario, result); err != nil {
			return fmt.Errorf("%s model rollout: %w", scenario.name, err)
		}
	}
	return nil
}

func runPVCModelRollout(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions, probe modelruntime.PodTarget, server, export string, scenario pvcRollbackScenario, result map[string]any) (rolloutErr error) {
	ns, rolloutErr := client.CoreV1().Namespaces().Create(ctx, &corev1.Namespace{
		ObjectMeta: metav1.ObjectMeta{GenerateName: "vsr-model-pvc-" + scenario.name + "-"},
	}, metav1.CreateOptions{})
	if rolloutErr != nil {
		return rolloutErr
	}
	release := helm.SemanticRouterRelease.Clone()
	release.ReleaseName, release.Namespace, release.Wait = ns.Name, ns.Name, false
	release.Timeout = "3m"
	deployer := helm.NewDeployer(opts.KubeConfig, opts.Verbose)
	defer func() {
		rolloutErr = errors.Join(rolloutErr, cleanupPVCModelRollout(client, deployer, release))
	}()
	if err := bindPVCModelVolume(ctx, client, ns.Name, server, path.Join(export, scenario.name), scenario.capacity); err != nil {
		return err
	}
	values, rolloutErr := os.MkdirTemp("", "vsr-model-pvc-values-")
	if rolloutErr != nil {
		return rolloutErr
	}
	defer os.RemoveAll(values)
	oldValues, rolloutErr := writePVCModelValues(values, release, pvcRollbackOld)
	if rolloutErr != nil {
		return rolloutErr
	}
	newValues, rolloutErr := writePVCModelValues(values, release, pvcRollbackNew)
	if rolloutErr != nil {
		return rolloutErr
	}
	release.ValuesFiles = []string{pvcRollbackValues, oldValues}
	if err := deployer.Install(ctx, release); err != nil {
		return fmt.Errorf("install old model: %w", err)
	}
	before, rolloutErr := assertPVCModelReady(ctx, client, opts, probe, release, pvcRollbackOld)
	if rolloutErr != nil {
		return fmt.Errorf("old model: %w", rolloutErr)
	}
	result["before"] = before
	// The chart relies on Kubernetes defaults for RWX. Set one-at-a-time
	// replacement explicitly so the failed candidate can coexist with one old
	// Ready Pod on a two-worker cluster with required pod anti-affinity.
	patch := []byte(`{"spec":{"strategy":{"type":"RollingUpdate","rollingUpdate":{"maxSurge":0,"maxUnavailable":1}}}}`)
	if _, err := client.AppsV1().Deployments(ns.Name).Patch(ctx, release.ReleaseName, types.MergePatchType, patch, metav1.PatchOptions{}); err != nil {
		return fmt.Errorf("set one-at-a-time rolling update: %w", err)
	}
	release.ValuesFiles = []string{pvcRollbackValues, newValues}
	if scenario.name == "control" {
		if err := deployer.Install(ctx, release); err != nil {
			return fmt.Errorf("upgrade on sufficient storage: %w", err)
		}
		after, err := assertPVCModelReady(ctx, client, opts, probe, release, pvcRollbackNew)
		result["upgraded"] = after
		return err
	}
	reservePod := modelruntime.PodTarget{
		Client: client, RestConfig: opts.RestConfig, Namespace: release.Namespace,
		Pod: before.ReadyPods[0], Container: pvcRollbackContainer,
	}
	if err := reservePVCModelSpace(ctx, reservePod); err != nil {
		return fmt.Errorf("prepare near-full model PVC: %w", err)
	}
	if err := exercisePVCModelFailure(ctx, client, opts, probe, deployer, release, scenario.name == "atomic", result); err != nil {
		return err
	}
	after, rolloutErr := assertPVCModelReady(ctx, client, opts, probe, release, pvcRollbackOld)
	if rolloutErr != nil {
		return fmt.Errorf("after rollback: %w", rolloutErr)
	}
	result["rolled_back"] = after
	if after.Cache != before.Cache {
		return fmt.Errorf("old weights changed across rollback: got %+v, want %+v", after.Cache, before.Cache)
	}
	return nil
}

func exercisePVCModelFailure(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions, probe modelruntime.PodTarget, deployer *helm.Deployer, release helm.InstallOptions, atomic bool, result map[string]any) error {
	var upgradeResult <-chan error
	var cancel context.CancelFunc
	if atomic {
		var upgradeCtx context.Context
		upgradeCtx, cancel = context.WithCancel(ctx)
		done := make(chan error, 1)
		upgradeResult = done
		release.Atomic = true
		go func() { done <- deployer.Install(upgradeCtx, release) }()
		defer func() {
			cancel()
			if upgradeResult != nil {
				<-upgradeResult
			}
		}()
	} else if err := deployer.Install(ctx, release); err != nil {
		return fmt.Errorf("submit manual rollback candidate: %w", err)
	}
	evidence, err := assertPVCModelOutOfSpace(ctx, client, opts, probe, release)
	if err != nil {
		return err
	}
	result["failed_upgrade"] = evidence
	if !atomic {
		return deployer.Rollback(ctx, release, "1")
	}
	upgradeErr := <-upgradeResult
	upgradeResult = nil
	if upgradeErr == nil {
		return errors.New("expected Helm to report a failed upgrade rolled back by --atomic, but the upgrade succeeded")
	}
	if !strings.Contains(upgradeErr.Error(), "rolled back due to atomic") {
		return fmt.Errorf("expected Helm to report a failed upgrade rolled back by --atomic: %w", upgradeErr)
	}
	return nil
}

func bindPVCModelVolume(ctx context.Context, client *kubernetes.Clientset, namespace, server, export, size string) error {
	capacity := corev1.ResourceList{corev1.ResourceStorage: resource.MustParse(size)}
	modes := []corev1.PersistentVolumeAccessMode{corev1.ReadWriteMany}
	volume, err := client.CoreV1().PersistentVolumes().Create(ctx, &corev1.PersistentVolume{
		ObjectMeta: metav1.ObjectMeta{Name: namespace},
		Spec: corev1.PersistentVolumeSpec{
			Capacity: capacity, AccessModes: modes, PersistentVolumeReclaimPolicy: corev1.PersistentVolumeReclaimRetain,
			MountOptions:           []string{"nfsvers=4.1"},
			ClaimRef:               &corev1.ObjectReference{Namespace: namespace, Name: pvcRollbackClaim},
			PersistentVolumeSource: corev1.PersistentVolumeSource{NFS: &corev1.NFSVolumeSource{Server: server, Path: export}},
		},
	}, metav1.CreateOptions{})
	if err != nil {
		return fmt.Errorf("create bounded model PV: %w", err)
	}
	claims := client.CoreV1().PersistentVolumeClaims(namespace)
	storageClass := ""
	if _, err := claims.Create(ctx, &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: pvcRollbackClaim},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes: modes, VolumeName: volume.Name, StorageClassName: &storageClass,
			Resources: corev1.VolumeResourceRequirements{Requests: capacity},
		},
	}, metav1.CreateOptions{}); err != nil {
		return fmt.Errorf("create bounded model PVC: %w", err)
	}
	return wait.PollUntilContextTimeout(ctx, time.Second, time.Minute, true, func(ctx context.Context) (bool, error) {
		pvc, err := claims.Get(ctx, pvcRollbackClaim, metav1.GetOptions{})
		return err == nil && pvc.Status.Phase == corev1.ClaimBound && pvc.Spec.VolumeName == volume.Name, err
	})
}

func cleanupPVCModelRollout(client *kubernetes.Clientset, deployer *helm.Deployer, release helm.InstallOptions) error {
	err := cleanupHelmUpgradeRelease(client, deployer, release.ReleaseName, release.Namespace)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	volumeErr := client.CoreV1().PersistentVolumes().Delete(ctx, release.Namespace, metav1.DeleteOptions{})
	if apierrors.IsNotFound(volumeErr) {
		volumeErr = nil
	}
	return errors.Join(err, volumeErr)
}

func writePVCModelValues(dir string, release helm.InstallOptions, model pvcRollbackModel) (string, error) {
	term := corev1.PodAffinityTerm{
		TopologyKey:   "kubernetes.io/hostname",
		LabelSelector: &metav1.LabelSelector{MatchLabels: map[string]string{"app.kubernetes.io/instance": release.ReleaseName}},
	}
	env := []corev1.EnvVar{
		{Name: "VLLM_SRUN_CACHE_DIR", Value: "/app/models/" + release.Namespace},
		{Name: "VLLM_SRUN_DIR", Value: pvcRollbackSocketDir},
		{Name: "VLLM_SRUN_CPU_THREADS", Value: "2"},
		{Name: "HF_HUB_DISABLE_XET", Value: "1"},
	}
	if mirror := os.Getenv(model.mirrorEnv); mirror != "" {
		env = append(env, corev1.EnvVar{Name: "HF_ENDPOINT", Value: mirror})
	}
	values := map[string]any{
		"fullnameOverride": release.ReleaseName,
		// Helm preserves the live ConfigMap unless explicitly given a new revision.
		"configMap":      map[string]string{"applyValuesRevision": "pvc-test-" + model.generation},
		"podAnnotations": map[string]string{pvcRollbackGeneration: model.generation},
		"affinity":       corev1.Affinity{PodAntiAffinity: &corev1.PodAntiAffinity{RequiredDuringSchedulingIgnoredDuringExecution: []corev1.PodAffinityTerm{term}}},
		"extraEnv":       env,
		"persistence":    map[string]string{"existingClaim": pvcRollbackClaim},
		"configOverride": map[string]any{
			"recipes": []any{map[string]any{
				"name": "default", "decisions": []any{map[string]any{
					"name": model.generation + "_model", "priority": 100,
					"rules":     map[string]any{"operator": "AND", "conditions": []any{}},
					"modelRefs": []any{map[string]any{"model": "primary-model", "use_reasoning": false}},
					"algorithm": map[string]string{"type": "static"},
				}},
			}},
			"global": map[string]any{"model_catalog": map[string]any{"deployments": map[string]any{
				"pvc-embedding": map[string]any{
					"provider": "model_runtime", "device": "cpu", "artifact": model.artifact, "revision": model.revision,
					"input": map[string]any{"max_tokens": 512, "overflow": "truncate"},
				},
			}}},
		},
	}
	valuesYAML, err := yaml.Marshal(values)
	if err != nil {
		return "", err
	}
	file := filepath.Join(dir, model.generation+".yaml")
	return file, os.WriteFile(file, valuesYAML, 0o600)
}
