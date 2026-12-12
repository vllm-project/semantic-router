package testcases

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/wait"
	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/helm"
	"github.com/vllm-project/semantic-router/e2e/pkg/helpers"
	"github.com/vllm-project/semantic-router/e2e/pkg/modelruntime"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func pvcRollbackServiceClient(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) (modelruntime.PodTarget, error) {
	const namespace, name = "default", "provider-mocker"
	if err := helpers.WaitForDeploymentReady(ctx, client, namespace, name, 3*time.Minute, time.Second, opts.Verbose); err != nil {
		return modelruntime.PodTarget{}, err
	}
	deployment, err := client.AppsV1().Deployments(namespace).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return modelruntime.PodTarget{}, err
	}
	selector, err := metav1.LabelSelectorAsSelector(deployment.Spec.Selector)
	if err != nil {
		return modelruntime.PodTarget{}, err
	}
	pods, err := client.CoreV1().Pods(namespace).List(ctx, metav1.ListOptions{LabelSelector: selector.String()})
	if err != nil {
		return modelruntime.PodTarget{}, err
	}
	for _, pod := range pods.Items {
		if pvcPodReady(pod) {
			return modelruntime.PodTarget{
				Client: client, RestConfig: opts.RestConfig, Namespace: namespace,
				Pod: pod.Name, Container: deployment.Spec.Template.Spec.Containers[0].Name,
			}, nil
		}
	}
	return modelruntime.PodTarget{}, errors.New("provider-mocker has no Ready Pod for in-cluster traffic")
}

func pvcPodReady(pod corev1.Pod) bool {
	for _, condition := range pod.Status.Conditions {
		if condition.Type == corev1.PodReady {
			return pod.DeletionTimestamp == nil && condition.Status == corev1.ConditionTrue
		}
	}
	return false
}

func pvcModelPods(ctx context.Context, client *kubernetes.Clientset, release helm.InstallOptions) ([]corev1.Pod, map[types.UID]bool, error) {
	selector := "app.kubernetes.io/instance=" + release.ReleaseName + ",app.kubernetes.io/component=router"
	pods, err := client.CoreV1().Pods(release.Namespace).List(ctx, metav1.ListOptions{LabelSelector: selector})
	if err != nil {
		return nil, nil, err
	}
	slices, err := client.DiscoveryV1().EndpointSlices(release.Namespace).List(ctx, metav1.ListOptions{
		LabelSelector: "kubernetes.io/service-name=" + release.ReleaseName,
	})
	if err != nil {
		return nil, nil, err
	}
	ready := map[types.UID]bool{}
	for _, slice := range slices.Items {
		for _, ep := range slice.Endpoints {
			if ep.Conditions.Ready != nil && *ep.Conditions.Ready {
				if ep.TargetRef == nil || ep.TargetRef.UID == "" {
					return nil, nil, errors.New("model Service has a Ready endpoint without a Pod UID")
				}
				ready[ep.TargetRef.UID] = true
			}
		}
	}
	return pods.Items, ready, nil
}

type pvcModelCache struct {
	SHA256 string `json:"sha256"`
	Inode  uint64 `json:"inode"`
}

type pvcReadyEvidence struct {
	ReadyPods  []string      `json:"ready_pods"`
	Dimensions int           `json:"embedding_dimensions"`
	Requests   int           `json:"successful_service_requests"`
	Cache      pvcModelCache `json:"weights"`
}

func assertPVCModelReady(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions, probe modelruntime.PodTarget, release helm.InstallOptions, model pvcRollbackModel) (pvcReadyEvidence, error) {
	var result pvcReadyEvidence
	if err := waitForRollout(ctx, client, release.Namespace, release.ReleaseName, pvcRollbackRollout); err != nil {
		return result, fmt.Errorf("wait for two updated replicas: %w", err)
	}
	var pods []corev1.Pod
	if pollErr := wait.PollUntilContextTimeout(ctx, time.Second, 30*time.Second, true, func(ctx context.Context) (bool, error) {
		var err error
		var endpoints map[types.UID]bool
		pods, endpoints, err = pvcModelPods(ctx, client, release)
		if err != nil || len(endpoints) != 2 {
			return false, err
		}
		var ready []corev1.Pod
		for _, pod := range pods {
			if endpoints[pod.UID] && pvcPodReady(pod) && pod.Annotations[pvcRollbackGeneration] == model.generation {
				ready = append(ready, pod)
			}
		}
		if len(ready) != 2 || ready[0].Spec.NodeName == ready[1].Spec.NodeName {
			return false, nil
		}
		pods = ready
		return true, nil
	}); pollErr != nil {
		return result, fmt.Errorf("wait for two Ready %s endpoints on distinct nodes: %w", model.generation, pollErr)
	}
	for _, pod := range pods {
		target := pvcRouterTarget(client, opts, pod)
		if err := assertPVCModelEmbedding(ctx, target, model); err != nil {
			return result, fmt.Errorf("inference on %s: %w", pod.Name, err)
		}
		result.ReadyPods = append(result.ReadyPods, pod.Name)
	}
	result.Dimensions = model.dimensions
	if err := samplePVCService(ctx, probe, release, model.generation); err != nil {
		return result, err
	}
	result.Requests = pvcRollbackSamples
	cache, err := readPVCModelCache(ctx, pvcRouterTarget(client, opts, pods[0]), model)
	result.Cache = cache
	return result, err
}

func pvcRouterTarget(client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions, pod corev1.Pod) modelruntime.PodTarget {
	return modelruntime.PodTarget{
		Client: client, RestConfig: opts.RestConfig, Namespace: pod.Namespace, Pod: pod.Name, Container: pvcRollbackContainer,
	}
}

func assertPVCModelEmbedding(ctx context.Context, target modelruntime.PodTarget, model pvcRollbackModel) error {
	sockets, err := target.Sockets(ctx, pvcRollbackSocketDir)
	if err != nil {
		return err
	}
	request := []byte(`{"input":["A fresh embedding for the rollout test"]}`)
	if model.generation == pvcRollbackOld.generation {
		request = []byte(`{"input":["A fresh embedding for the rollout test"],"dimensions":128}`)
	}
	var observed []string
	for _, socket := range sockets {
		transport := modelruntime.SocketTransport{Target: target, Socket: socket}
		status, body, err := transport.Do(ctx, http.MethodPost, "/v1/embeddings", request)
		if err != nil {
			observed = append(observed, err.Error())
			continue
		}
		if status != http.StatusOK {
			observed = append(observed, fmt.Sprintf("HTTP %d", status))
			continue
		}
		var reply struct {
			Data []struct {
				Embedding []float64 `json:"embedding"`
			} `json:"data"`
		}
		if err := json.Unmarshal(body, &reply); err != nil || len(reply.Data) != 1 {
			observed = append(observed, "invalid embedding response")
			continue
		}
		embedding := reply.Data[0].Embedding
		if len(embedding) == model.dimensions && finiteNonzeroEmbedding(embedding) {
			return nil
		}
		observed = append(observed, fmt.Sprintf("%d dimensions", len(embedding)))
	}
	return fmt.Errorf("no managed runtime returned a finite nonzero %d-dimensional embedding (observed %v)", model.dimensions, observed)
}

func finiteNonzeroEmbedding(values []float64) bool {
	nonzero := false
	for _, value := range values {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return false
		}
		nonzero = nonzero || value != 0
	}
	return nonzero
}

const pvcModelCacheProbe = `
import hashlib, json, os, pathlib, sys
repo, revision = sys.argv[1:]
cache = pathlib.Path(os.environ["VLLM_SRUN_CACHE_DIR"])
weights = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / "model.safetensors"
with weights.open("rb") as handle:
    print(json.dumps({"sha256": hashlib.file_digest(handle, "sha256").hexdigest(), "inode": os.fstat(handle.fileno()).st_ino}))
`

func readPVCModelCache(ctx context.Context, target modelruntime.PodTarget, model pvcRollbackModel) (pvcModelCache, error) {
	var cache pvcModelCache
	body, err := target.Exec(ctx, []string{"python3", "-c", pvcModelCacheProbe, model.artifact, model.revision}, nil)
	if err != nil {
		return cache, err
	}
	if err := json.Unmarshal(body, &cache); err != nil {
		return cache, fmt.Errorf("decode cached model weights: %w", err)
	}
	if cache.SHA256 != model.weightsSHA || cache.Inode == 0 {
		return cache, fmt.Errorf("cached %s weights are %+v, want SHA-256 %s and a valid inode", model.artifact, cache, model.weightsSHA)
	}
	return cache, nil
}

// Keep a small amount of free space so the real model download causes
// ENOSPC. Leaving hundreds of MiB makes each download retry transfer the
// same partial weight again before the runtime reports the terminal error.
const pvcReserveProbe = `
import os, pathlib
cache = pathlib.Path(os.environ["VLLM_SRUN_CACHE_DIR"])
stat = os.statvfs(cache)
capacity = stat.f_blocks * stat.f_frsize
gib = 1024 ** 3
if not 2.5 * gib <= capacity <= 3 * gib:
    raise ValueError(f"expected a bounded 3 GiB model export, got {capacity} bytes")
mib = 1024 ** 2
remaining = stat.f_bavail * stat.f_frsize - 2 * mib
if remaining > 0:
    with (cache / ".e2e-space-reservation").open("xb") as reserve:
        block = bytes(4 * mib)
        while remaining > 0:
            written = reserve.write(block[:min(remaining, len(block))])
            remaining -= written
        reserve.flush()
        os.fsync(reserve.fileno())
`

func reservePVCModelSpace(ctx context.Context, target modelruntime.PodTarget) error {
	_, err := target.Exec(ctx, []string{"python3", "-c", pvcReserveProbe}, nil)
	return err
}

const pvcServiceProbe = `
import json, sys, time, urllib.request
url, generation, count = sys.argv[1:]
for i in range(int(count)):
    prompt = f"PVC {generation} traffic sample {time.time_ns()}-{i}"
    data = json.dumps({"model":"vllm-sr/auto","messages":[{"role":"user","content":prompt}]}).encode()
    req = urllib.request.Request(url, data, {"Content-Type":"application/json", "Connection":"close"})
    with urllib.request.urlopen(req, timeout=8) as response:
        reply = json.load(response)
        echo = json.loads(reply["choices"][0]["message"]["content"])
        if response.status != 200 or response.headers.get("x-vsr-selected-decision") != generation + "_model":
            raise ValueError(f"sample {i}: unexpected response {response.status} {response.headers}")
        if response.headers.get("x-vsr-selected-model") != "primary-model" or echo.get("model") != "primary-model" or echo.get("mock") != "provider-mocker":
            raise ValueError(f"sample {i}: unexpected provider response {echo}")
    time.sleep(0.15)
`

func samplePVCService(ctx context.Context, probe modelruntime.PodTarget, release helm.InstallOptions, generation string) error {
	url := fmt.Sprintf("http://%s.%s.svc:8899/v1/chat/completions", release.ReleaseName, release.Namespace)
	_, err := probe.Exec(ctx, []string{"python3", "-c", pvcServiceProbe, url, generation, fmt.Sprint(pvcRollbackSamples)}, nil)
	if err != nil {
		return fmt.Errorf("sample %s requests through the in-cluster Service: %w", generation, err)
	}
	return nil
}

type pvcFailureEvidence struct {
	ReadyPod  string `json:"old_ready_pod"`
	FailedPod string `json:"unready_new_pod"`
	FreeBytes int64  `json:"free_bytes"`
	Requests  int    `json:"successful_service_requests"`
}

func assertPVCModelOutOfSpace(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions, probe modelruntime.PodTarget, release helm.InstallOptions) (pvcFailureEvidence, error) {
	var evidence pvcFailureEvidence
	var oldPod, newPod corev1.Pod
	if pollErr := wait.PollUntilContextTimeout(ctx, 2*time.Second, 150*time.Second, true, func(ctx context.Context) (bool, error) {
		pods, endpoints, err := pvcModelPods(ctx, client, release)
		if err != nil || len(endpoints) != 1 {
			return false, err
		}
		oldPod, newPod = corev1.Pod{}, corev1.Pod{}
		for _, pod := range pods {
			switch pod.Annotations[pvcRollbackGeneration] {
			case pvcRollbackOld.generation:
				if endpoints[pod.UID] && pvcPodReady(pod) {
					oldPod = pod
				}
			case pvcRollbackNew.generation:
				if pod.DeletionTimestamp == nil && !pvcPodReady(pod) {
					newPod = pod
				}
			}
		}
		if oldPod.Name == "" || newPod.Name == "" {
			return false, nil
		}
		return pvcModelHasENOSPC(ctx, client, newPod), nil
	}); pollErr != nil {
		return evidence, fmt.Errorf("wait for new Pod ENOSPC with one old Ready endpoint: %w", pollErr)
	}
	result := pvcFailureEvidence{ReadyPod: oldPod.Name, FailedPod: newPod.Name}
	freeProbe := `import json, os; s = os.statvfs("/app/models"); print(json.dumps(s.f_bavail * s.f_frsize))`
	target := pvcRouterTarget(client, opts, oldPod)
	raw, probeErr := target.Exec(ctx, []string{"python3", "-c", freeProbe}, nil)
	if probeErr != nil {
		return result, probeErr
	}
	if err := json.Unmarshal(raw, &result.FreeBytes); err != nil {
		return result, fmt.Errorf("decode free space on model PVC: %w", err)
	}
	// The download may have left less than a single write buffer available.
	if result.FreeBytes > 4*1024*1024 {
		return result, fmt.Errorf("candidate reported ENOSPC with %d bytes available on the old Pod's model PVC", result.FreeBytes)
	}
	if err := assertPVCModelEmbedding(ctx, target, pvcRollbackOld); err != nil {
		return result, fmt.Errorf("old inference with full model PVC: %w", err)
	}
	if err := samplePVCService(ctx, probe, release, pvcRollbackOld.generation); err != nil {
		return result, err
	}
	_, endpoints, err := pvcModelPods(ctx, client, release)
	if err != nil {
		return result, err
	}
	if len(endpoints) != 1 || !endpoints[oldPod.UID] {
		return result, errors.New("old Pod was not the sole Ready endpoint across the full-PVC traffic sample")
	}
	result.Requests = pvcRollbackSamples
	return result, nil
}

func pvcModelHasENOSPC(ctx context.Context, client *kubernetes.Clientset, pod corev1.Pod) bool {
	lines := int64(250)
	for _, previous := range []bool{false, true} {
		raw, err := client.CoreV1().Pods(pod.Namespace).GetLogs(pod.Name, &corev1.PodLogOptions{
			Container: pvcRollbackContainer, Previous: previous, TailLines: &lines,
		}).DoRaw(ctx)
		if err == nil {
			log := strings.ToLower(string(raw))
			if strings.Contains(log, "no space left on device") || strings.Contains(log, "enospc") || strings.Contains(log, "[errno 28]") {
				return true
			}
		}
	}
	return false
}
