package controllers

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/intstr"
	coreclient "k8s.io/client-go/kubernetes/typed/core/v1"
	"k8s.io/client-go/rest"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func TestStandaloneMigration(t *testing.T) {
	for _, interrupted := range []bool{false, true} {
		name := "old deployment"
		if interrupted {
			name = "already interrupted"
		}
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			r, sr := deploymentConfigTestRouter(t)
			sr.UID, sr.Generation = "router-uid", 11
			sr.Spec.Image.Repository, sr.Spec.Image.Tag = "test/router", "legacy"
			sr.Spec.ReadinessProbe = &vllmv1alpha1.ProbeSpec{Enabled: ptr.To(false)}
			sr.Spec.Resources.Limits = corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}
			sr.Spec.ImagePullSecrets = []corev1.LocalObjectReference{{Name: "private-registry"}}
			sr.Finalizers = []string{SemanticRouterFinalizer}
			sr.Status.Conditions = []metav1.Condition{{Type: "Available", Status: metav1.ConditionTrue}}
			dep := r.generateDeployment(sr, GatewayModeStandalone)
			dep.UID, dep.Generation = "workload-uid", 3
			dep.Status = appsv1.DeploymentStatus{Replicas: 1, ReadyReplicas: 1, UpdatedReplicas: 1, ObservedGeneration: 3}
			legacy := dep.Spec.Template.DeepCopy()
			legacy.Spec.Containers[0].Args = nil
			legacy.Spec.Containers = append(legacy.Spec.Containers, corev1.Container{
				Name:  "envoy-proxy",
				Ports: []corev1.ContainerPort{{Name: "envoy-http", ContainerPort: 8801}},
			})
			rs := &appsv1.ReplicaSet{
				ObjectMeta: metav1.ObjectMeta{Name: "legacy", Namespace: sr.Namespace, Labels: semanticRouterLabels(sr)},
				Spec:       appsv1.ReplicaSetSpec{Template: *legacy.DeepCopy(), Replicas: ptr.To[int32](1)},
				Status:     appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
			}
			svc := r.generateService(sr, GatewayModeStandalone)
			if interrupted {
				dep.Status.Replicas = 2
				svc.Spec.Ports[0].TargetPort = intstr.FromString(DefaultListenerName)
			} else {
				dep.Spec.Template = *legacy.DeepCopy()
				svc.Spec.Ports[0].Name = "envoy-http"
			}
			if !interrupted {
				sr.Spec.Service.Type = corev1.ServiceTypeNodePort
				svc.Spec.Type = corev1.ServiceTypeNodePort
				svc.Spec.Ports[0].NodePort = 30801
			}
			previousPortName := svc.Spec.Ports[0].Name
			cm := &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
				Data:       map[string]string{"config.yaml": "original"},
			}
			for _, obj := range []client.Object{dep, svc, cm} {
				if err := controllerutil.SetControllerReference(sr, obj, r.Scheme); err != nil {
					t.Fatal(err)
				}
			}
			if err := controllerutil.SetControllerReference(dep, rs, r.Scheme); err != nil {
				t.Fatal(err)
			}
			api := fake.NewClientBuilder().WithScheme(r.Scheme).WithStatusSubresource(sr).WithObjects(sr, dep, rs, svc, cm).Build()
			r.migrationReader = api
			quotaExhausted := true
			r.Client = interceptor.NewClient(api, interceptor.Funcs{
				Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
					if _, ok := obj.(*corev1.Pod); ok {
						t.Fatal("migration Pod read used the cached client")
					}
					return c.Get(ctx, key, obj, opts...)
				},
				List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
					if _, ok := list.(*appsv1.ReplicaSetList); ok {
						t.Fatal("migration ReplicaSet read used the cached client")
					}
					return c.List(ctx, list, opts...)
				},
				Create: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.CreateOption) error {
					if _, ok := obj.(*corev1.Pod); ok && quotaExhausted {
						return apierrors.NewForbidden(corev1.Resource("pods"), obj.GetName(), errors.New("exceeded quota: compute-resources"))
					}
					return c.Create(ctx, obj, opts...)
				},
			})
			key := client.ObjectKeyFromObject(sr)
			reconcile := func() ctrl.Result {
				t.Helper()
				result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
				if err != nil {
					t.Fatal(err)
				}
				return result
			}
			get := func(obj client.Object, k client.ObjectKey) {
				t.Helper()
				if err := api.Get(ctx, k, obj); err != nil {
					t.Fatal(err)
				}
			}
			check := &corev1.Pod{}
			probeKey := migrationProbeKey(sr)

			originalTemplate := dep.Spec.Template.DeepCopy()
			if got := reconcile().RequeueAfter; got != time.Minute {
				t.Fatalf("quota rejection retry = %s, want 1m", got)
			}
			get(sr, key)
			progress := meta.FindStatusCondition(sr.Status.Conditions, "Progressing")
			if sr.Status.Phase != "Blocked" || !meta.IsStatusConditionTrue(sr.Status.Conditions, "Available") ||
				progress == nil || progress.Status != metav1.ConditionFalse || progress.Reason != "RouterImageCheckRejected" ||
				!strings.Contains(progress.Message, "exceeded quota: compute-resources") {
				t.Fatalf("quota rejection status: %+v", sr.Status)
			}
			get(dep, key)
			if !reflect.DeepEqual(dep.Spec.Template, *originalTemplate) {
				t.Fatal("changed the Deployment before validating the Router image")
			}
			get(svc, key)
			if svc.Spec.Ports[0].TargetPort != intstr.FromInt(8801) || svc.Spec.Ports[0].Name != previousPortName {
				t.Fatal("legacy inference Service unreachable after quota rejection")
			}

			quotaExhausted = false
			if got := reconcile().RequeueAfter; got != 5*time.Second {
				t.Fatalf("new check retry = %s, want 5s", got)
			}
			get(check, probeKey)
			if len(check.Labels) != 0 || check.Spec.RestartPolicy != corev1.RestartPolicyNever ||
				!reflect.DeepEqual(check.Spec.ImagePullSecrets, sr.Spec.ImagePullSecrets) ||
				!reflect.DeepEqual(check.Spec.Containers[0].Args, []string{"-gateway=standalone", "-listener-address=0.0.0.0", "-help"}) {
				t.Fatalf("unexpected image check: %+v", check.Spec)
			}
			resources := check.Spec.Containers[0].Resources
			if len(resources.Requests) != 2 || resources.Requests.Cpu().Cmp(resource.MustParse("10m")) != 0 ||
				resources.Requests.Memory().Cmp(resource.MustParse("32Mi")) != 0 ||
				len(resources.Limits) != 2 || resources.Limits.Cpu().Cmp(resource.MustParse("100m")) != 0 ||
				resources.Limits.Memory().Cmp(resource.MustParse("64Mi")) != 0 {
				t.Fatalf("unexpected check container resources: %+v", resources)
			}
			get(svc, key)
			if svc.Spec.Ports[0].TargetPort != intstr.FromInt(8801) || svc.Spec.Ports[0].Name != previousPortName {
				t.Fatal("legacy inference Service unreachable before image check")
			}
			check.Status.ContainerStatuses = []corev1.ContainerStatus{{
				Name: "check", State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ContainerCreating"}},
			}}
			if err := r.Status().Update(ctx, check); err != nil {
				t.Fatal(err)
			}
			if got := reconcile().RequeueAfter; got != 5*time.Second {
				t.Fatalf("container creation retry = %s, want 5s", got)
			}

			get(check, probeKey)
			check.Status.ContainerStatuses[0].State.Waiting.Reason = "ImagePullBackOff"
			if err := r.Status().Update(ctx, check); err != nil {
				t.Fatal(err)
			}
			if got := reconcile().RequeueAfter; got != time.Minute {
				t.Fatalf("pull failure retry = %s, want 1m", got)
			}
			get(sr, key)
			progress = meta.FindStatusCondition(sr.Status.Conditions, "Progressing")
			if progress == nil || progress.Reason != "RouterImageCheckPending" || !strings.Contains(progress.Message, "ImagePullBackOff") {
				t.Fatalf("pull failure: %+v", progress)
			}
			finish := func(exit int32, message string) {
				t.Helper()
				get(check, probeKey)
				check.Status.Phase = corev1.PodSucceeded
				if exit != 0 {
					check.Status.Phase = corev1.PodFailed
				}
				check.Status.ContainerStatuses = []corev1.ContainerStatus{{
					Name: "check", State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: exit, Message: message}},
				}}
				if err := r.Status().Update(ctx, check); err != nil {
					t.Fatal(err)
				}
				reconcile()
			}
			finish(2, "flag provided but not defined: -gateway\nUsage of router:")
			reconcile()
			get(sr, key)
			progress = meta.FindStatusCondition(sr.Status.Conditions, "Progressing")
			if sr.Status.Phase != "Blocked" || !meta.IsStatusConditionTrue(sr.Status.Conditions, "Available") ||
				progress == nil || progress.Status != metav1.ConditionFalse || progress.Reason != incompatibleRouterImage ||
				progress.ObservedGeneration != sr.Generation {
				t.Fatalf("blocked status: %+v", sr.Status)
			}
			get(dep, key)
			if !reflect.DeepEqual(dep.Spec.Template, *legacy) {
				t.Fatal("expected the serving sidecar template")
			}
			get(cm, client.ObjectKeyFromObject(cm))
			if cm.Data["config.yaml"] != "original" {
				t.Fatal("overwrote the serving Router configuration")
			}
			sr.Spec.Image.Tag = "compatible"
			sr.Generation++
			if err := r.Update(ctx, sr); err != nil {
				t.Fatal(err)
			}
			if got := reconcile().RequeueAfter; got != 5*time.Second {
				t.Fatalf("probe deletion retry = %s, want 5s", got)
			}
			if err := api.Get(ctx, probeKey, check); !apierrors.IsNotFound(err) {
				t.Fatalf("expected the check for the old image to be removed, got %v", err)
			}
			if got := reconcile().RequeueAfter; got != 5*time.Second {
				t.Fatalf("replacement check retry = %s, want 5s", got)
			}
			get(check, probeKey)
			if check.Spec.Containers[0].Image != "test/router:compatible" {
				t.Fatal("checked the wrong image")
			}
			finish(0, "")
			get(dep, key)
			router := dep.Spec.Template.Spec.Containers[0]
			rolling := dep.Spec.Strategy.RollingUpdate
			if dep.Spec.MinReadySeconds == 0 || rolling == nil || rolling.MaxUnavailable == nil || rolling.MaxUnavailable.IntValue() != 0 {
				t.Fatalf("legacy replicas can retire before the replacement is available: %+v", dep.Spec.Strategy)
			}
			if len(dep.Spec.Template.Spec.Containers) != 1 || router.Image != "test/router:compatible" ||
				router.ReadinessProbe == nil || router.ReadinessProbe.HTTPGet == nil || router.ReadinessProbe.HTTPGet.Path != "/ready" {
				t.Fatalf("unsafe replacement: %+v", router)
			}
			if err := r.Delete(ctx, rs); err != nil {
				t.Fatal(err)
			}
			dep.Status = appsv1.DeploymentStatus{ObservedGeneration: dep.Generation, Replicas: 1, UpdatedReplicas: 1, ReadyReplicas: 1, AvailableReplicas: 1}
			if err := r.Status().Update(ctx, dep); err != nil {
				t.Fatal(err)
			}
			template := dep.Spec.Template.DeepCopy()
			reconcile()
			get(dep, key)
			get(sr, key)
			if sr.Status.Phase != "Running" || !reflect.DeepEqual(dep.Spec.Template, *template) {
				t.Fatalf("unexpected rollout after recovery: phase %s", sr.Status.Phase)
			}
			get(svc, key)
			if svc.Spec.Ports[0].Name != previousPortName || !interrupted && svc.Spec.Ports[0].NodePort != 30801 {
				t.Fatalf("inference port changed at cutover: %+v", svc.Spec.Ports[0])
			}
			if err := api.Get(ctx, probeKey, check); !apierrors.IsNotFound(err) {
				t.Fatalf("image check still exists: %v", err)
			}
		})
	}
}

func TestMigrationProbePreservesNodePlacement(t *testing.T) {
	r, sr := deploymentConfigTestRouter(t)
	sr.Spec.NodeSelector = map[string]string{"pool": "router"}
	sr.Spec.Tolerations = []corev1.Toleration{{Key: "dedicated", Operator: corev1.TolerationOpExists}}
	term := corev1.PodAffinityTerm{
		LabelSelector: &metav1.LabelSelector{MatchLabels: semanticRouterLabels(sr)},
		TopologyKey:   corev1.LabelHostname,
	}
	sr.Spec.Affinity = &corev1.Affinity{
		NodeAffinity: &corev1.NodeAffinity{RequiredDuringSchedulingIgnoredDuringExecution: &corev1.NodeSelector{
			NodeSelectorTerms: []corev1.NodeSelectorTerm{{MatchExpressions: []corev1.NodeSelectorRequirement{{
				Key: "kubernetes.io/arch", Operator: corev1.NodeSelectorOpIn, Values: []string{"amd64"},
			}}}},
		}},
		PodAffinity:     &corev1.PodAffinity{RequiredDuringSchedulingIgnoredDuringExecution: []corev1.PodAffinityTerm{term}},
		PodAntiAffinity: &corev1.PodAntiAffinity{RequiredDuringSchedulingIgnoredDuringExecution: []corev1.PodAffinityTerm{term}},
	}

	pod, err := r.migrationProbe(sr)
	if err != nil {
		t.Fatal(err)
	}
	wantAffinity := &corev1.Affinity{NodeAffinity: sr.Spec.Affinity.NodeAffinity}
	if !reflect.DeepEqual(pod.Spec.Affinity, wantAffinity) ||
		!reflect.DeepEqual(pod.Spec.NodeSelector, sr.Spec.NodeSelector) ||
		!reflect.DeepEqual(pod.Spec.Tolerations, sr.Spec.Tolerations) {
		t.Fatalf("unexpected probe placement: affinity=%+v, selector=%v, tolerations=%v",
			pod.Spec.Affinity, pod.Spec.NodeSelector, pod.Spec.Tolerations)
	}
}

func TestMigrationCheckExitCodeTwo(t *testing.T) {
	for _, tc := range []struct {
		name, line, reason string
		logStatus          int
		stale              bool
	}{
		{name: "unsupported flag", line: "flag provided but not defined: -listener-address", reason: incompatibleRouterImage},
		{name: "other startup failure", line: "entrypoint: configuration error", reason: "RouterImageCheckFailed"},
		{name: "logs not found", reason: "RouterImageCheckFailed", logStatus: http.StatusNotFound, stale: true},
		{name: "logs bad request", reason: "RouterImageCheckFailed", logStatus: http.StatusBadRequest, stale: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.URL.Path != "/api/v1/namespaces/default/pods/probe/log" || req.URL.Query().Get("container") != "check" {
					t.Errorf("unexpected log source %s", req.URL)
				}
				if tc.logStatus != 0 {
					http.Error(w, "container logs unavailable", tc.logStatus)
					return
				}
				fmt.Fprintln(w, tc.line)
			}))
			defer server.Close()
			pods, err := coreclient.NewForConfig(&rest.Config{Host: server.URL})
			if err != nil {
				t.Fatal(err)
			}
			pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "probe", Namespace: "default", CreationTimestamp: metav1.Now()}}
			if tc.stale {
				pod.CreationTimestamp = metav1.NewTime(time.Now().Add(-6 * time.Minute))
			}
			pod.Status = corev1.PodStatus{
				Phase: corev1.PodFailed,
				ContainerStatuses: []corev1.ContainerStatus{{
					Name:  "check",
					State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 2, Message: "end of usage text"}},
				}},
			}
			r, _ := deploymentConfigTestRouter(t)
			r.probeLogs = pods
			r.Client = fake.NewClientBuilder().WithScheme(r.Scheme).WithObjects(pod).Build()
			got, approved, err := r.migrationProbeResult(t.Context(), pod, "pinned", metav1.Condition{Status: metav1.ConditionTrue})
			if err != nil || approved || got.Reason != tc.reason {
				t.Fatalf("approved=%v, condition=%+v, err=%v", approved, got, err)
			}
			err = r.Get(t.Context(), client.ObjectKeyFromObject(pod), &corev1.Pod{})
			if tc.stale && !apierrors.IsNotFound(err) || !tc.stale && err != nil {
				t.Fatalf("unexpected Pod state after checking logs: %v", err)
			}
		})
	}
}
