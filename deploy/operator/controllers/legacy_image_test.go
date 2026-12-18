/*
Copyright 2026 vLLM Semantic Router Contributors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package controllers

import (
	"context"
	"reflect"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func newOperatorTestScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	s := runtime.NewScheme()
	if err := scheme.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	return s
}

// TestPinnedLegacyImageDefersStandaloneArgs covers issue #7485: an Operator
// upgrade that switches to standalone mode must not pass -gateway=standalone to
// a pinned Router image that predates the flag. The existing Pod stays ready
// and the Service keeps its inference endpoint until the image is updated.
func TestPinnedLegacyImageDefersStandaloneArgs(t *testing.T) {
	legacyImage := "example.test/router:legacy"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage, Tag: ""},
		},
	}

	// The running Deployment came from the pre-standalone Operator: no
	// -gateway= flag at all, an Envoy sidecar serving 8801, and gRPC/TCP
	// probes on the Router. All of it must survive until the image is updated.
	legacyArgs := []string{"-config=/etc/config.yaml"}
	legacyReady := &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
		GRPC: &corev1.GRPCAction{Port: DefaultGRPCPort},
	}}
	legacyLive := &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
		TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt(int(DefaultGRPCPort))},
	}}
	envoySidecar := corev1.Container{
		Name:  "envoy-proxy",
		Image: "envoyproxy/envoy:v1.35.3",
		Ports: []corev1.ContainerPort{{Name: "envoy-http", ContainerPort: DefaultListenerPort}},
		ReadinessProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
			TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt(int(DefaultListenerPort))},
		}},
	}
	existing := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:           "semantic-router",
						Image:          legacyImage,
						Args:           legacyArgs,
						ReadinessProbe: legacyReady,
						LivenessProbe:  legacyLive,
					}, envoySidecar},
				},
			},
		},
	}

	s := newOperatorTestScheme(t)
	config := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
	}
	srClient := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, existing, config).Build()
	r := &SemanticRouterReconciler{Client: srClient, Scheme: s}

	if err := r.reconcileDeployment(context.Background(), sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}

	got := &appsv1.Deployment{}
	if err := r.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	args := got.Spec.Template.Spec.Containers[0].Args
	for _, arg := range args {
		if arg == "-gateway=standalone" {
			t.Fatalf("pinned legacy image received -gateway=standalone: %v", args)
		}
	}
	if len(args) != len(legacyArgs) || args[0] != legacyArgs[0] {
		t.Fatalf("legacy args not preserved: got %v, want %v", args, legacyArgs)
	}

	containers := got.Spec.Template.Spec.Containers
	if len(containers) != 2 {
		t.Fatalf("the Envoy sidecar was dropped: got %d containers, want 2", len(containers))
	}
	if !reflect.DeepEqual(containers[1], envoySidecar) {
		t.Fatalf("Envoy sidecar changed:\n got %+v\nwant %+v", containers[1], envoySidecar)
	}
	if !reflect.DeepEqual(containers[0].ReadinessProbe, legacyReady) ||
		!reflect.DeepEqual(containers[0].LivenessProbe, legacyLive) {
		t.Fatalf("legacy Router probes were replaced with standalone HTTP probes: readiness=%+v liveness=%+v",
			containers[0].ReadinessProbe, containers[0].LivenessProbe)
	}
}

// TestStandaloneArgsAppliedAfterImageUpdate verifies the migration completes
// once the pinned image is updated to one that can serve standalone mode.
func TestStandaloneArgsAppliedAfterImageUpdate(t *testing.T) {
	legacyImage := "example.test/router:legacy"
	newImage := "example.test/router:standalone"
	enabled := true
	probe := &vllmv1alpha1.ProbeSpec{Enabled: &enabled}
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image:          vllmv1alpha1.ImageSpec{Repository: newImage, Tag: ""},
			StartupProbe:   probe,
			LivenessProbe:  probe,
			ReadinessProbe: probe,
		},
	}
	existing := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  []string{"-config=/etc/config.yaml"},
					}},
				},
			},
		},
	}
	s := newOperatorTestScheme(t)
	r := &SemanticRouterReconciler{
		Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr, existing, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build(),
		Scheme: s,
	}
	if err := r.reconcileDeployment(context.Background(), sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	got := &appsv1.Deployment{}
	if err := r.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	containers := got.Spec.Template.Spec.Containers
	if len(containers) != 1 || len(containers[0].Args) == 0 || containers[0].Args[0] != "-gateway=standalone" {
		t.Fatalf("standalone Pod template not applied after image update: %+v", containers)
	}
	if containers[0].ReadinessProbe == nil || containers[0].ReadinessProbe.HTTPGet == nil ||
		containers[0].ReadinessProbe.HTTPGet.Port.StrVal != DefaultListenerName {
		t.Fatalf("standalone HTTP readiness probe not applied after image update: %+v", containers[0].ReadinessProbe)
	}
}

// TestExistingRefModeSwitchAppliesStandaloneTemplate covers the distinction
// reviewer asked for: a current image in gateway-integration mode already runs
// with -gateway=extproc. Removing gateway.existingRef is a mode switch, not a
// legacy-image upgrade, so the standalone args and HTTP probes must be applied
// even though the image is unchanged.
func TestExistingRefModeSwitchAppliesStandaloneTemplate(t *testing.T) {
	image := "example.test/router:current"
	enabled := true
	probe := &vllmv1alpha1.ProbeSpec{Enabled: &enabled}
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image:          vllmv1alpha1.ImageSpec{Repository: image, Tag: ""},
			StartupProbe:   probe,
			LivenessProbe:  probe,
			ReadinessProbe: probe,
		},
	}
	labels := semanticRouterLabels(sr)
	existing := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("deploy-uid")},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: image,
						Args:  []string{"-gateway=extproc"},
						ReadinessProbe: &corev1.Probe{ProbeHandler: corev1.ProbeHandler{
							GRPC: &corev1.GRPCAction{Port: DefaultGRPCPort},
						}},
					}},
				},
			},
		},
	}
	// A ready ReplicaSet from before the mode switch still runs the same image
	// without a -gateway flag. It must not be restored: removing existingRef is
	// a deliberate switch to standalone, not a legacy-image upgrade.
	legacyReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-legacy", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name:  "semantic-router",
				Image: image,
				Args:  []string{"-config=/etc/config.yaml"},
			}}},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	// The integration-mode ReplicaSet is ready, so the image did run the
	// extproc template and removing existingRef is a confirmed switch.
	gatewayReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-gateway", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name:  "semantic-router",
				Image: image,
				Args:  []string{"-gateway=extproc"},
			}}},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	s := newOperatorTestScheme(t)
	for _, rs := range []*appsv1.ReplicaSet{legacyReplicaSet, gatewayReplicaSet} {
		if err := controllerutil.SetControllerReference(existing, rs, s); err != nil {
			t.Fatal(err)
		}
	}
	r := &SemanticRouterReconciler{
		Client: fake.NewClientBuilder().WithScheme(s).WithObjects(sr, existing, legacyReplicaSet, gatewayReplicaSet, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build(),
		Scheme: s,
	}
	if err := r.reconcileDeployment(context.Background(), sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	got := &appsv1.Deployment{}
	if err := r.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	container := got.Spec.Template.Spec.Containers[0]
	if len(container.Args) == 0 || container.Args[0] != "-gateway=standalone" {
		t.Fatalf("mode switch did not apply standalone args: %v", container.Args)
	}
	if container.ReadinessProbe == nil || container.ReadinessProbe.HTTPGet == nil ||
		container.ReadinessProbe.HTTPGet.Port.StrVal != DefaultListenerName {
		t.Fatalf("mode switch did not apply the standalone HTTP readiness probe: %+v", container.ReadinessProbe)
	}
	if got.Annotations[standaloneRequestedAnnotation] != image {
		t.Fatalf("mode switch was not recorded for image %q on the Deployment: %v", image, got.Annotations)
	}

	// The next reconcile sees the standalone template and the same ready legacy
	// ReplicaSet. The deliberate switch must stick instead of being mistaken for
	// a failed upgrade and reverted.
	if err := r.reconcileDeployment(context.Background(), sr, GatewayModeStandalone); err != nil {
		t.Fatalf("second reconcileDeployment: %v", err)
	}
	got = &appsv1.Deployment{}
	if err := r.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	container = got.Spec.Template.Spec.Containers[0]
	if len(container.Args) == 0 || container.Args[0] != "-gateway=standalone" {
		t.Fatalf("second reconcile reverted the mode switch: %v", container.Args)
	}
	if container.ReadinessProbe == nil || container.ReadinessProbe.HTTPGet == nil {
		t.Fatalf("second reconcile reverted the standalone readiness probe: %+v", container.ReadinessProbe)
	}
}

// TestFailedGatewayRolloutWithPinnedLegacyImageRestoresLegacyTemplate covers
// the review follow-up on #7785: an integration-mode template on a pinned
// legacy image never becomes ready. Removing existingRef must not count as a
// deliberate switch while no Pod runs that template, or the Operator would
// stop restoring the still-ready legacy ReplicaSet.
func TestFailedGatewayRolloutWithPinnedLegacyImageRestoresLegacyTemplate(t *testing.T) {
	ctx := context.Background()
	legacyImage := "example.test/router:legacy"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage},
		},
	}
	labels := semanticRouterLabels(sr)
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("deploy-uid")},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  []string{"-gateway=extproc"},
					}},
				},
			},
		},
	}
	legacyTemplate := corev1.PodTemplateSpec{
		ObjectMeta: metav1.ObjectMeta{Labels: labels},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{
				{Name: "semantic-router", Image: legacyImage, Args: []string{"-config=/etc/config.yaml"}},
				{Name: "envoy-proxy", Image: "envoyproxy/envoy:v1.35.3"},
			},
		},
	}
	legacyReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-legacy", Namespace: sr.Namespace, Labels: labels},
		Spec:       appsv1.ReplicaSetSpec{Template: legacyTemplate},
		Status:     appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	// The extproc template never became ready on the pinned legacy image.
	gatewayReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-gateway", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name:  "semantic-router",
				Image: legacyImage,
				Args:  []string{"-gateway=extproc"},
			}}},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 0},
	}
	s := newOperatorTestScheme(t)
	for _, rs := range []*appsv1.ReplicaSet{legacyReplicaSet, gatewayReplicaSet} {
		if err := controllerutil.SetControllerReference(deployment, rs, s); err != nil {
			t.Fatal(err)
		}
	}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(sr, deployment, legacyReplicaSet, gatewayReplicaSet, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileDeployment(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	got := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	containers := got.Spec.Template.Spec.Containers
	if len(containers) != 2 || containers[1].Name != "envoy-proxy" {
		t.Fatalf("ready legacy template was not restored: %+v", containers)
	}
	for _, arg := range containers[0].Args {
		if arg == "-gateway=standalone" {
			t.Fatalf("standalone args were applied to a pinned legacy image: %v", containers[0].Args)
		}
	}
	if got.Annotations[standaloneRequestedAnnotation] == legacyImage {
		t.Fatalf("failed gateway rollout was recorded as a deliberate switch: %v", got.Annotations)
	}
}

// TestMixedImageGatewayRolloutDoesNotConfirmSwitch covers the review follow-up
// on #7785: a ready integration-mode ReplicaSet left over from a previous image
// proves nothing about the pinned legacy image. Removing existingRef must still
// restore the ready legacy ReplicaSet of the pinned image.
func TestMixedImageGatewayRolloutDoesNotConfirmSwitch(t *testing.T) {
	ctx := context.Background()
	legacyImage := "example.test/router:legacy"
	previousImage := "example.test/router:current"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage},
		},
	}
	labels := semanticRouterLabels(sr)
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("deploy-uid")},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  []string{"-gateway=extproc"},
					}},
				},
			},
		},
	}
	legacyTemplate := corev1.PodTemplateSpec{
		ObjectMeta: metav1.ObjectMeta{Labels: labels},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{
				{Name: "semantic-router", Image: legacyImage, Args: []string{"-config=/etc/config.yaml"}},
				{Name: "envoy-proxy", Image: "envoyproxy/envoy:v1.35.3"},
			},
		},
	}
	legacyReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-legacy", Namespace: sr.Namespace, Labels: labels},
		Spec:       appsv1.ReplicaSetSpec{Template: legacyTemplate},
		Status:     appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	// This integration-mode ReplicaSet became ready on the previous image. It
	// says nothing about whether the pinned legacy image can run that template.
	gatewayReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-gateway", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{Containers: []corev1.Container{{
				Name:  "semantic-router",
				Image: previousImage,
				Args:  []string{"-gateway=extproc"},
			}}},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	s := newOperatorTestScheme(t)
	for _, rs := range []*appsv1.ReplicaSet{legacyReplicaSet, gatewayReplicaSet} {
		if err := controllerutil.SetControllerReference(deployment, rs, s); err != nil {
			t.Fatal(err)
		}
	}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(sr, deployment, legacyReplicaSet, gatewayReplicaSet, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileDeployment(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	got := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	containers := got.Spec.Template.Spec.Containers
	if len(containers) != 2 || containers[1].Name != "envoy-proxy" {
		t.Fatalf("ready legacy template of the pinned image was not restored: %+v", containers)
	}
	for _, arg := range containers[0].Args {
		if arg == "-gateway=standalone" {
			t.Fatalf("standalone args were applied to a pinned legacy image: %v", containers[0].Args)
		}
	}
	if got.Annotations[standaloneRequestedAnnotation] == legacyImage {
		t.Fatalf("a previous image's gateway rollout was recorded as a deliberate switch: %v", got.Annotations)
	}
}

// TestImageChangeAfterConfirmedSwitchRestoresReadyLegacyReplicaSet covers the
// review follow-up on #7785: the switch marker belongs to the image that made
// the switch. Rolling spec.image back to a legacy image must fall back to that
// image's ready legacy ReplicaSet instead of stalling on the standalone
// template.
func TestImageChangeAfterConfirmedSwitchRestoresReadyLegacyReplicaSet(t *testing.T) {
	ctx := context.Background()
	legacyImage := "example.test/router:legacy"
	confirmedImage := "example.test/router:confirmed"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage},
		},
	}
	labels := semanticRouterLabels(sr)
	// The switch was confirmed on confirmedImage; spec.image has since been
	// rolled back to the legacy image, whose Pods still run the old template.
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:        sr.Name,
			Namespace:   sr.Namespace,
			UID:         types.UID("deploy-uid"),
			Annotations: map[string]string{standaloneRequestedAnnotation: confirmedImage},
		},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  []string{"-gateway=standalone"},
					}},
				},
			},
		},
	}
	legacyReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-legacy", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{
				Containers: []corev1.Container{
					{Name: "semantic-router", Image: legacyImage, Args: []string{"-config=/etc/config.yaml"}},
					{Name: "envoy-proxy", Image: "envoyproxy/envoy:v1.35.3"},
				},
			},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	s := newOperatorTestScheme(t)
	if err := controllerutil.SetControllerReference(deployment, legacyReplicaSet, s); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(sr, deployment, legacyReplicaSet, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileDeployment(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	got := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	containers := got.Spec.Template.Spec.Containers
	if len(containers) != 2 || containers[1].Name != "envoy-proxy" {
		t.Fatalf("ready legacy template of the rolled-back image was not restored: %+v", containers)
	}
	for _, arg := range containers[0].Args {
		if arg == "-gateway=standalone" {
			t.Fatalf("standalone args were applied to the rolled-back legacy image: %v", containers[0].Args)
		}
	}
	if got.Annotations[standaloneRequestedAnnotation] == confirmedImage {
		t.Fatalf("a switch confirmed for another image still suppressed the fallback: %v", got.Annotations)
	}
}

// TestFirstReconcileAfterImageRollbackRestoresReadyLegacyReplicaSet covers the
// review follow-up on #7785: right after spec.image is rolled back, the
// Deployment template still runs the newer image. The first reconcile must
// already restore the ready legacy Pod spec of the requested image, not start a
// standalone rollout that the legacy image cannot serve.
func TestFirstReconcileAfterImageRollbackRestoresReadyLegacyReplicaSet(t *testing.T) {
	ctx := context.Background()
	legacyImage := "example.test/router:legacy"
	confirmedImage := "example.test/router:confirmed"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage},
		},
	}
	labels := semanticRouterLabels(sr)
	// spec.image was rolled back, but the Deployment still carries the newer
	// image's standalone template and the marker of its confirmed switch.
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:        sr.Name,
			Namespace:   sr.Namespace,
			UID:         types.UID("deploy-uid"),
			Annotations: map[string]string{standaloneRequestedAnnotation: confirmedImage},
		},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: confirmedImage,
						Args:  []string{"-gateway=standalone"},
					}},
				},
			},
		},
	}
	legacyReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-legacy", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{
				Containers: []corev1.Container{
					{Name: "semantic-router", Image: legacyImage, Args: []string{"-config=/etc/config.yaml"}},
					{Name: "envoy-proxy", Image: "envoyproxy/envoy:v1.35.3"},
				},
			},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	s := newOperatorTestScheme(t)
	if err := controllerutil.SetControllerReference(deployment, legacyReplicaSet, s); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(sr, deployment, legacyReplicaSet, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileDeployment(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	got := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	containers := got.Spec.Template.Spec.Containers
	if len(containers) != 2 || containers[1].Name != "envoy-proxy" {
		t.Fatalf("first reconcile did not restore the full legacy Pod spec: %+v", containers)
	}
	if containers[0].Image != legacyImage {
		t.Fatalf("first reconcile kept the newer image: %s", containers[0].Image)
	}
	for _, arg := range containers[0].Args {
		if arg == "-gateway=standalone" {
			t.Fatalf("standalone args were applied to the rolled-back legacy image: %v", containers[0].Args)
		}
	}
	if got.Annotations[standaloneRequestedAnnotation] == confirmedImage {
		t.Fatalf("the rollback kept the marker of the newer image: %v", got.Annotations)
	}
}

// TestRetiredEnvoyConfigKeptWhileLegacyPodTemplateMountsIt covers the follow-up
// on issue #7485: while the Operator defers the standalone Pod template for a
// pinned legacy image, the running template still mounts the Envoy ConfigMap.
// Cleanup must keep that ConfigMap until the template no longer references it,
// otherwise replacement Pods and new replicas cannot start.
func TestRetiredEnvoyConfigKeptWhileLegacyPodTemplateMountsIt(t *testing.T) {
	ctx := context.Background()
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
	}
	configMapName := sr.Name + retiredEnvoyConfigSuffix

	legacyTemplate := corev1.PodTemplateSpec{Spec: corev1.PodSpec{
		Volumes: []corev1.Volume{{
			Name: "envoy-config",
			VolumeSource: corev1.VolumeSource{ConfigMap: &corev1.ConfigMapVolumeSource{
				LocalObjectReference: corev1.LocalObjectReference{Name: configMapName},
			}},
		}},
		Containers: []corev1.Container{{
			Name:  "semantic-router",
			Image: "example.test/router:legacy",
			Args:  []string{"-config=/etc/config.yaml"},
		}},
	}}
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:       sr.Name,
			Namespace:  sr.Namespace,
			Generation: 1,
		},
		Spec:   appsv1.DeploymentSpec{Template: legacyTemplate},
		Status: appsv1.DeploymentStatus{ObservedGeneration: 1, Replicas: 1, UpdatedReplicas: 1},
	}
	retired := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: configMapName, Namespace: sr.Namespace}}

	s := newOperatorTestScheme(t)
	if err := controllerutil.SetControllerReference(sr, retired, s); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment, retired).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.deleteRetiredEnvoyConfig(ctx, sr); err != nil {
		t.Fatalf("deleteRetiredEnvoyConfig() failed: %v", err)
	}
	if err := cl.Get(ctx, types.NamespacedName{Name: configMapName, Namespace: sr.Namespace}, &corev1.ConfigMap{}); err != nil {
		t.Fatalf("retired Envoy ConfigMap was removed while the legacy Pod template still mounts it: %v", err)
	}

	// Once the image is updated the template no longer references the ConfigMap
	// and cleanup may remove it.
	got := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	got.Spec.Template = corev1.PodTemplateSpec{Spec: corev1.PodSpec{
		Containers: []corev1.Container{{
			Name:  "semantic-router",
			Image: "example.test/router:standalone",
			Args:  []string{"-gateway=standalone"},
		}},
	}}
	if err := cl.Update(ctx, got); err != nil {
		t.Fatal(err)
	}

	if err := r.deleteRetiredEnvoyConfig(ctx, sr); err != nil {
		t.Fatalf("deleteRetiredEnvoyConfig() after template replacement failed: %v", err)
	}
	if err := cl.Get(ctx, types.NamespacedName{Name: configMapName, Namespace: sr.Namespace}, &corev1.ConfigMap{}); err == nil {
		t.Fatal("retired Envoy ConfigMap survived after the Pod template stopped referencing it")
	}
}

// TestDeferredLegacyTemplateKeepsRecreateStrategy covers the follow-up on
// issue #7485: disabling persistence in the CR must not drop the Recreate
// strategy while the deferred legacy Pod template still mounts the old
// ReadWriteOncePod claim. Otherwise a single-replica rollout stalls because the
// replacement Pod cannot attach the claim until the old Pod exits.
func TestDeferredLegacyTemplateKeepsRecreateStrategy(t *testing.T) {
	ctx := context.Background()
	legacyImage := "example.test/router:legacy"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage},
			// Persistence is disabled, so the desired standalone template has
			// no model volume; the deferred legacy template still mounts one.
		},
	}
	claimName := sr.Name + "-models"
	existing := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  []string{"-config=/etc/config.yaml"},
					}},
					Volumes: []corev1.Volume{{
						Name: "model-storage",
						VolumeSource: corev1.VolumeSource{
							PersistentVolumeClaim: &corev1.PersistentVolumeClaimVolumeSource{ClaimName: claimName},
						},
					}},
				},
			},
		},
	}
	claim := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: claimName, Namespace: sr.Namespace},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes: []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOncePod},
		},
	}
	s := newOperatorTestScheme(t)
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, existing, claim, &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
	}).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileDeployment(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}

	got := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatal(err)
	}
	if got.Spec.Strategy.Type != appsv1.RecreateDeploymentStrategyType {
		t.Fatalf("Deployment strategy = %q, want Recreate for the deferred ReadWriteOncePod claim", got.Spec.Strategy.Type)
	}
	if len(got.Spec.Template.Spec.Volumes) != 1 ||
		got.Spec.Template.Spec.Volumes[0].PersistentVolumeClaim == nil {
		t.Fatalf("deferred legacy model volume was lost: %+v", got.Spec.Template.Spec.Volumes)
	}
}

// TestRetryAfterStandaloneTemplateWrittenRevertsToLegacyReplicaSet covers the
// retry case on issue #7485: an earlier Operator release already wrote the
// incompatible standalone template, so the ready legacy Pods belong to the
// previous ReplicaSet. The reconciler must keep that template and target the
// numeric listener port, or the ready legacy Pod drops out of the Service
// endpoints while the new Pod cannot start.
func TestRetryAfterStandaloneTemplateWrittenRevertsToLegacyReplicaSet(t *testing.T) {
	ctx := context.Background()
	legacyImage := "example.test/router:legacy"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: legacyImage},
		},
	}
	labels := semanticRouterLabels(sr)

	// The Deployment was already overwritten with the standalone template that
	// a pinned legacy image cannot run.
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("deploy-uid")},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  []string{"-gateway=standalone"},
						Ports: []corev1.ContainerPort{{Name: DefaultListenerName, ContainerPort: DefaultListenerPort}},
					}},
				},
			},
		},
	}

	// The ready legacy Pods belong to the previous ReplicaSet.
	legacyTemplate := corev1.PodTemplateSpec{
		ObjectMeta: metav1.ObjectMeta{Labels: map[string]string{
			"app.kubernetes.io/name":     "semantic-router",
			"app.kubernetes.io/instance": sr.Name,
			"pod-template-hash":          "legacy",
		}},
		Spec: corev1.PodSpec{
			Containers: []corev1.Container{
				{
					Name:  "semantic-router",
					Image: legacyImage,
					Args:  []string{"-config=/etc/config.yaml"},
				},
				{
					Name:  "envoy-proxy",
					Image: "envoyproxy/envoy:v1.35.3",
					Ports: []corev1.ContainerPort{{Name: "envoy-http", ContainerPort: DefaultListenerPort}},
				},
			},
		},
	}
	replicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{
			Name:      sr.Name + "-legacy",
			Namespace: sr.Namespace,
			Labels:    legacyTemplate.Labels,
		},
		Spec:   appsv1.ReplicaSetSpec{Template: legacyTemplate},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}

	// An earlier Operator also wrote the standalone named port into the Service.
	service := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: corev1.ServiceSpec{
			Ports: []corev1.ServicePort{{
				Name:       DefaultListenerName,
				Port:       DefaultListenerPort,
				TargetPort: intstr.FromString(DefaultListenerName),
			}},
		},
	}

	s := newOperatorTestScheme(t)
	if err := controllerutil.SetControllerReference(deployment, replicaSet, s); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(sr, deployment, replicaSet, service, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-config", Namespace: sr.Namespace},
		}).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileDeployment(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileDeployment: %v", err)
	}
	if err := r.reconcileService(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileService: %v", err)
	}

	gotDeployment := &appsv1.Deployment{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, gotDeployment); err != nil {
		t.Fatal(err)
	}
	containers := gotDeployment.Spec.Template.Spec.Containers
	if len(containers) != 2 || containers[1].Name != "envoy-proxy" {
		t.Fatalf("ready legacy template was not restored: %+v", containers)
	}
	for _, arg := range containers[0].Args {
		if arg == "-gateway=standalone" {
			t.Fatalf("standalone args were re-applied to a pinned legacy image: %v", containers[0].Args)
		}
	}

	gotService := &corev1.Service{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, gotService); err != nil {
		t.Fatal(err)
	}
	var port *corev1.ServicePort
	for i := range gotService.Spec.Ports {
		if gotService.Spec.Ports[i].Port == DefaultListenerPort {
			port = &gotService.Spec.Ports[i]
			break
		}
	}
	if port == nil {
		t.Fatalf("inference port %d missing from the Service: %+v", DefaultListenerPort, gotService.Spec.Ports)
	}
	if port.TargetPort != intstr.FromInt32(DefaultListenerPort) {
		t.Fatalf("Service targetPort = %v, want the numeric listener port %d so the legacy Pod stays reachable",
			port.TargetPort, DefaultListenerPort)
	}

	// The numeric targetPort must match a port the restored template exposes.
	if !podTemplateExposesPortNumber(&gotDeployment.Spec.Template, DefaultListenerPort) {
		t.Fatalf("Service targetPort %d is not exposed by the restored legacy template", port.TargetPort.IntValue())
	}
}

// TestServiceKeepsNumericTargetWhileReadyLegacyPodsRemain covers the image
// update after a deferred migration: the Deployment already runs the standalone
// template, but the ready legacy Pods only expose "envoy-http" until their
// ReplicaSet scales down. The Service must keep targeting the numeric listener
// port through the rollout.
func TestServiceKeepsNumericTargetWhileReadyLegacyPodsRemain(t *testing.T) {
	ctx := context.Background()
	currentImage := "example.test/router:current"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: currentImage},
		},
	}
	labels := semanticRouterLabels(sr)
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("deploy-uid")},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name:  "semantic-router",
					Image: currentImage,
					Args:  []string{"-gateway=standalone"},
					Ports: []corev1.ContainerPort{{Name: DefaultListenerName, ContainerPort: DefaultListenerPort}},
				}}},
			},
		},
	}
	legacyReplicaSet := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name + "-legacy", Namespace: sr.Namespace, Labels: labels},
		Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{Labels: labels},
			Spec: corev1.PodSpec{Containers: []corev1.Container{
				{
					Name:  "semantic-router",
					Image: "example.test/router:legacy",
					Args:  []string{"-config=/etc/config.yaml"},
				},
				{
					Name:  "envoy-proxy",
					Image: "envoyproxy/envoy:v1.35.3",
					Ports: []corev1.ContainerPort{{Name: "envoy-http", ContainerPort: DefaultListenerPort}},
				},
			}},
		}},
		Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
	}
	service := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: corev1.ServiceSpec{
			Ports: []corev1.ServicePort{{
				Name:       DefaultListenerName,
				Port:       DefaultListenerPort,
				TargetPort: intstr.FromInt32(DefaultListenerPort),
			}},
		},
	}

	s := newOperatorTestScheme(t)
	if err := controllerutil.SetControllerReference(deployment, legacyReplicaSet, s); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment, legacyReplicaSet, service).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileService(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileService: %v", err)
	}
	gotService := &corev1.Service{}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, gotService); err != nil {
		t.Fatal(err)
	}
	port := servicePortByNumber(t, gotService, DefaultListenerPort)
	if port.TargetPort != intstr.FromInt32(DefaultListenerPort) {
		t.Fatalf("targetPort = %v during the rollout, want the numeric port %d",
			port.TargetPort, DefaultListenerPort)
	}

	// Once the legacy ReplicaSet scales down, the named target can take over.
	stored := &appsv1.ReplicaSet{}
	if err := cl.Get(ctx, types.NamespacedName{Name: legacyReplicaSet.Name, Namespace: sr.Namespace}, stored); err != nil {
		t.Fatal(err)
	}
	if err := cl.Delete(ctx, stored); err != nil {
		t.Fatal(err)
	}
	if err := r.reconcileService(ctx, sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileService after the rollout: %v", err)
	}
	if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, gotService); err != nil {
		t.Fatal(err)
	}
	port = servicePortByNumber(t, gotService, DefaultListenerPort)
	if port.TargetPort != intstr.FromString(DefaultListenerName) {
		t.Fatalf("targetPort = %v after the rollout, want the named port %q",
			port.TargetPort, DefaultListenerName)
	}
}

func servicePortByNumber(t *testing.T, svc *corev1.Service, number int32) *corev1.ServicePort {
	t.Helper()
	for i := range svc.Spec.Ports {
		if svc.Spec.Ports[i].Port == number {
			return &svc.Spec.Ports[i]
		}
	}
	t.Fatalf("port %d missing from the Service: %+v", number, svc.Spec.Ports)
	return nil
}

func podTemplateExposesPortNumber(template *corev1.PodTemplateSpec, number int32) bool {
	for i := range template.Spec.Containers {
		for _, port := range template.Spec.Containers[i].Ports {
			if port.ContainerPort == number {
				return true
			}
		}
	}
	return false
}

// TestRetiredEnvoyConfigKeptWhileProjectedVolumeMountsIt covers the follow-up
// on issue #7485 for projected volumes: cleanup must also see ConfigMap sources
// under volumes[].projected.sources[], or it deletes the ConfigMap while the
// Pod template still mounts it.
func TestRetiredEnvoyConfigKeptWhileProjectedVolumeMountsIt(t *testing.T) {
	ctx := context.Background()
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
	}
	configMapName := sr.Name + retiredEnvoyConfigSuffix

	template := corev1.PodTemplateSpec{Spec: corev1.PodSpec{
		Volumes: []corev1.Volume{{
			Name: "projected-envoy-config",
			VolumeSource: corev1.VolumeSource{Projected: &corev1.ProjectedVolumeSource{
				Sources: []corev1.VolumeProjection{{
					ConfigMap: &corev1.ConfigMapProjection{
						LocalObjectReference: corev1.LocalObjectReference{Name: configMapName},
					},
				}},
			}},
		}},
		Containers: []corev1.Container{{
			Name:  "semantic-router",
			Image: "example.test/router:legacy",
			Args:  []string{"-config=/etc/config.yaml"},
		}},
	}}
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, Generation: 1},
		Spec:       appsv1.DeploymentSpec{Template: template},
		Status:     appsv1.DeploymentStatus{ObservedGeneration: 1, Replicas: 1, UpdatedReplicas: 1},
	}
	retired := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: configMapName, Namespace: sr.Namespace}}

	s := newOperatorTestScheme(t)
	if err := controllerutil.SetControllerReference(sr, retired, s); err != nil {
		t.Fatal(err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment, retired).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.deleteRetiredEnvoyConfig(ctx, sr); err != nil {
		t.Fatalf("deleteRetiredEnvoyConfig() failed: %v", err)
	}
	if err := cl.Get(ctx, types.NamespacedName{Name: configMapName, Namespace: sr.Namespace}, &corev1.ConfigMap{}); err != nil {
		t.Fatalf("retired Envoy ConfigMap was removed while a projected volume still mounts it: %v", err)
	}
}
