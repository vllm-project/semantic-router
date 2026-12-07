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
	existing := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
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
	container := got.Spec.Template.Spec.Containers[0]
	if len(container.Args) == 0 || container.Args[0] != "-gateway=standalone" {
		t.Fatalf("mode switch did not apply standalone args: %v", container.Args)
	}
	if container.ReadinessProbe == nil || container.ReadinessProbe.HTTPGet == nil ||
		container.ReadinessProbe.HTTPGet.Port.StrVal != DefaultListenerName {
		t.Fatalf("mode switch did not apply the standalone HTTP readiness probe: %+v", container.ReadinessProbe)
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
