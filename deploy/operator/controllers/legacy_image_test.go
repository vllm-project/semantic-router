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
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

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
	// -gateway=standalone arg and the same pinned image.
	legacyArgs := []string{"-config=/etc/config.yaml"}
	existing := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: appsv1.DeploymentSpec{
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					Containers: []corev1.Container{{
						Name:  "semantic-router",
						Image: legacyImage,
						Args:  legacyArgs,
					}},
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
}

// TestStandaloneArgsAppliedAfterImageUpdate verifies the migration completes
// once the pinned image is updated to one that can serve standalone mode.
func TestStandaloneArgsAppliedAfterImageUpdate(t *testing.T) {
	legacyImage := "example.test/router:legacy"
	newImage := "example.test/router:standalone"
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Image: vllmv1alpha1.ImageSpec{Repository: newImage, Tag: ""},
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
	args := got.Spec.Template.Spec.Containers[0].Args
	if len(args) == 0 || args[0] != "-gateway=standalone" {
		t.Fatalf("standalone args not applied after image update: %v", args)
	}
}
