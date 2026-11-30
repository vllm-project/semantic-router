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
	"strings"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	"github.com/go-logr/logr"
	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// A StorageClass provisions the model claim's volume, so it is only consulted
// where that claim is created. Retiring the class cannot take back a volume the
// claim already holds, and it must not stop reconciliation short of the
// Deployment update it was asked for (issue #7415).
func TestReconcileReachesTheDeploymentAfterTheModelStorageClassIsRetired(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	enabled := true
	openShift := false
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "sr", Namespace: "ns"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Persistence: vllmv1alpha1.PersistenceSpec{Enabled: &enabled, StorageClassName: "old-model-class"},
			Image:       vllmv1alpha1.ImageSpec{Repository: "ghcr.io/vllm-project/semantic-router/vllm-sr", Tag: "new"},
		},
	}
	// The managed claim is bound to a volume the retired class provisioned.
	claim := &corev1.PersistentVolumeClaim{
		ObjectMeta: metav1.ObjectMeta{Name: modelPVCName(sr), Namespace: sr.Namespace},
		Spec: corev1.PersistentVolumeClaimSpec{
			AccessModes:      []corev1.PersistentVolumeAccessMode{corev1.ReadWriteOnce},
			StorageClassName: ptr.To("old-model-class"),
			VolumeName:       "pvc-1",
			Resources: corev1.VolumeResourceRequirements{
				Requests: corev1.ResourceList{corev1.ResourceStorage: resource.MustParse("10Gi")},
			},
		},
		Status: corev1.PersistentVolumeClaimStatus{Phase: corev1.ClaimBound},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, claim).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s, isOpenShift: &openShift}

	if err := r.reconcilePVC(context.Background(), sr); err != nil {
		t.Fatalf("reconcilePVC with the class retired: %v", err)
	}
	stored := &corev1.PersistentVolumeClaim{}
	key := types.NamespacedName{Name: modelPVCName(sr), Namespace: sr.Namespace}
	if err := cl.Get(context.Background(), key, stored); err != nil {
		t.Fatalf("managed claim: %v", err)
	}
	if stored.Spec.VolumeName != "pvc-1" || stored.Status.Phase != corev1.ClaimBound {
		t.Errorf("claim = %+v, want the bound volume kept", stored)
	}
	if class := ptr.Deref(stored.Spec.StorageClassName, ""); class != "old-model-class" {
		t.Errorf("claim storage class = %q, want the retired class kept on the bound claim", class)
	}

	// The rest of the reconcile reaches the Deployment, which carries the new tag.
	if err := r.reconcileOwnedResources(context.Background(), sr, logr.Discard()); err != nil {
		t.Fatalf("reconcileOwnedResources: %v", err)
	}
	deployment := &appsv1.Deployment{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, deployment); err != nil {
		t.Fatalf("deployment: %v", err)
	}
	if got := deployment.Spec.Template.Spec.Containers[0].Image; got != "ghcr.io/vllm-project/semantic-router/vllm-sr:new" {
		t.Errorf("deployment image = %q, want the requested new tag", got)
	}
}

// A missing StorageClass still fails where the claim has to be created: nothing
// would provision its volume.
func TestReconcileStillReportsAMissingStorageClassWhenItCreatesTheModelClaim(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	enabled := true
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "sr", Namespace: "ns"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Persistence: vllmv1alpha1.PersistenceSpec{Enabled: &enabled, StorageClassName: "old-model-class"},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	err := r.reconcilePVC(context.Background(), sr)
	if err == nil || !strings.Contains(err.Error(), `StorageClass "old-model-class" not found`) {
		t.Fatalf("reconcilePVC = %v, want the missing class reported", err)
	}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: modelPVCName(sr), Namespace: sr.Namespace}, &corev1.PersistentVolumeClaim{}); err == nil {
		t.Error("a claim was created without a StorageClass to provision it")
	}
}
