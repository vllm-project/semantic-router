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
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"

	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	"github.com/go-logr/logr"
	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func TestEarlierRetryAfter(t *testing.T) {
	tests := []struct {
		name      string
		current   time.Duration
		requested time.Duration
		want      time.Duration
	}{
		{
			name:      "no retry requested",
			current:   0,
			requested: 0,
			want:      0,
		},
		{
			name:      "first retry request",
			current:   0,
			requested: 10 * time.Second,
			want:      10 * time.Second,
		},
		{
			name:      "keep current retry when no new retry is requested",
			current:   10 * time.Second,
			requested: 0,
			want:      10 * time.Second,
		},
		{
			name:      "earlier requested retry wins",
			current:   10 * time.Second,
			requested: 5 * time.Second,
			want:      5 * time.Second,
		},
		{
			name:      "later request does not delay existing retry",
			current:   5 * time.Second,
			requested: 10 * time.Second,
			want:      5 * time.Second,
		},
		{
			name:      "equal retry durations",
			current:   10 * time.Second,
			requested: 10 * time.Second,
			want:      10 * time.Second,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := earlierRetryAfter(tt.current, tt.requested)

			if got != tt.want {
				t.Fatalf("earlierRetryAfter() = %v, want %v", got, tt.want)
			}
		})
	}
}
func TestReconcileOwnedResourcesDefersServiceAccountCleanupAndContinuesIngress(t *testing.T) {
	scheme := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(true)

	sr.Spec.ServiceAccount = vllmv1alpha1.ServiceAccountSpec{
		Create: ptr.To(true),
		Name:   "router-new",
	}

	sr.Spec.Ingress = vllmv1alpha1.IngressSpec{
		Enabled: ptr.To(true),
		Hosts: []vllmv1alpha1.IngressHost{{
			Host: "example.com",
			Paths: []vllmv1alpha1.IngressPath{{
				Path:     "/",
				PathType: string(networkingv1.PathTypePrefix),
			}},
		}},
	}

	oldSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-old",
			Namespace: sr.Namespace,
		},
	}

	desiredSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-new",
			Namespace: sr.Namespace,
		},
	}

	for _, sa := range []*corev1.ServiceAccount{oldSA, desiredSA} {
		if err := controllerutil.SetControllerReference(sr, sa, scheme); err != nil {
			t.Fatal(err)
		}
	}

	replicas := int32(1)
	labels := map[string]string{"app": sr.Name}

	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:       sr.Name,
			Namespace:  sr.Namespace,
			UID:        "deployment-uid",
			Generation: 1,
		},
		Spec: appsv1.DeploymentSpec{
			Replicas: &replicas,
			Selector: &metav1.LabelSelector{
				MatchLabels: labels,
			},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: labels,
				},
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-new",
				},
			},
		},
		Status: appsv1.DeploymentStatus{
			ObservedGeneration: 1,
			Replicas:           1,
			UpdatedReplicas:    1,
			AvailableReplicas:  1,
		},
	}

	if err := controllerutil.SetControllerReference(sr, deployment, scheme); err != nil {
		t.Fatal(err)
	}

	oldPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "old-router-pod",
			Namespace: sr.Namespace,
		},
		Spec: corev1.PodSpec{
			ServiceAccountName: "router-old",
		},
	}

	foreignHPA := hpaOwnershipForeign()
	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment, oldPod, foreignHPA).
		WithStatusSubresource(deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client:      cl,
		Scheme:      scheme,
		isOpenShift: ptr.To(false),
	}

	retryAfter, err := r.reconcileOwnedResources(
		t.Context(),
		sr,
		logr.Discard(),
	)
	if err != nil {
		t.Fatalf("reconcileOwnedResources() failed: %v", err)
	}

	if retryAfter != retiredServiceAccountCleanupRetryDelay {
		t.Fatalf(
			"retryAfter = %v, want %v",
			retryAfter,
			retiredServiceAccountCleanupRetryDelay,
		)
	}

	retainedSA := &corev1.ServiceAccount{}
	if err := cl.Get(
		t.Context(),
		client.ObjectKeyFromObject(oldSA),
		retainedSA,
	); err != nil {
		t.Fatalf("old ServiceAccount was deleted while Pod still references it: %v", err)
	}

	ing := &networkingv1.Ingress{}
	if err := cl.Get(
		t.Context(),
		client.ObjectKeyFromObject(sr),
		ing,
	); err != nil {
		t.Fatalf("Ingress was not reconciled while cleanup was pending: %v", err)
	}
	gotHPA := &autoscalingv2.HorizontalPodAutoscaler{}

	if err := cl.Get(
		t.Context(),
		client.ObjectKeyFromObject(foreignHPA),
		gotHPA,
	); err != nil {
		t.Fatalf("foreign HPA was unexpectedly removed: %v", err)
	}

	if gotHPA.UID != foreignHPA.UID ||
		gotHPA.Spec.ScaleTargetRef.Name != "other-app" {
		t.Fatalf("foreign HPA was unexpectedly modified: %+v", gotHPA)
	}
}

func TestReconcileDefersRetiredServiceAccountCleanupAndSchedulesRetry(t *testing.T) {
	scheme := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(false)

	sr.Spec.Replicas = ptr.To(int32(1))
	sr.Spec.ServiceAccount = vllmv1alpha1.ServiceAccountSpec{
		Create: ptr.To(true),
		Name:   "router-new",
	}
	sr.Spec.Ingress = vllmv1alpha1.IngressSpec{
		Enabled: ptr.To(true),
		Hosts: []vllmv1alpha1.IngressHost{{
			Host: "example.com",
			Paths: []vllmv1alpha1.IngressPath{{
				Path:     "/",
				PathType: string(networkingv1.PathTypePrefix),
			}},
		}},
	}

	oldSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-old",
			Namespace: sr.Namespace,
			UID:       "old-sa-uid",
		},
	}

	desiredSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-new",
			Namespace: sr.Namespace,
			UID:       "new-sa-uid",
		},
	}

	for _, sa := range []*corev1.ServiceAccount{oldSA, desiredSA} {
		if err := controllerutil.SetControllerReference(sr, sa, scheme); err != nil {
			t.Fatalf("SetControllerReference() failed: %v", err)
		}
	}

	replicas := int32(1)
	labels := map[string]string{"app": sr.Name}

	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:       sr.Name,
			Namespace:  sr.Namespace,
			UID:        "deployment-uid",
			Generation: 1,
		},
		Spec: appsv1.DeploymentSpec{
			Replicas: &replicas,
			Selector: &metav1.LabelSelector{
				MatchLabels: labels,
			},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: labels,
				},
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-new",
				},
			},
		},
		Status: appsv1.DeploymentStatus{
			ObservedGeneration: 1,
			Replicas:           1,
			ReadyReplicas:      1,
			UpdatedReplicas:    1,
			AvailableReplicas:  1,
		},
	}

	if err := controllerutil.SetControllerReference(sr, deployment, scheme); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	deleting := metav1.Now()
	terminatingPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "old-router-pod",
			Namespace:         sr.Namespace,
			DeletionTimestamp: &deleting,
			Finalizers:        []string{"test.example.com/hold"},
		},
		Spec: corev1.PodSpec{
			ServiceAccountName: "router-old",
		},
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment, terminatingPod).
		WithStatusSubresource(sr, deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client:      cl,
		Scheme:      scheme,
		isOpenShift: ptr.To(false),
	}

	request := reconcile.Request{
		NamespacedName: client.ObjectKeyFromObject(sr),
	}

	// The first pass adds the finalizer and initializes the Progressing condition.
	first, err := r.Reconcile(t.Context(), request)
	if err != nil {
		t.Fatalf("first Reconcile() failed: %v", err)
	}
	if !first.Requeue {
		t.Fatalf("first Reconcile() = %+v, want immediate requeue", first)
	}

	// The second pass performs resource reconciliation and defers SA cleanup
	// because the terminating Pod still references the retired account.
	result, err := r.Reconcile(t.Context(), request)
	if err != nil {
		t.Fatalf("second Reconcile() failed: %v", err)
	}

	if result.RequeueAfter != retiredServiceAccountCleanupRetryDelay {
		t.Fatalf(
			"RequeueAfter = %v, want %v",
			result.RequeueAfter,
			retiredServiceAccountCleanupRetryDelay,
		)
	}

	// The retired ServiceAccount must remain while the terminating Pod exists.
	gotOldSA := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOldSA); err != nil {
		t.Fatalf("retired ServiceAccount was deleted: %v", err)
	}

	// Unrelated resources must still be reconciled.
	ing := &networkingv1.Ingress{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(sr), ing); err != nil {
		t.Fatalf("Ingress was not reconciled: %v", err)
	}

	// Status reconciliation must still complete.
	gotSR := &vllmv1alpha1.SemanticRouter{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(sr), gotSR); err != nil {
		t.Fatalf("failed to retrieve SemanticRouter: %v", err)
	}

	if gotSR.Status.Replicas != 1 || gotSR.Status.ReadyReplicas != 1 {
		t.Fatalf(
			"Router status = %+v, want 1 replica and 1 ready replica",
			gotSR.Status,
		)
	}
}
