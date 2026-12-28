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
	"errors"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func TestCleanupRetiredServiceAccountsDeletesUnreferencedAccount(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup reported pending work, want cleanup to complete")
	}

	gotOld := &corev1.ServiceAccount{}
	err = cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOld)
	if !apierrors.IsNotFound(err) {
		t.Fatalf("retired ServiceAccount still exists, Get error = %v", err)
	}

	gotDesired := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), gotDesired); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsKeepsAccountUsedByTerminatingPod(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router",
			Namespace: "default",
			UID:       "router-uid",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
			t.Fatal(err)
		}
	}

	replicas := int32(1)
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}

	if !pending {
		t.Fatal("cleanup reported no pending work while a terminating Pod still references the account")
	}

	got := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), got); err != nil {
		t.Fatalf("retired ServiceAccount was deleted while a terminating Pod still references it: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsKeepsAccountReferencedByRetainedReplicaSet(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router",
			Namespace: "default",
			UID:       "router-uid",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
			t.Fatal(err)
		}
	}

	replicas := int32(1)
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: map[string]string{"app": "router"},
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

	zeroReplicas := int32(0)

	rsLabels := map[string]string{
		"app": "router",
	}

	retainedRS := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-old-rs",
			Namespace: sr.Namespace,
			Labels:    rsLabels,
		},
		Spec: appsv1.ReplicaSetSpec{
			Replicas: &zeroReplicas,
			Selector: &metav1.LabelSelector{
				MatchLabels: rsLabels,
			},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{
					Labels: rsLabels,
				},
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-old",
				},
			},
		},
	}

	if err := controllerutil.SetControllerReference(deployment, retainedRS, scheme); err != nil {
		t.Fatal(err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment, retainedRS).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}

	if !pending {
		t.Fatal("cleanup reported no pending work while a terminating Pod still references the account")
	}

	got := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), got); err != nil {
		t.Fatalf("retired ServiceAccount was deleted while a terminating Pod still references it: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsKeepsAccountReferencedByDeploymentTemplate(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-old",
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}

	if !pending {
		t.Fatal("cleanup reported no pending work while the Deployment template references the retired account")
	}

	retainedSA := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), retainedSA); err != nil {
		t.Fatalf(
			"retired ServiceAccount was deleted while the Deployment template references it: %v",
			err,
		)
	}

	desiredSAResult := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), desiredSAResult); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsPreservesDesiredAccountWhenCreateFalse(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(false),
				Name:   "router-identity",
			},
		},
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
			Name:      "router-identity",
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-identity",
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup reported pending work, want cleanup to complete")
	}

	gotOld := &corev1.ServiceAccount{}
	err = cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOld)
	if !apierrors.IsNotFound(err) {
		t.Fatalf("retired ServiceAccount still exists, Get error = %v", err)
	}

	gotDesired := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), gotDesired); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsPreservesExternallyManagedAccount(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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

	externalSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-external",
			Namespace: sr.Namespace,
			UID:       "external-sa-uid",
		},
	}

	for _, sa := range []*corev1.ServiceAccount{oldSA, desiredSA} {
		if err := controllerutil.SetControllerReference(sr, sa, scheme); err != nil {
			t.Fatalf("SetControllerReference() failed: %v", err)
		}
	}

	replicas := int32(1)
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment, externalSA).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup reported pending work, want cleanup to complete")
	}

	gotOld := &corev1.ServiceAccount{}
	err = cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOld)
	if !apierrors.IsNotFound(err) {
		t.Fatalf("retired ServiceAccount still exists, Get error = %v", err)
	}

	gotDesired := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), gotDesired); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}

	retainedExternalSA := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(externalSA), retainedExternalSA); err != nil {
		t.Fatalf("externally managed ServiceAccount was unexpectedly deleted: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsPreservesDefaultServiceAccount(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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

	defaultSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "default",
			Namespace: sr.Namespace,
			UID:       "default-sa-uid",
		},
	}

	for _, sa := range []*corev1.ServiceAccount{oldSA, desiredSA} {
		if err := controllerutil.SetControllerReference(sr, sa, scheme); err != nil {
			t.Fatalf("SetControllerReference() failed: %v", err)
		}
	}

	if err := controllerutil.SetControllerReference(sr, defaultSA, scheme); err != nil {
		t.Fatal(err)
	}

	replicas := int32(1)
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment, defaultSA).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup reported pending work, want cleanup to complete")
	}

	gotOld := &corev1.ServiceAccount{}
	err = cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOld)
	if !apierrors.IsNotFound(err) {
		t.Fatalf("retired ServiceAccount still exists, Get error = %v", err)
	}

	gotDesired := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), gotDesired); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}

	retainedDefaultSA := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(defaultSA), retainedDefaultSA); err != nil {
		t.Fatalf("default ServiceAccount was unexpectedly deleted: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsPreservesPreviousSemanticRouterUID(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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

	previousSR := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      sr.Name,
			Namespace: sr.Namespace,
			UID:       "previous-router-uid",
		},
	}

	previousOwnedSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-previous",
			Namespace: sr.Namespace,
			UID:       "previous-owned-sa-uid",
		},
	}

	if err := controllerutil.SetControllerReference(previousSR, previousOwnedSA, scheme); err != nil {
		t.Fatal(err)
	}

	for _, sa := range []*corev1.ServiceAccount{oldSA, desiredSA} {
		if err := controllerutil.SetControllerReference(sr, sa, scheme); err != nil {
			t.Fatalf("SetControllerReference() failed: %v", err)
		}
	}

	replicas := int32(1)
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment, previousOwnedSA).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup reported pending work, want cleanup to complete")
	}

	gotOld := &corev1.ServiceAccount{}
	err = cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOld)
	if !apierrors.IsNotFound(err) {
		t.Fatalf("retired ServiceAccount still exists, Get error = %v", err)
	}

	gotDesired := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), gotDesired); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}

	retainedPreviousSA := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(previousOwnedSA), retainedPreviousSA); err != nil {
		t.Fatalf("ServiceAccount owned by previous SemanticRouter UID was unexpectedly deleted: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsWaitsForDeploymentRollout(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-new",
				},
			},
		},
		Status: appsv1.DeploymentStatus{
			ObservedGeneration: 1,
			Replicas:           1,
			UpdatedReplicas:    0,
			AvailableReplicas:  1,
		},
	}

	if err := controllerutil.SetControllerReference(sr, deployment, scheme); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	cl := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client: cl,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}

	if !pending {
		t.Fatal("cleanup reported no pending work while the Deployment rollout was incomplete")
	}

	retainedSA := &corev1.ServiceAccount{}
	if err := cl.Get(t.Context(), client.ObjectKeyFromObject(oldSA), retainedSA); err != nil {
		t.Fatalf("retired ServiceAccount was deleted before Deployment rollout completed: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsFailsClosedWhenPodListFails(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	store := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	listErr := errors.New("injected Pod list failure")

	intercepted := interceptor.NewClient(store, interceptor.Funcs{
		List: func(
			ctx context.Context,
			c client.WithWatch,
			list client.ObjectList,
			opts ...client.ListOption,
		) error {
			if _, ok := list.(*corev1.PodList); ok {
				return listErr
			}

			return c.List(ctx, list, opts...)
		},
	})

	r := &SemanticRouterReconciler{
		Client: intercepted,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)

	if !errors.Is(err, listErr) {
		t.Fatalf("cleanup error = %v, want injected Pod list error", err)
	}

	if pending {
		t.Fatal("cleanup reported pending work despite returning a Pod list error")
	}

	retainedSA := &corev1.ServiceAccount{}
	if err := store.Get(
		t.Context(),
		client.ObjectKeyFromObject(oldSA),
		retainedSA,
	); err != nil {
		t.Fatalf("retired ServiceAccount was deleted after Pod listing failed: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsFailsClosedWhenReplicaSetListFails(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	store := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	listErr := errors.New("injected ReplicaSet list failure")

	intercepted := interceptor.NewClient(store, interceptor.Funcs{
		List: func(
			ctx context.Context,
			c client.WithWatch,
			list client.ObjectList,
			opts ...client.ListOption,
		) error {
			if _, ok := list.(*appsv1.ReplicaSetList); ok {
				return listErr
			}

			return c.List(ctx, list, opts...)
		},
	})

	r := &SemanticRouterReconciler{
		Client: intercepted,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)

	if !errors.Is(err, listErr) {
		t.Fatalf("cleanup error = %v, want injected ReplicaSet list error", err)
	}

	if pending {
		t.Fatal("cleanup reported pending work despite returning a Pod list error")
	}

	retainedSA := &corev1.ServiceAccount{}
	if err := store.Get(
		t.Context(),
		client.ObjectKeyFromObject(oldSA),
		retainedSA,
	); err != nil {
		t.Fatalf("retired ServiceAccount was deleted after Pod listing failed: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsUsesDeletionPreconditions(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Finalizers: []string{"test.example.com/hold"},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
	}

	oldSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:            "router-old",
			Namespace:       sr.Namespace,
			UID:             "old-sa-uid",
			ResourceVersion: "7",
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
				MatchLabels: map[string]string{"app": "router"},
			},
			Template: corev1.PodTemplateSpec{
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
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	store := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(sr, oldSA, desiredSA, deployment).
		Build()

	deleteCalled := false

	intercepted := interceptor.NewClient(store, interceptor.Funcs{
		Delete: func(
			ctx context.Context,
			c client.WithWatch,
			obj client.Object,
			opts ...client.DeleteOption,
		) error {
			if obj.GetName() == oldSA.Name {
				deleteCalled = true

				preconditions := (&client.DeleteOptions{}).ApplyOptions(opts).Preconditions

				if preconditions == nil {
					t.Error("ServiceAccount deletion has no preconditions")
				} else {
					if preconditions.UID == nil || *preconditions.UID != oldSA.UID {
						t.Errorf("deletion UID precondition = %v, want %q",
							preconditions.UID, oldSA.UID)
					}

					if preconditions.ResourceVersion == nil ||
						*preconditions.ResourceVersion != oldSA.ResourceVersion {
						t.Errorf("deletion ResourceVersion precondition = %v, want %q",
							preconditions.ResourceVersion, oldSA.ResourceVersion)
					}
				}
			}

			return c.Delete(ctx, obj, opts...)
		},
	})

	r := &SemanticRouterReconciler{
		Client: intercepted,
		Scheme: scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), sr)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup reported pending work, want cleanup to complete")
	}

	gotOld := &corev1.ServiceAccount{}
	err = store.Get(t.Context(), client.ObjectKeyFromObject(oldSA), gotOld)
	if !apierrors.IsNotFound(err) {
		t.Fatalf("retired ServiceAccount still exists, Get error = %v", err)
	}

	gotDesired := &corev1.ServiceAccount{}
	if err := store.Get(t.Context(), client.ObjectKeyFromObject(desiredSA), gotDesired); err != nil {
		t.Fatalf("desired ServiceAccount was removed: %v", err)
	}
	if !deleteCalled {
		t.Fatal("expected the retired ServiceAccount to be deleted")
	}
}

func TestCleanupRetiredServiceAccountsDefersWhenSemanticRouterGenerationChanged(t *testing.T) {
	scheme := newOperatorTestScheme(t)

	// This is the stale object received by reconciliation.
	cachedSR := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			UID:        "router-uid",
			Generation: 1,
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-new",
			},
		},
	}

	// The live API object has already switched back to router-old.
	liveSR := cachedSR.DeepCopy()
	liveSR.Generation = 2
	liveSR.Spec.ServiceAccount = vllmv1alpha1.ServiceAccountSpec{
		Create: ptr.To(false),
		Name:   "router-old",
	}

	oldSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-old",
			Namespace: cachedSR.Namespace,
			UID:       "old-sa-uid",
		},
	}

	desiredSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-new",
			Namespace: cachedSR.Namespace,
			UID:       "new-sa-uid",
		},
	}

	for _, sa := range []*corev1.ServiceAccount{oldSA, desiredSA} {
		if err := controllerutil.SetControllerReference(cachedSR, sa, scheme); err != nil {
			t.Fatalf("SetControllerReference() failed: %v", err)
		}
	}

	replicas := int32(1)
	labels := map[string]string{"app": cachedSR.Name}

	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:       cachedSR.Name,
			Namespace:  cachedSR.Namespace,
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

	if err := controllerutil.SetControllerReference(cachedSR, deployment, scheme); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	// The fake API contains the newer live CR, not the stale reconciliation copy.
	apiClient := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(liveSR, oldSA, desiredSA, deployment).
		Build()

	r := &SemanticRouterReconciler{
		Client:    apiClient,
		APIReader: apiClient,
		Scheme:    scheme,
	}

	pending, err := r.cleanupRetiredServiceAccounts(t.Context(), cachedSR)
	if err != nil {
		t.Fatalf("cleanupRetiredServiceAccounts() failed: %v", err)
	}

	if !pending {
		t.Fatal("cleanup reported no pending work despite a newer live SemanticRouter generation")
	}

	retainedSA := &corev1.ServiceAccount{}
	if err := apiClient.Get(
		t.Context(),
		client.ObjectKeyFromObject(oldSA),
		retainedSA,
	); err != nil {
		t.Fatalf("router-old was deleted despite being the desired account in the live CR: %v", err)
	}
}

func TestCleanupRetiredServiceAccountsWaitsForOtherRouterReplicaSetReference(t *testing.T) {
	scheme := newOperatorTestScheme(t)
	ctx := t.Context()

	namespace := "default"

	routerA := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router-a",
			Namespace:  namespace,
			UID:        "router-a-uid",
			Generation: 1,
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(true),
				Name:   "router-a-new",
			},
		},
	}

	routerB := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router-b",
			Namespace:  namespace,
			UID:        "router-b-uid",
			Generation: 1,
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			ServiceAccount: vllmv1alpha1.ServiceAccountSpec{
				Create: ptr.To(false),
				Name:   "router-shared",
			},
		},
	}

	sharedSA := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-shared",
			Namespace: namespace,
			UID:       "shared-sa-uid",
		},
	}

	if err := controllerutil.SetControllerReference(routerA, sharedSA, scheme); err != nil {
		t.Fatalf("SetControllerReference(sharedSA) failed: %v", err)
	}

	replicasA := int32(1)
	labelsA := map[string]string{"app": "router-a"}

	deploymentA := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router-a",
			Namespace:  namespace,
			UID:        "deployment-a-uid",
			Generation: 1,
		},
		Spec: appsv1.DeploymentSpec{
			Replicas: &replicasA,
			Selector: &metav1.LabelSelector{MatchLabels: labelsA},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labelsA},
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-a-new",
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

	if err := controllerutil.SetControllerReference(routerA, deploymentA, scheme); err != nil {
		t.Fatalf("SetControllerReference(deploymentA) failed: %v", err)
	}

	replicasB := int32(0)
	labelsB := map[string]string{"app": "router-b"}

	deploymentB := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router-b",
			Namespace:  namespace,
			UID:        "deployment-b-uid",
			Generation: 1,
		},
		Spec: appsv1.DeploymentSpec{
			Replicas: &replicasB,
			Selector: &metav1.LabelSelector{MatchLabels: labelsB},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labelsB},
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-b-new",
				},
			},
		},
		Status: appsv1.DeploymentStatus{
			ObservedGeneration: 1,
		},
	}

	if err := controllerutil.SetControllerReference(routerB, deploymentB, scheme); err != nil {
		t.Fatalf("SetControllerReference(deploymentB) failed: %v", err)
	}

	replicaSetB := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-b-old",
			Namespace: namespace,
			UID:       "replicaset-b-uid",
		},
		Spec: appsv1.ReplicaSetSpec{
			Replicas: &replicasB,
			Selector: &metav1.LabelSelector{MatchLabels: labelsB},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labelsB},
				Spec: corev1.PodSpec{
					ServiceAccountName: "router-b-new",
				},
			},
		},
	}

	if err := controllerutil.SetControllerReference(deploymentB, replicaSetB, scheme); err != nil {
		t.Fatalf("SetControllerReference(replicaSetB) failed: %v", err)
	}

	apiClient := fake.NewClientBuilder().
		WithScheme(scheme).
		WithObjects(
			routerA,
			routerB,
			sharedSA,
			deploymentA,
			deploymentB,
			replicaSetB,
		).
		Build()

	r := &SemanticRouterReconciler{
		Client:    apiClient,
		APIReader: apiClient,
		Scheme:    scheme,
	}

	// Stage 1: Router B still explicitly uses the shared account.
	pending, err := r.cleanupRetiredServiceAccounts(ctx, routerA)
	if err != nil {
		t.Fatalf("cleanup stage 1 failed: %v", err)
	}
	if !pending {
		t.Fatal("cleanup should defer while another Router references the ServiceAccount")
	}

	// Stage 2: Router B switches accounts and updates its Deployment.
	// Its old zero-replica ReplicaSet still references router-shared.
	liveRouterB := &vllmv1alpha1.SemanticRouter{}
	if err = apiClient.Get(ctx, client.ObjectKeyFromObject(routerB), liveRouterB); err != nil {
		t.Fatalf("get Router B: %v", err)
	}

	liveRouterB.Spec.ServiceAccount.Name = "router-b-new"
	if err = apiClient.Update(ctx, liveRouterB); err != nil {
		t.Fatalf("update Router B: %v", err)
	}

	liveDeploymentB := &appsv1.Deployment{}
	if err = apiClient.Get(ctx, client.ObjectKeyFromObject(deploymentB), liveDeploymentB); err != nil {
		t.Fatalf("get Router B Deployment: %v", err)
	}

	liveDeploymentB.Spec.Template.Spec.ServiceAccountName = "router-shared"
	if err = apiClient.Update(ctx, liveDeploymentB); err != nil {
		t.Fatalf("update Router B Deployment: %v", err)
	}

	pending, err = r.cleanupRetiredServiceAccounts(ctx, routerA)
	if err != nil {
		t.Fatalf("cleanup stage 2 failed: %v", err)
	}
	if !pending {
		t.Fatal("cleanup should defer while Router B's retained ReplicaSet references the ServiceAccount")
	}

	retainedSA := &corev1.ServiceAccount{}
	if err = apiClient.Get(ctx, client.ObjectKeyFromObject(sharedSA), retainedSA); err != nil {
		t.Fatalf("shared ServiceAccount was deleted while ReplicaSet still references it: %v", err)
	}

	// Existing Stage 2 verification remains above this point.

	// NEW Stage 3: Deployment no longer references the account,
	// but the retained ReplicaSet still does.
	liveDeploymentB.Spec.Template.Spec.ServiceAccountName = "router-b-new"
	if err = apiClient.Update(ctx, liveDeploymentB); err != nil {
		t.Fatalf("restore Router B Deployment: %v", err)
	}

	liveReplicaSetB := &appsv1.ReplicaSet{}
	if err = apiClient.Get(ctx, client.ObjectKeyFromObject(replicaSetB), liveReplicaSetB); err != nil {
		t.Fatalf("get Router B ReplicaSet: %v", err)
	}

	liveReplicaSetB.Spec.Template.Spec.ServiceAccountName = "router-shared"
	if err = apiClient.Update(ctx, liveReplicaSetB); err != nil {
		t.Fatalf("update Router B ReplicaSet: %v", err)
	}

	pending, err = r.cleanupRetiredServiceAccounts(ctx, routerA)
	if err != nil {
		t.Fatalf("cleanup stage 3 failed: %v", err)
	}
	if !pending {
		t.Fatal("cleanup should defer while Router B's retained ReplicaSet references the ServiceAccount")
	}

	// Stage 4: Router B's final reference disappears.
	if err = apiClient.Delete(ctx, liveReplicaSetB); err != nil {
		t.Fatalf("delete Router B ReplicaSet: %v", err)
	}

	pending, err = r.cleanupRetiredServiceAccounts(ctx, routerA)
	if err != nil {
		t.Fatalf("cleanup stage 3 failed: %v", err)
	}
	if pending {
		t.Fatal("cleanup should finish after the final reference disappears")
	}

	if err = apiClient.Get(ctx, client.ObjectKeyFromObject(sharedSA), retainedSA); !apierrors.IsNotFound(err) {
		t.Fatalf("expected shared ServiceAccount to be deleted after its final reference disappeared, got error: %v", err)
	}
}
