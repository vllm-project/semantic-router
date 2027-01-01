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

	networkingv1 "k8s.io/api/networking/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// errCleanupRead stands in for a transient or authorization failure from the
// API server while the controller reads a resource it wants to clean up.
var errCleanupRead = errors.New("apiserver unavailable")

func TestReconcileIngressDisabledReturnsReadErrors(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := networkingv1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: "router-uid"}}
	sr.Spec.Ingress.Enabled = ptr.To(false)
	ing := &networkingv1.Ingress{ObjectMeta: metav1.ObjectMeta{
		Name:            sr.Name,
		Namespace:       sr.Namespace,
		UID:             "ingress-uid",
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(sr, vllmv1alpha1.GroupVersion.WithKind("SemanticRouter"))},
	}}
	store := fake.NewClientBuilder().WithScheme(scheme).WithObjects(ing).Build()
	cl := interceptor.NewClient(store, interceptor.Funcs{
		Get: func(context.Context, client.WithWatch, client.ObjectKey, client.Object, ...client.GetOption) error {
			return errCleanupRead
		},
	})
	r := &SemanticRouterReconciler{Client: cl, Scheme: scheme}

	if err := r.reconcileIngress(t.Context(), sr, GatewayModeStandalone); !errors.Is(err, errCleanupRead) {
		t.Fatalf("reconcileIngress() error = %v, want %v", err, errCleanupRead)
	}
}

func TestReconcileHPADisabledReturnsReadErrors(t *testing.T) {
	scheme := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(false)
	hpa := hpaOwnershipForeign()
	hpa.UID = types.UID("owned-hpa-uid")
	if err := controllerutil.SetControllerReference(sr, hpa, scheme); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}
	store := fake.NewClientBuilder().WithScheme(scheme).WithObjects(sr, hpa).Build()
	cl := interceptor.NewClient(store, interceptor.Funcs{
		Get: func(context.Context, client.WithWatch, client.ObjectKey, client.Object, ...client.GetOption) error {
			return errCleanupRead
		},
	})
	r := &SemanticRouterReconciler{Client: cl, Scheme: scheme}

	if err := r.reconcileHPA(t.Context(), sr); !errors.Is(err, errCleanupRead) {
		t.Fatalf("reconcileHPA() error = %v, want %v", err, errCleanupRead)
	}
}

// A resource that is already gone still clears the disabled branch without an
// error, so the cleanup stays idempotent.
func TestReconcileCleanupMissingResourcesAreNotErrors(t *testing.T) {
	scheme := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(false)
	sr.Spec.Ingress.Enabled = ptr.To(false)
	cl := fake.NewClientBuilder().WithScheme(scheme).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: scheme}

	if err := r.reconcileHPA(t.Context(), sr); err != nil {
		t.Fatalf("reconcileHPA() with no HPA = %v, want nil", err)
	}
	if err := r.reconcileIngress(t.Context(), sr, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileIngress() with no Ingress = %v, want nil", err)
	}
}
