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

	networkingv1 "k8s.io/api/networking/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func TestReconcileIngressDisabledOnlyDeletesControlledIngress(t *testing.T) {
	const routerUID types.UID = "router-uid"
	tests := []struct {
		name        string
		enabled     *bool
		ownerUID    types.UID
		controller  bool
		wantDeleted bool
	}{
		{name: "omitted enablement keeps unowned Ingress"},
		{name: "explicit disablement keeps unowned Ingress", enabled: ptr.To(false)},
		{name: "keeps Ingress controlled by a router with the same name and old UID", ownerUID: "previous-router-uid", controller: true},
		{name: "keeps Ingress with a non-controller owner reference to this router", ownerUID: routerUID},
		{name: "deletes Ingress controlled by this router", enabled: ptr.To(false), ownerUID: routerUID, controller: true, wantDeleted: true},
	}

	scheme := runtime.NewScheme()
	if err := networkingv1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: routerUID}}
			sr.Spec.Ingress.Enabled = tt.enabled
			ing := &networkingv1.Ingress{ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: "ingress-uid"}}
			if tt.ownerUID != "" {
				owner := metav1.NewControllerRef(sr, vllmv1alpha1.GroupVersion.WithKind("SemanticRouter"))
				owner.UID = tt.ownerUID
				owner.Controller = ptr.To(tt.controller)
				ing.OwnerReferences = []metav1.OwnerReference{*owner}
			}

			cl := fake.NewClientBuilder().WithScheme(scheme).WithObjects(ing).Build()
			r := &SemanticRouterReconciler{Client: cl, Scheme: scheme}
			if err := r.reconcileIngress(t.Context(), sr, GatewayModeStandalone); err != nil {
				t.Fatalf("reconcileIngress() failed: %v", err)
			}

			got := &networkingv1.Ingress{}
			err := cl.Get(t.Context(), client.ObjectKeyFromObject(ing), got)
			if tt.wantDeleted {
				if !apierrors.IsNotFound(err) {
					t.Fatalf("expected controlled Ingress to be deleted, got %v", err)
				}
			} else if err != nil || got.UID != ing.UID {
				t.Fatalf("expected Ingress %q to be kept, got UID %q and error %v", ing.UID, got.UID, err)
			}
		})
	}
}

func TestReconcileIngressDisabledStaleRead(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := networkingv1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	sr := &vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "router", Namespace: "default", UID: "router-uid"}}
	stale := &networkingv1.Ingress{ObjectMeta: metav1.ObjectMeta{
		Name:            sr.Name,
		Namespace:       sr.Namespace,
		UID:             "old-ingress-uid",
		ResourceVersion: "1",
		OwnerReferences: []metav1.OwnerReference{*metav1.NewControllerRef(sr, vllmv1alpha1.GroupVersion.WithKind("SemanticRouter"))},
	}}

	tests := []struct {
		name      string
		storedUID types.UID
	}{
		{name: "keeps same-name replacement", storedUID: "replacement-uid"},
		{name: "keeps newer version that lost its controller", storedUID: stale.UID},
		{name: "already deleted"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			builder := fake.NewClientBuilder().WithScheme(scheme)
			if tt.storedUID != "" {
				builder.WithObjects(&networkingv1.Ingress{ObjectMeta: metav1.ObjectMeta{
					Name: sr.Name, Namespace: sr.Namespace, UID: tt.storedUID, ResourceVersion: "2",
				}})
			}
			store := builder.Build()
			cache := interceptor.NewClient(store, interceptor.Funcs{
				Get: func(_ context.Context, _ client.WithWatch, _ client.ObjectKey, obj client.Object, _ ...client.GetOption) error {
					stale.DeepCopyInto(obj.(*networkingv1.Ingress))
					return nil
				},
				Delete: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
					// The fake client only enforces the ResourceVersion precondition.
					p := (&client.DeleteOptions{}).ApplyOptions(opts).Preconditions
					if p == nil || p.UID == nil || *p.UID != stale.UID || p.ResourceVersion == nil || *p.ResourceVersion != stale.ResourceVersion {
						t.Errorf("delete must use the cached UID and resource version as preconditions, got %+v", p)
					}
					return c.Delete(ctx, obj, opts...)
				},
			})
			r := &SemanticRouterReconciler{Client: cache, Scheme: scheme}
			err := r.reconcileIngress(t.Context(), sr, GatewayModeStandalone)
			if tt.storedUID == "" {
				if err != nil {
					t.Fatalf("expected idempotent cleanup after deletion, got %v", err)
				}
				return
			}
			if !apierrors.IsConflict(err) {
				t.Errorf("expected a conflict so reconciliation retries, got %v", err)
			}
			got := &networkingv1.Ingress{}
			if err := store.Get(t.Context(), client.ObjectKeyFromObject(stale), got); err != nil || got.UID != tt.storedUID || got.ResourceVersion != "2" {
				t.Fatalf("expected Ingress %q at resource version 2 to be kept, got UID %q at %q with error %v", tt.storedUID, got.UID, got.ResourceVersion, err)
			}
		})
	}
}
