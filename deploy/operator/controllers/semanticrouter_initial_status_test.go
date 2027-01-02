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

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// A failed write of the first Progressing condition must reach
// controller-runtime as a reconcile error, so that it is counted in
// controller_runtime_reconcile_errors_total, logged as a Reconciler error and
// retried with backoff, instead of a plain requeue that hides the failure.
func TestReconcileReturnsInitialStatusWriteError(t *testing.T) {
	scheme := runtime.NewScheme()
	if err := vllmv1alpha1.AddToScheme(scheme); err != nil {
		t.Fatal(err)
	}
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:       "router",
			Namespace:  "default",
			Finalizers: []string{SemanticRouterFinalizer},
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{Config: vllmv1alpha1.ConfigSpec{
			ResponseCache: &vllmv1alpha1.SemanticCacheConfig{Enabled: ptr.To(false)},
		}},
	}
	writeErr := apierrors.NewInternalError(errors.New("status write rejected"))
	statusWrites := 0
	api := fake.NewClientBuilder().WithScheme(scheme).WithObjects(sr).WithStatusSubresource(sr).
		WithInterceptorFuncs(interceptor.Funcs{
			SubResourceUpdate: func(
				ctx context.Context, c client.Client, subResourceName string, obj client.Object, opts ...client.SubResourceUpdateOption,
			) error {
				if _, ok := obj.(*vllmv1alpha1.SemanticRouter); ok && subResourceName == "status" {
					statusWrites++
					return writeErr
				}
				return c.SubResource(subResourceName).Update(ctx, obj, opts...)
			},
		}).Build()
	reconciler := &SemanticRouterReconciler{Client: api, Scheme: scheme}

	result, err := reconciler.Reconcile(t.Context(), ctrl.Request{NamespacedName: client.ObjectKeyFromObject(sr)})
	if statusWrites == 0 {
		t.Fatal("Reconcile did not write the initial status")
	}
	if !errors.Is(err, writeErr) {
		t.Fatalf("Reconcile() error = %v, want the failed status write %v", err, writeErr)
	}
	if result != (ctrl.Result{}) {
		t.Errorf("Reconcile() result = %+v, want none with the error", result)
	}
}
