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
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// A failed status patch must fail the reconcile, so controller-runtime retries
// it. Reporting success leaves the status stale until an unrelated event.
func TestReconcileReturnsStatusPatchError(t *testing.T) {
	patchErr := apierrors.NewInternalError(errors.New("injected status patch failure"))
	tests := []struct {
		name      string
		patchErr  error
		want      ctrl.Result
		wantPhase string
	}{
		{name: "status patch fails", patchErr: patchErr},
		// The foreign HPA below asks for a timed retry, which only a written
		// status may return.
		{name: "status patch succeeds", want: ctrl.Result{RequeueAfter: foreignHPARetryDelay}, wantPhase: "Running"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			s := runtime.NewScheme()
			if err := scheme.AddToScheme(s); err != nil {
				t.Fatal(err)
			}
			if err := vllmv1alpha1.AddToScheme(s); err != nil {
				t.Fatal(err)
			}

			sr := hpaOwnershipSR(true)
			deployment := &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
				Status: appsv1.DeploymentStatus{
					Replicas:          2,
					ReadyReplicas:     2,
					UpdatedReplicas:   2,
					AvailableReplicas: 2,
				},
			}
			statusPatches := 0
			cl := fake.NewClientBuilder().WithScheme(s).
				WithObjects(sr, hpaOwnershipForeign(), deployment).
				WithStatusSubresource(sr, deployment).
				WithInterceptorFuncs(interceptor.Funcs{
					SubResourcePatch: func(ctx context.Context, c client.Client, subResource string, obj client.Object, patch client.Patch, opts ...client.SubResourcePatchOption) error {
						statusPatches++
						if test.patchErr != nil {
							return test.patchErr
						}
						return c.SubResource(subResource).Patch(ctx, obj, patch, opts...)
					},
				}).
				Build()
			r := &SemanticRouterReconciler{Client: cl, Scheme: s, isOpenShift: ptr.To(false)}
			request := ctrl.Request{NamespacedName: client.ObjectKeyFromObject(sr)}

			// The first pass only writes the initial Progressing status, with
			// an Update, and requeues.
			if _, err := r.Reconcile(t.Context(), request); err != nil {
				t.Fatalf("first Reconcile() failed: %v", err)
			}

			got, err := r.Reconcile(t.Context(), request)
			if !errors.Is(err, test.patchErr) {
				t.Fatalf("second Reconcile() error = %v, want %v", err, test.patchErr)
			}
			if got != test.want {
				t.Errorf("second Reconcile() = %+v, want %+v", got, test.want)
			}
			if statusPatches != 1 {
				t.Errorf("status patched %d times, want 1", statusPatches)
			}

			current := &vllmv1alpha1.SemanticRouter{}
			if err := cl.Get(t.Context(), request.NamespacedName, current); err != nil {
				t.Fatal(err)
			}
			if current.Status.Phase != test.wantPhase {
				t.Errorf("status phase = %q, want %q", current.Status.Phase, test.wantPhase)
			}
		})
	}
}
