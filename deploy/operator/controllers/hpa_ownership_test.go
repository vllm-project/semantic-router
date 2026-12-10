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
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	networkingv1 "k8s.io/api/networking/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func hpaOwnershipScheme(t *testing.T) *runtime.Scheme {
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

func hpaOwnershipSR(enabled bool) *vllmv1alpha1.SemanticRouter {
	minReplicas, maxReplicas, cpu := int32(2), int32(10), int32(80)
	return &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "audit-router",
			Namespace: "default",
			UID:       types.UID("sr-uid"),
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Autoscaling: vllmv1alpha1.AutoscalingSpec{
				Enabled:                        ptr.To(enabled),
				MinReplicas:                    &minReplicas,
				MaxReplicas:                    &maxReplicas,
				TargetCPUUtilizationPercentage: &cpu,
			},
		},
	}
}

func hpaOwnershipForeign() *autoscalingv2.HorizontalPodAutoscaler {
	return &autoscalingv2.HorizontalPodAutoscaler{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "audit-router",
			Namespace: "default",
			UID:       types.UID("foreign-hpa-uid"),
		},
		Spec: autoscalingv2.HorizontalPodAutoscalerSpec{
			ScaleTargetRef: autoscalingv2.CrossVersionObjectReference{
				APIVersion: "apps/v1",
				Kind:       "Deployment",
				Name:       "other-app",
			},
			MaxReplicas: 3,
		},
	}
}

// Enabling autoscaling must not repoint an externally managed HPA at the
// Router Deployment, nor change its ownership (issue #7889).
func TestReconcileHPAEnabledLeavesForeignHPAAlone(t *testing.T) {
	s := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(true)
	foreign := hpaOwnershipForeign()
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, foreign).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileHPA(context.Background(), sr); !errors.Is(err, errForeignHPA) {
		t.Fatalf("reconcileHPA() error = %v, want errForeignHPA (to requeue)", err)
	}

	got := &autoscalingv2.HorizontalPodAutoscaler{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatalf("foreign HPA was removed: %v", err)
	}
	if got.Spec.ScaleTargetRef.Name != "other-app" {
		t.Errorf("foreign HPA scaleTargetRef.name = %q, want other-app", got.Spec.ScaleTargetRef.Name)
	}
	if got.Spec.MaxReplicas != 3 {
		t.Errorf("foreign HPA maxReplicas = %d, want 3", got.Spec.MaxReplicas)
	}
	if got.UID != foreign.UID {
		t.Errorf("foreign HPA UID = %q, want %q", got.UID, foreign.UID)
	}
	if metav1.IsControlledBy(got, sr) {
		t.Error("foreign HPA unexpectedly became controlled by the SemanticRouter")
	}
}

// An HPA the Router controls is still updated when its spec drifts.
func TestReconcileHPAEnabledUpdatesOwnedHPA(t *testing.T) {
	s := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(true)
	owned := hpaOwnershipForeign()
	owned.UID = types.UID("owned-hpa-uid")
	if err := controllerutil.SetControllerReference(sr, owned, s); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, owned).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if err := r.reconcileHPA(context.Background(), sr); err != nil {
		t.Fatalf("reconcileHPA() failed: %v", err)
	}

	got := &autoscalingv2.HorizontalPodAutoscaler{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatalf("owned HPA not found: %v", err)
	}
	if got.Spec.MaxReplicas != 10 {
		t.Errorf("owned HPA maxReplicas = %d, want 10", got.Spec.MaxReplicas)
	}
	if got.Spec.ScaleTargetRef.Name != sr.Name {
		t.Errorf("owned HPA scaleTargetRef.name = %q, want %q", got.Spec.ScaleTargetRef.Name, sr.Name)
	}
}

// staleOnceHPAClient returns a stale owned HPA on the first Get (the way an
// informer cache can lag), then delegates to the real client. This drives the
// RetryOnConflict path where a fresh read sees a different object.
type staleOnceHPAClient struct {
	client.Client
	stale *autoscalingv2.HorizontalPodAutoscaler
	used  bool
}

func (c *staleOnceHPAClient) Get(ctx context.Context, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
	if hpa, ok := obj.(*autoscalingv2.HorizontalPodAutoscaler); ok && !c.used {
		c.used = true
		c.stale.DeepCopyInto(hpa)
		return nil
	}
	return c.Client.Get(ctx, key, obj, opts...)
}

// The fresh read inside RetryOnConflict can see a replacement HPA owned by
// somebody else; it must not be overwritten with the Router's spec.
func TestReconcileHPAEnabledStaleReadKeepsForeignReplacement(t *testing.T) {
	s := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(true)

	// The cache returns an owned HPA with a different spec, so the first read
	// passes the ownership check and the update path is entered.
	staleOwned := hpaOwnershipForeign()
	staleOwned.UID = types.UID("old-owned-hpa-uid")
	staleOwned.Spec.MaxReplicas = 4 // differs from desired 10, so the update path runs
	if err := controllerutil.SetControllerReference(sr, staleOwned, s); err != nil {
		t.Fatalf("SetControllerReference() failed: %v", err)
	}

	// The API server now holds a foreign HPA under the same name.
	replacement := hpaOwnershipForeign()
	fakeClient := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, replacement).Build()
	r := &SemanticRouterReconciler{
		Client: &staleOnceHPAClient{Client: fakeClient, stale: staleOwned},
		Scheme: s,
	}

	if err := r.reconcileHPA(context.Background(), sr); !errors.Is(err, errForeignHPA) {
		t.Fatalf("reconcileHPA() error = %v, want errForeignHPA (to requeue)", err)
	}

	got := &autoscalingv2.HorizontalPodAutoscaler{}
	if err := fakeClient.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatalf("foreign replacement HPA not found: %v", err)
	}
	if got.Spec.ScaleTargetRef.Name != "other-app" {
		t.Errorf("foreign replacement was overwritten: scaleTargetRef.name = %q", got.Spec.ScaleTargetRef.Name)
	}
	if got.Spec.MaxReplicas != 3 {
		t.Errorf("foreign replacement was overwritten: maxReplicas = %d", got.Spec.MaxReplicas)
	}
}

// Once the foreign HPA is gone, a retry must create the Router's own HPA.
func TestReconcileHPACreatesOwnedHPAAfterForeignNameIsFree(t *testing.T) {
	s := hpaOwnershipScheme(t)
	sr := hpaOwnershipSR(true)
	foreign := hpaOwnershipForeign()
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, foreign).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	// First reconcile sees the occupied name and asks for a retry.
	if err := r.reconcileHPA(context.Background(), sr); !errors.Is(err, errForeignHPA) {
		t.Fatalf("first reconcile error = %v, want errForeignHPA", err)
	}

	// The external actor removes its HPA; the requeued reconcile can now create ours.
	if err := cl.Delete(context.Background(), foreign); err != nil {
		t.Fatalf("delete foreign HPA: %v", err)
	}
	if err := r.reconcileHPA(context.Background(), sr); err != nil {
		t.Fatalf("retry reconcileHPA() failed: %v", err)
	}

	got := &autoscalingv2.HorizontalPodAutoscaler{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
		t.Fatalf("owned HPA not created after the name was freed: %v", err)
	}
	if !metav1.IsControlledBy(got, sr) {
		t.Error("created HPA is not controlled by the SemanticRouter")
	}
	if got.Spec.MaxReplicas != 10 {
		t.Errorf("created HPA maxReplicas = %d, want 10", got.Spec.MaxReplicas)
	}
	if got.Spec.ScaleTargetRef.Name != sr.Name {
		t.Errorf("created HPA scaleTargetRef.name = %q, want %q", got.Spec.ScaleTargetRef.Name, sr.Name)
	}
}

// A foreign HPA must not short-circuit the rest of the reconcile: through
// Reconcile the Ingress is still created, the Router status still reflects the
// ready Deployment, and a timed retry is scheduled (the Owns() watch will not
// enqueue on the foreign object's deletion).
func TestReconcileContinuesPastForeignHPAAndSchedulesRetry(t *testing.T) {
	s := runtime.NewScheme()
	if err := scheme.AddToScheme(s); err != nil {
		t.Fatal(err)
	}
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatal(err)
	}

	sr := hpaOwnershipSR(true)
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
	foreign := hpaOwnershipForeign()
	deployment := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Status: appsv1.DeploymentStatus{
			Replicas:          2,
			ReadyReplicas:     2,
			UpdatedReplicas:   2,
			AvailableReplicas: 2,
		},
	}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(sr, foreign, deployment).
		WithStatusSubresource(sr, deployment).
		Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	request := reconcile.Request{
		NamespacedName: types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace},
	}

	// The first pass only initializes the Progressing status and requeues
	// immediately; the resources are reconciled on the next pass.
	first, err := r.Reconcile(context.Background(), request)
	if err != nil {
		t.Fatalf("first Reconcile() failed: %v", err)
	}
	if !first.Requeue {
		t.Fatalf("first Reconcile() = %+v, want an immediate requeue to initialize status", first)
	}

	result, err := r.Reconcile(context.Background(), request)
	if err != nil {
		t.Fatalf("second Reconcile() failed: %v", err)
	}
	if result.RequeueAfter != foreignHPARetryDelay {
		t.Fatalf("RequeueAfter = %v, want %v", result.RequeueAfter, foreignHPARetryDelay)
	}

	// The Ingress is created even though the HPA name is occupied.
	ing := &networkingv1.Ingress{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, ing); err != nil {
		t.Fatalf("Ingress was not reconciled past the foreign HPA: %v", err)
	}

	// The foreign HPA is left untouched.
	gotHPA := &autoscalingv2.HorizontalPodAutoscaler{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, gotHPA); err != nil {
		t.Fatalf("foreign HPA was removed: %v", err)
	}
	if gotHPA.UID != foreign.UID || gotHPA.Spec.ScaleTargetRef.Name != "other-app" {
		t.Fatalf("foreign HPA was modified: %+v", gotHPA)
	}

	// Status is updated from the Deployment that is already ready.
	gotSR := &vllmv1alpha1.SemanticRouter{}
	if err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, gotSR); err != nil {
		t.Fatal(err)
	}
	if gotSR.Status.Replicas != 2 || gotSR.Status.ReadyReplicas != 2 {
		t.Fatalf("Router status = %+v, want 2 replicas and 2 ready", gotSR.Status)
	}
	if condition := meta.FindStatusCondition(gotSR.Status.Conditions, typeProgressingSemanticRouter); condition != nil {
		t.Fatalf("Progressing condition survived a ready Deployment: %+v (status %+v)", condition, gotSR.Status)
	}
}
