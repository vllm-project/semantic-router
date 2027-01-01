package controllers

import (
	"context"
	"testing"

	routev1 "github.com/openshift/api/route/v1"
	appsv1 "k8s.io/api/apps/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func newOpenShiftDetectionScheme(t *testing.T) *runtime.Scheme {
	t.Helper()
	s := runtime.NewScheme()
	if err := scheme.AddToScheme(s); err != nil {
		t.Fatalf("add k8s scheme: %v", err)
	}
	if err := vllmv1alpha1.AddToScheme(s); err != nil {
		t.Fatalf("add vllmv1alpha1 scheme: %v", err)
	}
	if err := routev1.AddToScheme(s); err != nil {
		t.Fatalf("add routev1 scheme: %v", err)
	}
	return s
}

func newOpenShiftRouteSR(name, namespace string) *vllmv1alpha1.SemanticRouter {
	return &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			OpenShift: &vllmv1alpha1.OpenShiftSpec{
				Routes: &vllmv1alpha1.RouteConfig{Enabled: true},
			},
		},
	}
}

// A failed route.openshift.io List proves nothing about the platform. It must
// return an error without caching a verdict so controller-runtime retries with
// backoff instead of applying vanilla Kubernetes defaults.
func TestTransientListErrorDoesNotPinPlatform(t *testing.T) {
	busy := true
	cl := fake.NewClientBuilder().WithInterceptorFuncs(interceptor.Funcs{
		List: func(_ context.Context, _ client.WithWatch, _ client.ObjectList, _ ...client.ListOption) error {
			if busy {
				return apierrors.NewTooManyRequests("busy", 1)
			}
			return &meta.NoResourceMatchError{PartialResource: schema.GroupVersionResource{
				Group: "route.openshift.io", Version: "v1", Resource: "routes",
			}}
		},
	}).Build()
	r := &SemanticRouterReconciler{Client: cl}

	isOS, err := r.isRunningOnOpenShift(context.Background())
	if err == nil {
		t.Fatal("a transient API error must be returned so the reconcile retries")
	}
	if isOS {
		t.Fatal("a transient API error must not be read as OpenShift")
	}
	if r.isOpenShift != nil {
		t.Fatal("a transient API error must not be cached as a verdict")
	}

	busy = false
	isOS, err = r.isRunningOnOpenShift(context.Background())
	if err != nil {
		t.Fatalf("unexpected error on NoMatch: %v", err)
	}
	if isOS {
		t.Fatal("a cluster without route.openshift.io is not OpenShift")
	}
	if r.isOpenShift == nil || *r.isOpenShift {
		t.Fatal("the NoMatch verdict should be cached as false")
	}
}

func TestNoMatchErrorIsCachedAsNotOpenShift(t *testing.T) {
	cl := fake.NewClientBuilder().WithInterceptorFuncs(interceptor.Funcs{
		List: func(_ context.Context, _ client.WithWatch, _ client.ObjectList, _ ...client.ListOption) error {
			return &meta.NoResourceMatchError{PartialResource: schema.GroupVersionResource{
				Group: "route.openshift.io", Version: "v1", Resource: "routes",
			}}
		},
	}).Build()
	r := &SemanticRouterReconciler{Client: cl}

	isOS, err := r.isRunningOnOpenShift(context.Background())
	if err != nil {
		t.Fatalf("NoMatch should not return an error: %v", err)
	}
	if isOS {
		t.Fatal("no route API group means not OpenShift")
	}
	if r.isOpenShift == nil || *r.isOpenShift {
		t.Fatal("verdict should be cached as false")
	}
}

func TestReconcileTransientOpenShiftDetectionErrorPreservesDeployment(t *testing.T) {
	s := newOpenShiftDetectionScheme(t)
	sr := newOpenShiftRouteSR("sr", "ns")

	failRouteList := false
	cl := fake.NewClientBuilder().
		WithScheme(s).
		WithStatusSubresource(sr).
		WithObjects(sr).
		WithInterceptorFuncs(interceptor.Funcs{
			List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
				if pml, ok := list.(*metav1.PartialObjectMetadataList); ok && pml.APIVersion == "route.openshift.io/v1" {
					if failRouteList {
						return apierrors.NewServiceUnavailable("apiserver temporarily unavailable")
					}
					return nil
				}
				return c.List(ctx, list, opts...)
			},
		}).Build()

	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	r1 := &SemanticRouterReconciler{Client: cl, Scheme: s}

	// First pass initializes status and requests requeue; second creates owned resources.
	if _, err := r1.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("initial reconcile pass 1 failed: %v", err)
	}
	if _, err := r1.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("initial reconcile pass 2 failed: %v", err)
	}

	depBefore := &appsv1.Deployment{}
	if err := cl.Get(context.Background(), key, depBefore); err != nil {
		t.Fatalf("expected Deployment to exist: %v", err)
	}
	if depBefore.Spec.Template.Spec.SecurityContext.RunAsUser != nil {
		t.Fatalf("expected OpenShift PodSecurityContext.RunAsUser=nil, got %d", *depBefore.Spec.Template.Spec.SecurityContext.RunAsUser)
	}
	if depBefore.Spec.Template.Spec.Containers[0].SecurityContext.RunAsUser != nil {
		t.Fatalf("expected OpenShift container RunAsUser=nil, got %d", *depBefore.Spec.Template.Spec.Containers[0].SecurityContext.RunAsUser)
	}

	route := &routev1.Route{}
	if err := cl.Get(context.Background(), key, route); err != nil {
		t.Fatalf("expected Route to exist after OpenShift reconcile: %v", err)
	}

	// Simulate an Operator restart when route.openshift.io List returns 503.
	failRouteList = true
	r2 := &SemanticRouterReconciler{Client: cl, Scheme: s}
	if _, err := r2.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err == nil {
		t.Fatal("Reconcile must return the transient platform detection error for backoff retry")
	}
	if r2.isOpenShift != nil {
		t.Fatal("transient error must leave r.isOpenShift unset")
	}

	depAfter := &appsv1.Deployment{}
	if err := cl.Get(context.Background(), key, depAfter); err != nil {
		t.Fatalf("get Deployment after failed detection: %v", err)
	}
	if depAfter.ResourceVersion != depBefore.ResourceVersion {
		t.Errorf("Deployment was mutated during transient detection error (rv %s -> %s)",
			depBefore.ResourceVersion, depAfter.ResourceVersion)
	}
	if depAfter.Spec.Template.Spec.SecurityContext.RunAsUser != nil {
		t.Errorf("Deployment PodSecurityContext.RunAsUser changed to %d; want nil",
			*depAfter.Spec.Template.Spec.SecurityContext.RunAsUser)
	}
	if depAfter.Spec.Template.Spec.Containers[0].SecurityContext.RunAsUser != nil {
		t.Errorf("Container SecurityContext.RunAsUser changed to %d; want nil",
			*depAfter.Spec.Template.Spec.Containers[0].SecurityContext.RunAsUser)
	}

	// Once the API recovers, the next reconcile detects OpenShift and succeeds.
	failRouteList = false
	if _, err := r2.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("reconcile after API recovery failed: %v", err)
	}
	if r2.isOpenShift == nil || !*r2.isOpenShift {
		t.Fatal("expected OpenShift verdict to be cached as true after recovery")
	}
}

func TestReconcileTransientOpenShiftDetectionErrorDefersNewResources(t *testing.T) {
	s := newOpenShiftDetectionScheme(t)
	sr := newOpenShiftRouteSR("sr-new", "ns")

	failRouteList := true
	cl := fake.NewClientBuilder().
		WithScheme(s).
		WithStatusSubresource(sr).
		WithObjects(sr).
		WithInterceptorFuncs(interceptor.Funcs{
			List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
				if pml, ok := list.(*metav1.PartialObjectMetadataList); ok && pml.APIVersion == "route.openshift.io/v1" {
					if failRouteList {
						return apierrors.NewServiceUnavailable("apiserver temporarily unavailable")
					}
					return nil
				}
				return c.List(ctx, list, opts...)
			},
		}).Build()

	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if _, err := r.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err == nil {
		t.Fatal("expected Reconcile to return error while platform is unknown")
	}

	dep := &appsv1.Deployment{}
	if err := cl.Get(context.Background(), key, dep); !apierrors.IsNotFound(err) {
		t.Fatalf("Deployment must not be created while platform is unknown; got err=%v", err)
	}

	// Recover and complete initial status + owned resource reconciliation.
	failRouteList = false
	if _, err := r.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("reconcile pass 1 after recovery failed: %v", err)
	}
	if _, err := r.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("reconcile pass 2 after recovery failed: %v", err)
	}

	if err := cl.Get(context.Background(), key, dep); err != nil {
		t.Fatalf("expected Deployment after recovery: %v", err)
	}
	if dep.Spec.Template.Spec.SecurityContext.RunAsUser != nil {
		t.Errorf("expected OpenShift Deployment RunAsUser=nil, got %d", *dep.Spec.Template.Spec.SecurityContext.RunAsUser)
	}
	route := &routev1.Route{}
	if err := cl.Get(context.Background(), key, route); err != nil {
		t.Fatalf("expected Route after recovery: %v", err)
	}
}

func TestReconcileDeletionProceedsDuringTransientOpenShiftDetectionError(t *testing.T) {
	s := newOpenShiftDetectionScheme(t)
	now := metav1.Now()
	sr := newOpenShiftRouteSR("sr-del", "ns")
	sr.Finalizers = []string{SemanticRouterFinalizer}
	sr.DeletionTimestamp = &now

	cl := fake.NewClientBuilder().
		WithScheme(s).
		WithStatusSubresource(sr).
		WithObjects(sr).
		WithInterceptorFuncs(interceptor.Funcs{
			List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
				if pml, ok := list.(*metav1.PartialObjectMetadataList); ok && pml.APIVersion == "route.openshift.io/v1" {
					return apierrors.NewServiceUnavailable("apiserver temporarily unavailable")
				}
				return c.List(ctx, list, opts...)
			},
		}).Build()

	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if _, err := r.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("deletion should not be blocked by transient OpenShift detection errors: %v", err)
	}
}

func TestReconcileNoMatchAppliesStandardKubernetesDefaults(t *testing.T) {
	s := newOpenShiftDetectionScheme(t)
	sr := newOpenShiftRouteSR("sr-k8s", "ns")

	cl := fake.NewClientBuilder().
		WithScheme(s).
		WithStatusSubresource(sr).
		WithObjects(sr).
		WithInterceptorFuncs(interceptor.Funcs{
			List: func(ctx context.Context, c client.WithWatch, list client.ObjectList, opts ...client.ListOption) error {
				if pml, ok := list.(*metav1.PartialObjectMetadataList); ok && pml.APIVersion == "route.openshift.io/v1" {
					return &meta.NoResourceMatchError{PartialResource: schema.GroupVersionResource{
						Group: "route.openshift.io", Version: "v1", Resource: "routes",
					}}
				}
				return c.List(ctx, list, opts...)
			},
		}).Build()

	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	r := &SemanticRouterReconciler{Client: cl, Scheme: s}

	if _, err := r.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("reconcile pass 1 failed: %v", err)
	}
	if _, err := r.Reconcile(context.Background(), ctrl.Request{NamespacedName: key}); err != nil {
		t.Fatalf("reconcile pass 2 failed: %v", err)
	}

	if r.isOpenShift == nil || *r.isOpenShift {
		t.Fatal("expected isOpenShift verdict cached as false")
	}

	dep := &appsv1.Deployment{}
	if err := cl.Get(context.Background(), key, dep); err != nil {
		t.Fatalf("expected Deployment: %v", err)
	}
	if dep.Spec.Template.Spec.SecurityContext.RunAsUser == nil || *dep.Spec.Template.Spec.SecurityContext.RunAsUser != DefaultRunAsUser {
		t.Errorf("expected standard Kubernetes RunAsUser=%d, got %v", DefaultRunAsUser, dep.Spec.Template.Spec.SecurityContext.RunAsUser)
	}
	route := &routev1.Route{}
	if err := cl.Get(context.Background(), key, route); !apierrors.IsNotFound(err) {
		t.Errorf("Route should not be created on non-OpenShift cluster; got err=%v", err)
	}
}
