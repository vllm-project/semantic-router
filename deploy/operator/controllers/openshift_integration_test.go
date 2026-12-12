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

	"github.com/go-logr/logr"
	routev1 "github.com/openshift/api/route/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// Disabling routes must delete the Route and stop reporting it in status;
// before the fix the status kept routesEnabled=true with the stale hostname.
func TestReconcileRouteClearsStatusWhenRoutesDisabled(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	_ = routev1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-router",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			OpenShift: &vllmv1alpha1.OpenShiftSpec{
				Routes: &vllmv1alpha1.RouteConfig{Enabled: false},
			},
		},
		Status: vllmv1alpha1.SemanticRouterStatus{
			OpenShiftFeatures: &vllmv1alpha1.OpenShiftFeaturesStatus{
				RoutesEnabled: true,
				RouteHostname: "sr.apps.example.com",
			},
		},
	}
	route := &routev1.Route{
		ObjectMeta: metav1.ObjectMeta{
			Name:      sr.Name,
			Namespace: sr.Namespace,
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, route).WithStatusSubresource(sr).Build()

	if err := reconcileRoute(context.Background(), cl, s, sr, true, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileRoute() failed with routes disabled: %v", err)
	}

	if sr.Status.OpenShiftFeatures != nil {
		t.Errorf("OpenShiftFeatures: want cleared, got %+v", sr.Status.OpenShiftFeatures)
	}

	err := cl.Get(context.Background(), types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, &routev1.Route{})
	if !apierrors.IsNotFound(err) {
		t.Errorf("Route: want deleted, got err=%v", err)
	}
}

// The status must also clear when the feature is disabled on a cluster where
// no Route can exist, so a stale report cannot survive the spec change.
func TestReconcileRouteClearsStatusOnStandardKubernetesWhenDisabled(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-router",
			Namespace: "default",
		},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			OpenShift: &vllmv1alpha1.OpenShiftSpec{
				Routes: &vllmv1alpha1.RouteConfig{Enabled: false},
			},
		},
		Status: vllmv1alpha1.SemanticRouterStatus{
			OpenShiftFeatures: &vllmv1alpha1.OpenShiftFeaturesStatus{
				RoutesEnabled: true,
				RouteHostname: "sr.apps.example.com",
			},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).WithStatusSubresource(sr).Build()

	if err := reconcileRoute(context.Background(), cl, s, sr, false, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileRoute() failed on standard Kubernetes: %v", err)
	}

	if sr.Status.OpenShiftFeatures != nil {
		t.Errorf("OpenShiftFeatures: want cleared, got %+v", sr.Status.OpenShiftFeatures)
	}
}

func TestReconcileRouteSkipsCleanupOnStandardKubernetes(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-router",
			Namespace: "default",
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).Build()

	if err := reconcileRoute(context.Background(), cl, s, sr, false, GatewayModeStandalone); err != nil {
		t.Fatalf("reconcileRoute() failed on standard Kubernetes without Route API: %v", err)
	}
}

func TestDeleteRouteIfExistsIgnoresUnavailableRouteAPI(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)

	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-router",
			Namespace: "default",
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).Build()

	if err := deleteRouteIfExists(context.Background(), cl, sr); err != nil {
		t.Fatalf("deleteRouteIfExists() should ignore unavailable Route API: %v", err)
	}
}

// A standalone Router serves inference only on its listener: the management
// API on the api port listens on 127.0.0.1 inside the Pod. The Ingress and the
// Route the reconcile creates must send clients to the listener.
func TestIngressAndRouteSendClientsToTheInferenceListener(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	_ = routev1.AddToScheme(s)
	enabled, openShift := true, true
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "sr", Namespace: "ns"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Ingress: vllmv1alpha1.IngressSpec{Enabled: &enabled, Hosts: []vllmv1alpha1.IngressHost{{
				Host: "router.example.com", Paths: []vllmv1alpha1.IngressPath{{Path: "/"}},
			}}},
			OpenShift: &vllmv1alpha1.OpenShiftSpec{Routes: &vllmv1alpha1.RouteConfig{Enabled: true}},
		},
	}
	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s, isOpenShift: &openShift}
	if _, err := r.reconcileOwnedResources(context.Background(), sr, logr.Discard()); err != nil {
		t.Fatal(err)
	}

	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	ingress, route := &networkingv1.Ingress{}, &routev1.Route{}
	if err := cl.Get(context.Background(), key, ingress); err != nil {
		t.Fatal(err)
	}
	if err := cl.Get(context.Background(), key, route); err != nil {
		t.Fatal(err)
	}
	if got := ingress.Spec.Rules[0].HTTP.Paths[0].Backend.Service.Port.Number; got != 8801 {
		t.Errorf("Ingress backend port = %d, want the listener's 8801", got)
	}
	if got := route.Spec.Port.TargetPort; got != intstr.FromString("http-8801") {
		t.Errorf("Route target port = %s, want the listener's http-8801", got.String())
	}
}

// Migrating a Service created by an older operator must not leave the Route
// pointing at DefaultListenerName while the Service keeps its legacy
// listener identity (issues #7478, #7479 and #7483): the Route has to target
// the port name the Service actually exposes.
func TestRouteTargetsTheServiceListenerPortAfterMigration(t *testing.T) {
	s := runtime.NewScheme()
	_ = scheme.AddToScheme(s)
	_ = vllmv1alpha1.AddToScheme(s)
	_ = routev1.AddToScheme(s)
	openShift := true
	sr := &vllmv1alpha1.SemanticRouter{
		ObjectMeta: metav1.ObjectMeta{Name: "sr", Namespace: "ns"},
		Spec: vllmv1alpha1.SemanticRouterSpec{
			OpenShift: &vllmv1alpha1.OpenShiftSpec{Routes: &vllmv1alpha1.RouteConfig{Enabled: true}},
		},
	}
	legacy := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: corev1.ServiceSpec{
			Ports: []corev1.ServicePort{{
				Name:       "envoy-http",
				Port:       DefaultListenerPort,
				TargetPort: intstr.FromInt32(8801),
				NodePort:   31234,
			}},
		},
	}

	cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, legacy).Build()
	r := &SemanticRouterReconciler{Client: cl, Scheme: s, isOpenShift: &openShift}
	if _, err := r.reconcileOwnedResources(context.Background(), sr, logr.Discard()); err != nil {
		t.Fatal(err)
	}

	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	svc, route := &corev1.Service{}, &routev1.Route{}
	if err := cl.Get(context.Background(), key, svc); err != nil {
		t.Fatal(err)
	}
	if err := cl.Get(context.Background(), key, route); err != nil {
		t.Fatal(err)
	}
	if got := svc.Spec.Ports[0].Name; got != "envoy-http" {
		t.Errorf("Service listener port name = %s, want the preserved envoy-http", got)
	}
	if got := route.Spec.Port.TargetPort; got != intstr.FromString("envoy-http") {
		t.Errorf("Route target port = %s, want the Service's envoy-http", got.String())
	}
}
