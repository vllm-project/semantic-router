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
	"reflect"
	"slices"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"
	gwapiv1 "sigs.k8s.io/gateway-api/apis/v1"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// rolloutCluster runs the full Reconcile against a fake cluster and plays
// the Deployment controller's part by hand: the tests create the
// ReplicaSets and set how many of their Pods exist and are ready.
type rolloutCluster struct {
	t   *testing.T
	ctx context.Context
	cl  client.Client
	r   *SemanticRouterReconciler
	key types.NamespacedName
}

func newRolloutCluster(t *testing.T, sr *vllmv1alpha1.SemanticRouter, objects ...client.Object) *rolloutCluster {
	t.Helper()
	s := newOperatorTestScheme(t)
	if err := gwapiv1.Install(s); err != nil {
		t.Fatal(err)
	}
	gateway := &gwapiv1.Gateway{ObjectMeta: metav1.ObjectMeta{Name: "gateway", Namespace: sr.Namespace}}
	cl := fake.NewClientBuilder().WithScheme(s).
		WithObjects(append([]client.Object{sr, gateway}, objects...)...).
		WithStatusSubresource(&vllmv1alpha1.SemanticRouter{}, &appsv1.Deployment{}, &appsv1.ReplicaSet{}).
		Build()
	return &rolloutCluster{
		t: t, ctx: context.Background(), cl: cl,
		r:   &SemanticRouterReconciler{Client: cl, Scheme: s},
		key: types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace},
	}
}

func rolloutRouter(grpc vllmv1alpha1.PortSpec, env []corev1.EnvVar, args ...string) *vllmv1alpha1.SemanticRouter {
	sr := extProcRouter(grpc, args...)
	sr.ObjectMeta = metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")}
	sr.Spec.Env = env
	sr.Spec.Gateway = &vllmv1alpha1.GatewaySpec{ExistingRef: &vllmv1alpha1.GatewayReference{Name: "gateway", Namespace: "default"}}
	return sr
}

// reconcile runs Reconcile as the controller would after an event.
func (c *rolloutCluster) reconcile() {
	c.t.Helper()
	for range 3 {
		result, err := c.r.Reconcile(c.ctx, reconcile.Request{NamespacedName: c.key})
		if err != nil {
			c.t.Fatalf("Reconcile: %v", err)
		}
		if !result.Requeue { //nolint:staticcheck // SA1019: Reconcile still requeues this way for the initial status
			return
		}
	}
}

func (c *rolloutCluster) router() *vllmv1alpha1.SemanticRouter {
	c.t.Helper()
	sr := &vllmv1alpha1.SemanticRouter{}
	if err := c.cl.Get(c.ctx, c.key, sr); err != nil {
		c.t.Fatal(err)
	}
	return sr
}

// edit changes the SemanticRouter spec, as kubectl edit would.
func (c *rolloutCluster) edit(change func(*vllmv1alpha1.SemanticRouter)) {
	c.t.Helper()
	sr := c.router()
	change(sr)
	if err := c.cl.Update(c.ctx, sr); err != nil {
		c.t.Fatal(err)
	}
}

func (c *rolloutCluster) deployment() *appsv1.Deployment {
	c.t.Helper()
	deployment := &appsv1.Deployment{}
	if err := c.cl.Get(c.ctx, c.key, deployment); err != nil {
		c.t.Fatal(err)
	}
	return deployment
}

func (c *rolloutCluster) service() *corev1.Service {
	c.t.Helper()
	svc := &corev1.Service{}
	if err := c.cl.Get(c.ctx, c.key, svc); err != nil {
		c.t.Fatal(err)
	}
	return svc
}

func (c *rolloutCluster) grpcTarget() intstr.IntOrString {
	c.t.Helper()
	for _, port := range c.service().Spec.Ports {
		if port.Name == "grpc" {
			return port.TargetPort
		}
	}
	c.t.Fatalf("the Service has no grpc port: %+v", c.service().Spec.Ports)
	return intstr.IntOrString{}
}

func (c *rolloutCluster) expectGRPCTarget(step string, want intstr.IntOrString) {
	c.t.Helper()
	if got := c.grpcTarget(); got != want {
		c.t.Fatalf("%s: grpc Service targetPort = %v, want %v", step, got, want)
	}
}

// startReplicaSet creates a ReplicaSet of the Deployment's current Pod
// template, as the Deployment controller does when the template changes.
func (c *rolloutCluster) startReplicaSet(name string, replicas, ready int32) {
	c.t.Helper()
	deployment := c.deployment()
	template := deployment.Spec.Template.DeepCopy()
	template.Labels[appsv1.DefaultDeploymentUniqueLabelKey] = name
	c.createReplicaSet(deployment, name, *template, replicas, ready)
}

func (c *rolloutCluster) createReplicaSet(deployment *appsv1.Deployment, name string, template corev1.PodTemplateSpec, replicas, ready int32) {
	c.t.Helper()
	rs := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: deployment.Namespace, Labels: template.Labels},
		Spec:       appsv1.ReplicaSetSpec{Replicas: ptr.To(replicas), Template: template},
	}
	if err := controllerutil.SetControllerReference(deployment, rs, c.r.Scheme); err != nil {
		c.t.Fatal(err)
	}
	if err := c.cl.Create(c.ctx, rs); err != nil {
		c.t.Fatal(err)
	}
	c.scaleReplicaSet(name, replicas, ready)
}

// scaleReplicaSet sets how many of the ReplicaSet's Pods exist and are ready.
func (c *rolloutCluster) scaleReplicaSet(name string, replicas, ready int32) {
	c.t.Helper()
	rs := &appsv1.ReplicaSet{}
	if err := c.cl.Get(c.ctx, types.NamespacedName{Name: name, Namespace: c.key.Namespace}, rs); err != nil {
		c.t.Fatal(err)
	}
	rs.Spec.Replicas = ptr.To(replicas)
	if err := c.cl.Update(c.ctx, rs); err != nil {
		c.t.Fatal(err)
	}
	rs.Status = appsv1.ReplicaSetStatus{Replicas: replicas, ReadyReplicas: ready, AvailableReplicas: ready}
	if err := c.cl.Status().Update(c.ctx, rs); err != nil {
		c.t.Fatal(err)
	}
}

func (c *rolloutCluster) deleteService() {
	c.t.Helper()
	if err := c.cl.Delete(c.ctx, c.service()); err != nil {
		c.t.Fatal(err)
	}
}

// legacyRouterObjects returns what an Operator release before #8078 left
// for sr: a Deployment whose Router declares and probes grpc on 50051
// whatever -port spec.args give it, one ready ReplicaSet of it, and a
// Service whose grpc port targets spec.service.grpc.targetPort by number.
func legacyRouterObjects(t *testing.T, sr *vllmv1alpha1.SemanticRouter) []client.Object {
	t.Helper()
	return legacyRouterObjectsWithPods(t, sr, 1)
}

func legacyRouterObjectsWithPods(t *testing.T, sr *vllmv1alpha1.SemanticRouter, pods int32) []client.Object {
	t.Helper()
	r := &SemanticRouterReconciler{Scheme: newOperatorTestScheme(t)}
	deployment := r.generateDeployment(sr, GatewayModeIntegration)
	deployment.UID = types.UID("deployment-uid")
	if err := controllerutil.SetControllerReference(sr, deployment, r.Scheme); err != nil {
		t.Fatal(err)
	}
	// Probes are off by default; with them on 50051 the legacy Pods of these
	// CRs would never have become ready.
	router := &deployment.Spec.Template.Spec.Containers[0]
	router.Args = append(routerGatewayArgs(GatewayModeIntegration), sr.Spec.Args...)
	router.Ports[0].ContainerPort = DefaultGRPCPort
	router.StartupProbe, router.LivenessProbe, router.ReadinessProbe = nil, nil, nil

	template := *deployment.Spec.Template.DeepCopy()
	template.Labels[appsv1.DefaultDeploymentUniqueLabelKey] = "legacy"
	legacy := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: "router-legacy", Namespace: sr.Namespace, Labels: template.Labels},
		Spec:       appsv1.ReplicaSetSpec{Replicas: ptr.To(pods), Template: template},
		Status:     appsv1.ReplicaSetStatus{Replicas: pods, ReadyReplicas: pods, AvailableReplicas: pods},
	}
	if err := controllerutil.SetControllerReference(deployment, legacy, r.Scheme); err != nil {
		t.Fatal(err)
	}

	svc := r.generateService(sr, GatewayModeIntegration)
	svc.Spec.Ports[0].TargetPort = intstr.FromInt32(servicePortOrDefault(sr.Spec.Service.GRPC.TargetPort, DefaultGRPCPort))
	if err := controllerutil.SetControllerReference(sr, svc, r.Scheme); err != nil {
		t.Fatal(err)
	}
	return []client.Object{deployment, legacy, svc}
}

// A CR that worked around #8078 with -port=50061 in spec.args runs Pods that
// serve 50061 but declare grpc on 50051. Its Service keeps a numeric target
// that ready Pods serve through every step of an upgrade that also moves the
// port, Service recreation included, and only targets the named port once
// every Pod declares the port it serves.
func TestGRPCServiceTargetThroughLegacyUpgradeAndPortChange(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil, "-port=50061")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)

	c.reconcile()
	c.expectGRPCTarget("the upgraded Operator, before any new Pod", intstr.FromInt32(50061))

	// The user moves the port and drops the workaround while only the legacy
	// Pod is ready.
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Service.GRPC.TargetPort = 50071
		sr.Spec.Args = nil
	})
	c.reconcile()
	c.reconcile()
	c.expectGRPCTarget("port change, no new Pod yet", intstr.FromInt32(50061))
	if args := c.deployment().Spec.Template.Spec.Containers[0].Args; !slices.Contains(args, "-port=50071") {
		t.Fatalf("Deployment args = %v, want -port=50071", args)
	}

	c.startReplicaSet("router-new", 1, 0)
	c.reconcile()
	c.expectGRPCTarget("new Pod not ready", intstr.FromInt32(50061))

	// A Service recreated now must not resolve grpc to 50051 on the legacy Pod.
	c.deleteService()
	c.reconcile()
	c.expectGRPCTarget("Service recreated while only the legacy Pod is ready", intstr.FromInt32(50061))

	c.scaleReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("new Pod ready, legacy Pod still running", intstr.FromInt32(50071))

	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromString("grpc"))
}

// The same workaround through a variable spec.env sets literally.
func TestGRPCServiceTargetThroughLegacyUpgradeWithEnvPort(t *testing.T) {
	env := []corev1.EnvVar{{Name: "ROUTER_PORT", Value: "50061"}}
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "-port=$(ROUTER_PORT)")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)

	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	c.startReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("both Pods ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromString("grpc"))
}

// When the whole -port flag comes from a ConfigMap, the Operator cannot tell
// which port any Pod serves. The Service keeps the numeric target that works,
// through the upgrade, after it, and when it is recreated.
func TestGRPCServiceTargetKeepsWorkingPortForFlagFromValueFrom(t *testing.T) {
	env := []corev1.EnvVar{{Name: "PORT_FLAG", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router-flags"}, Key: "port"},
	}}}
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "$(PORT_FLAG)")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)

	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	c.startReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("both Pods ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromInt32(50061))
	c.deleteService()
	c.reconcile()
	c.expectGRPCTarget("Service recreated", intstr.FromInt32(50061))

	// The Operator still passes the target port ahead of spec.args, so the
	// Router serves it unless the ConfigMap sets another -port.
	args := c.deployment().Spec.Template.Spec.Containers[0].Args
	if want := []string{"-gateway=extproc", "-port=50061", "$(PORT_FLAG)"}; !reflect.DeepEqual(args, want) {
		t.Fatalf("Deployment args = %v, want %v", args, want)
	}

	// A later port change follows the new Pods, which the Operator generated
	// for the target port it trusts, once they are as many as the old ones.
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
	c.reconcile()
	c.startReplicaSet("router-next", 1, 0)
	c.reconcile()
	c.expectGRPCTarget("port change, new Pod not ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-next", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("port change, both Pods ready", intstr.FromInt32(50071))
	c.scaleReplicaSet("router-new", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("port change complete", intstr.FromInt32(50071))
}

// A numeric target reaches every Pod, so with several replicas it stays on
// the port most ready Pods serve while a port change rolls out over legacy
// Pods, and moves once the new Pods are as many.
func TestGRPCServiceTargetFollowsMostReadyPods(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil, "-port=50061")
	c := newRolloutCluster(t, sr, legacyRouterObjectsWithPods(t, sr, 3)...)
	c.reconcile()
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Service.GRPC.TargetPort = 50071
		sr.Spec.Args = nil
	})
	c.reconcile()
	c.startReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("3 legacy and 1 new Pod ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-legacy", 2, 2)
	c.scaleReplicaSet("router-new", 2, 2)
	c.reconcile()
	c.expectGRPCTarget("2 legacy and 2 new Pods ready", intstr.FromInt32(50071))
	c.scaleReplicaSet("router-legacy", 1, 1)
	c.scaleReplicaSet("router-new", 3, 3)
	c.reconcile()
	c.expectGRPCTarget("1 legacy and 3 new Pods ready", intstr.FromInt32(50071))
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromString("grpc"))
}

// Pods that declare the port they serve keep the named target, which
// follows each Pod while a port change rolls out.
func TestGRPCServiceTargetStaysNamedForPortChangeAfterFix(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		name := "installed after #8078"
		if legacy {
			// These Pods serve 50051, the port they declare.
			name = "pre-#8078 Pods on the default port"
		}
		t.Run(name, func(t *testing.T) {
			sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil)
			var objects []client.Object
			if legacy {
				objects = legacyRouterObjects(t, sr)
			}
			c := newRolloutCluster(t, sr, objects...)
			c.reconcile()
			if !legacy {
				c.startReplicaSet("router-a", 1, 1)
				c.reconcile()
			}
			c.expectGRPCTarget("before the port change", intstr.FromString("grpc"))

			c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
			c.reconcile()
			c.startReplicaSet("router-b", 1, 0)
			c.reconcile()
			c.expectGRPCTarget("new Pod not ready", intstr.FromString("grpc"))
			c.scaleReplicaSet("router-b", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("both Pods ready", intstr.FromString("grpc"))
		})
	}
}

// A port the Router cannot serve is refused with everything that sends it
// traffic: a standalone Router switched to extproc mode on its API port keeps
// its Deployment and its Service, 8801 listener included. Fixing the port
// applies the switch.
func TestRefusedPortKeepsTrafficOnRunningRouter(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{}, nil)
	sr.Spec.Gateway = nil
	sr.Spec.Ingress = vllmv1alpha1.IngressSpec{Enabled: ptr.To(true), Hosts: []vllmv1alpha1.IngressHost{{
		Host: "router.example.com", Paths: []vllmv1alpha1.IngressPath{{Path: "/", PathType: string(networkingv1.PathTypePrefix)}},
	}}}
	c := newRolloutCluster(t, sr)
	c.reconcile()
	c.startReplicaSet("router-standalone", 1, 1)
	c.reconcile()
	deployment, svc, ingress := c.deployment(), c.service(), c.ingress()
	if _, ok := servicePortNamed(svc, DefaultListenerName); !ok {
		t.Fatalf("standalone Service ports = %+v, want the %s listener", svc.Spec.Ports, DefaultListenerName)
	}

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Gateway = &vllmv1alpha1.GatewaySpec{ExistingRef: &vllmv1alpha1.GatewayReference{Name: "gateway", Namespace: "default"}}
		sr.Spec.Service.GRPC.TargetPort = DefaultAPIPort
	})
	c.reconcile()
	if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
	}
	if got := c.deployment(); !reflect.DeepEqual(got.Spec, deployment.Spec) {
		t.Fatalf("the refused spec changed the Deployment: args %v", got.Spec.Template.Spec.Containers[0].Args)
	}
	if got := c.service(); !reflect.DeepEqual(got.Spec, svc.Spec) {
		t.Fatalf("the refused spec changed the Service ports from %+v to %+v", svc.Spec.Ports, got.Spec.Ports)
	}
	if got := c.ingress(); !reflect.DeepEqual(got.Spec, ingress.Spec) {
		t.Fatalf("the refused spec changed the Ingress from %+v to %+v", ingress.Spec, got.Spec)
	}

	// Changes that do not depend on the refused port still apply to what
	// the running Pods serve: a deleted Service comes back as it was.
	c.deleteService()
	c.reconcile()
	if got := c.service(); !reflect.DeepEqual(got.Spec.Ports, svc.Spec.Ports) {
		t.Fatalf("Service recreated while refused with ports %+v, want %+v", got.Spec.Ports, svc.Spec.Ports)
	}

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50061 })
	c.reconcile()
	if meta.FindStatusCondition(c.router().Status.Conditions, typeRouterPortConflict) != nil {
		t.Fatalf("%s stayed after the port was fixed", typeRouterPortConflict)
	}
	if args := c.deployment().Spec.Template.Spec.Containers[0].Args; !slices.Contains(args, "-port=50061") {
		t.Fatalf("Deployment args = %v, want extproc with -port=50061", args)
	}
	if _, ok := servicePortNamed(c.service(), "grpc"); !ok {
		t.Fatalf("Service ports = %+v, want the grpc port after the fix", c.service().Spec.Ports)
	}
}

func (c *rolloutCluster) ingress() *networkingv1.Ingress {
	c.t.Helper()
	ingress := &networkingv1.Ingress{}
	if err := c.cl.Get(c.ctx, c.key, ingress); err != nil {
		c.t.Fatal(err)
	}
	return ingress
}

// A port refused while a rollout over legacy Pods is under way does not stop
// the rollout the Deployment controller already runs. The Service keeps
// following the Pods that serve, and an Ingress the user turns off goes.
func TestRefusedPortDuringLegacyRollout(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil, "-port=50061")
	sr.Spec.Ingress = vllmv1alpha1.IngressSpec{Enabled: ptr.To(true), Hosts: []vllmv1alpha1.IngressHost{{
		Host: "router.example.com", Paths: []vllmv1alpha1.IngressPath{{Path: "/", PathType: string(networkingv1.PathTypePrefix)}},
	}}}
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	c.reconcile()
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Service.GRPC.TargetPort = 50071
		sr.Spec.Args = nil
	})
	c.reconcile()
	c.startReplicaSet("router-new", 1, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout started", intstr.FromInt32(50061))

	deployment := c.deployment()
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Service.GRPC.TargetPort = DefaultAPIPort
		sr.Spec.Ingress.Enabled = ptr.To(false)
	})
	c.reconcile()
	if got := c.deployment(); !reflect.DeepEqual(got.Spec, deployment.Spec) {
		t.Fatalf("the refused spec changed the Deployment: args %v", got.Spec.Template.Spec.Containers[0].Args)
	}
	if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
	}
	c.expectGRPCTarget("port refused", intstr.FromInt32(50061))
	if err := c.cl.Get(c.ctx, c.key, &networkingv1.Ingress{}); !apierrors.IsNotFound(err) {
		t.Fatalf("Ingress after it was turned off: %v, want it deleted", err)
	}

	c.scaleReplicaSet("router-new", 1, 1)
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout finished while refused", intstr.FromString("grpc"))
}

// A spec refused before any Router ran creates nothing that would send
// traffic to it.
func TestRefusedPortOnFirstInstall(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, nil)
	sr.Spec.Ingress = vllmv1alpha1.IngressSpec{Enabled: ptr.To(true), Hosts: []vllmv1alpha1.IngressHost{{
		Host: "router.example.com", Paths: []vllmv1alpha1.IngressPath{{Path: "/", PathType: string(networkingv1.PathTypePrefix)}},
	}}}
	c := newRolloutCluster(t, sr)
	c.reconcile()
	if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
	}
	for _, obj := range []client.Object{&appsv1.Deployment{}, &corev1.Service{}, &networkingv1.Ingress{}} {
		if err := c.cl.Get(c.ctx, c.key, obj); !apierrors.IsNotFound(err) {
			t.Fatalf("%T on a refused first install: %v, want none", obj, err)
		}
	}
}

// A pinned image from before standalone mode keeps its template, with the
// Envoy sidecar on 8801 next to a Router that declares grpc. Refusing a switch
// to extproc mode keeps its 8801 listener in the Service.
func TestRefusedPortKeepsLegacyEnvoyListener(t *testing.T) {
	const img = "example.test/router:legacy"
	sr := rolloutRouter(vllmv1alpha1.PortSpec{}, nil)
	sr.Spec.Gateway = nil
	sr.Spec.Image = vllmv1alpha1.ImageSpec{Repository: img}

	s := newOperatorTestScheme(t)
	labels := semanticRouterLabels(sr)
	dep := &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("dep")},
		Spec: appsv1.DeploymentSpec{
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name: "semantic-router", Image: img, Args: []string{"-config=/etc/config.yaml"},
					Ports: []corev1.ContainerPort{{Name: "grpc", ContainerPort: 50051}, {Name: "api", ContainerPort: 8080}},
				}, {
					Name: "envoy-proxy", Image: "envoyproxy/envoy:v1.35.3",
					Ports: []corev1.ContainerPort{{Name: "envoy-http", ContainerPort: 8801}},
				}}},
			},
		},
	}
	if err := controllerutil.SetControllerReference(sr, dep, s); err != nil {
		t.Fatal(err)
	}
	tpl := *dep.Spec.Template.DeepCopy()
	tpl.Labels = map[string]string{"app.kubernetes.io/name": "semantic-router", "app.kubernetes.io/instance": sr.Name, appsv1.DefaultDeploymentUniqueLabelKey: "legacy"}
	rs := &appsv1.ReplicaSet{
		ObjectMeta: metav1.ObjectMeta{Name: "router-legacy", Namespace: sr.Namespace, Labels: tpl.Labels},
		Spec:       appsv1.ReplicaSetSpec{Replicas: ptr.To[int32](1), Template: tpl},
		Status:     appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1, AvailableReplicas: 1},
	}
	if err := controllerutil.SetControllerReference(dep, rs, s); err != nil {
		t.Fatal(err)
	}
	svc := &corev1.Service{
		ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
		Spec: corev1.ServiceSpec{
			Selector: map[string]string{"app.kubernetes.io/name": "semantic-router", "app.kubernetes.io/instance": sr.Name},
			Ports: []corev1.ServicePort{
				{Name: "grpc", Port: 50051, TargetPort: intstr.FromInt(50051), Protocol: corev1.ProtocolTCP},
				{Name: "api", Port: 8080, TargetPort: intstr.FromInt(8080), Protocol: corev1.ProtocolTCP},
				{Name: "envoy-http", Port: 8801, TargetPort: intstr.FromInt(8801), Protocol: corev1.ProtocolTCP},
			},
		},
	}
	if err := controllerutil.SetControllerReference(sr, svc, s); err != nil {
		t.Fatal(err)
	}
	c := newRolloutCluster(t, sr, []client.Object{dep, rs, svc}...)
	c.reconcile()
	if _, ok := servicePortNamed(c.service(), "envoy-http"); !ok {
		t.Fatalf("Service ports before the refused spec = %+v, want envoy-http", c.service().Spec.Ports)
	}
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Gateway = &vllmv1alpha1.GatewaySpec{ExistingRef: &vllmv1alpha1.GatewayReference{Name: "gateway", Namespace: "default"}}
		sr.Spec.Service.GRPC.TargetPort = DefaultAPIPort
	})
	c.reconcile()
	if got := c.router().Status.GatewayMode; got != GatewayModeStandalone {
		t.Fatalf("status.gatewayMode = %q while the Pods serve standalone, want %q", got, GatewayModeStandalone)
	}
	if _, ok := servicePortNamed(c.service(), "envoy-http"); !ok {
		t.Fatalf("refused spec dropped the 8801 listener the running Pods serve: ports %+v", c.service().Spec.Ports)
	}
}

// A Service recreated while a port change rolls out over Pods whose -port the
// Operator cannot read keeps the numeric target those Pods serve: the
// Operator recorded it on the Deployment.
func TestGRPCServiceRecreatedDuringPortChangeWithUnreadablePort(t *testing.T) {
	fromConfigMap := &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router-flags"}, Key: "port"},
	}
	for name, test := range map[string]struct {
		env  string
		args []string
	}{
		"whole flag from a ConfigMap": {env: "PORT_FLAG", args: []string{"$(PORT_FLAG)"}},
		"-port from a ConfigMap":      {env: "PORT", args: []string{"-port=$(PORT)"}},
	} {
		t.Run(name, func(t *testing.T) {
			env := []corev1.EnvVar{{Name: test.env, ValueFrom: fromConfigMap}}
			c := newRolloutCluster(t, rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, test.args...))
			c.reconcile()
			c.startReplicaSet("router-a", 2, 2)
			c.reconcile()
			c.expectGRPCTarget("installed", intstr.FromInt32(50061))

			c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
			c.reconcile()
			c.startReplicaSet("router-b", 1, 0)
			c.reconcile()
			c.expectGRPCTarget("port change, new Pod not ready", intstr.FromInt32(50061))
			c.deleteService()
			c.reconcile()
			c.expectGRPCTarget("Service recreated, only 50061 Pods ready", intstr.FromInt32(50061))

			c.scaleReplicaSet("router-b", 2, 2)
			c.scaleReplicaSet("router-a", 0, 0)
			c.reconcile()
			c.expectGRPCTarget("port change complete", intstr.FromInt32(50071))
		})
	}
}

// Pods from before #8078 whose -port came from a ConfigMap variable keep the
// numeric target through the upgrade and a Service recreation.
func TestGRPCServiceTargetThroughLegacyUpgradeWithValueFromPort(t *testing.T) {
	env := []corev1.EnvVar{{Name: "ROUTER_PORT", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "ports"}, Key: "router"},
	}}}
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "-port=$(ROUTER_PORT)")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	c.deleteService()
	c.reconcile()
	c.expectGRPCTarget("Service recreated", intstr.FromInt32(50061))
	c.startReplicaSet("router-new", 1, 1)
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromInt32(50061))
}

// A Service in the mode the running Pods serve still takes the changes that
// do not depend on the refused port.
func TestRefusedPortAppliesOtherServiceChanges(t *testing.T) {
	c := newRolloutCluster(t, rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil))
	c.reconcile()
	c.startReplicaSet("router-a", 1, 1)
	c.reconcile()
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Service.GRPC.TargetPort = DefaultAPIPort
		sr.Spec.Service.GRPC.Port = 50052
		sr.Spec.Service.Type = corev1.ServiceTypeNodePort
	})
	c.reconcile()
	grpc, _ := servicePortNamed(c.service(), "grpc")
	if c.service().Spec.Type != corev1.ServiceTypeNodePort || grpc.Port != 50052 || grpc.TargetPort != intstr.FromString("grpc") {
		t.Fatalf("Service type %s, grpc port %+v; want NodePort and 50052 to the named grpc port", c.service().Spec.Type, grpc)
	}
}

func servicePortNamed(svc *corev1.Service, name string) (corev1.ServicePort, bool) {
	for _, port := range svc.Spec.Ports {
		if port.Name == name {
			return port, true
		}
	}
	return corev1.ServicePort{}, false
}

// A change to one of the Router's ReplicaSets reconciles the Router, so the
// grpc Service target does not wait for a Deployment event.
func TestRouterForReplicaSet(t *testing.T) {
	rs := func(labels map[string]string, owner *metav1.OwnerReference) *appsv1.ReplicaSet {
		r := &appsv1.ReplicaSet{ObjectMeta: metav1.ObjectMeta{Name: "router-abc", Namespace: "ns", Labels: labels}}
		if owner != nil {
			r.OwnerReferences = []metav1.OwnerReference{*owner}
		}
		return r
	}
	routerLabels := semanticRouterLabels(&vllmv1alpha1.SemanticRouter{ObjectMeta: metav1.ObjectMeta{Name: "router"}})
	deployment := &metav1.OwnerReference{APIVersion: "apps/v1", Kind: "Deployment", Name: "router", Controller: ptr.To(true)}
	got := routerForReplicaSet(context.Background(), rs(routerLabels, deployment))
	if want := []reconcile.Request{{NamespacedName: types.NamespacedName{Namespace: "ns", Name: "router"}}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("routerForReplicaSet() = %v, want %v", got, want)
	}
	for name, other := range map[string]*appsv1.ReplicaSet{
		"another app": rs(map[string]string{"app.kubernetes.io/name": "other"}, deployment),
		"no owner":    rs(routerLabels, nil),
		"not owned by a Deployment": rs(routerLabels, &metav1.OwnerReference{
			APIVersion: "apps/v1", Kind: "StatefulSet", Name: "router", Controller: ptr.To(true),
		}),
	} {
		if got := routerForReplicaSet(context.Background(), other); got != nil {
			t.Errorf("%s: routerForReplicaSet() = %v, want none", name, got)
		}
	}
}

func TestPreferredExtProcPort(t *testing.T) {
	const newPods, current = 50071, 50061
	for _, test := range []struct {
		port, other int32
		want        bool
	}{
		{port: newPods, other: current, want: true},
		{port: current, other: newPods, want: false},
		{port: current, other: 50099, want: true},
		{port: 50099, other: current, want: false},
		{port: 50098, other: 50099, want: true},
		{port: 50099, other: 50098, want: false},
	} {
		if got := preferredExtProcPort(test.port, test.other, newPods, current); got != test.want {
			t.Errorf("preferredExtProcPort(%d, %d) = %v, want %v", test.port, test.other, got, test.want)
		}
	}
}

func TestReplicaSetHasPods(t *testing.T) {
	for _, test := range []struct {
		status appsv1.ReplicaSetStatus
		want   bool
	}{
		{status: appsv1.ReplicaSetStatus{}, want: false},
		{status: appsv1.ReplicaSetStatus{Replicas: 1}, want: true},
		{status: appsv1.ReplicaSetStatus{ReadyReplicas: 1}, want: true},
		{status: appsv1.ReplicaSetStatus{TerminatingReplicas: ptr.To(int32(1))}, want: true},
		{status: appsv1.ReplicaSetStatus{TerminatingReplicas: ptr.To(int32(0))}, want: false},
	} {
		if got := replicaSetHasPods(&appsv1.ReplicaSet{Status: test.status}); got != test.want {
			t.Errorf("replicaSetHasPods(%+v) = %v, want %v", test.status, got, test.want)
		}
	}
}
