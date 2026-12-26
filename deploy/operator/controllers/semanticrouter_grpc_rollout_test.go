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
	"strconv"
	"strings"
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
	// configMap holds the values valueFrom variables get, as the kubelet
	// reads them when a Pod starts.
	configMap map[string]string
	// serves is the port each ReplicaSet's Pods serve ext_proc on, worked
	// out when the ReplicaSet is created, without the Operator's code.
	serves map[string]int32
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
		r:         &SemanticRouterReconciler{Client: cl, Scheme: s},
		key:       types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace},
		configMap: map[string]string{}, serves: map[string]int32{},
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
	c.expectReadyPodsServeTarget(step)
}

// expectReadyPodsServeTarget checks that every ready Pod the Service selects
// serves ext_proc on the port the grpc targetPort resolves to for it: the
// number, or the Pod's own grpc container port.
func (c *rolloutCluster) expectReadyPodsServeTarget(step string) {
	c.t.Helper()
	target := c.grpcTarget()
	replicaSets := &appsv1.ReplicaSetList{}
	if err := c.cl.List(c.ctx, replicaSets, client.InNamespace(c.key.Namespace)); err != nil {
		c.t.Fatal(err)
	}
	for _, rs := range replicaSets.Items {
		if rs.Status.ReadyReplicas == 0 {
			continue
		}
		resolved := target.IntVal
		if target.Type == intstr.String {
			resolved = 0
			for _, port := range rs.Spec.Template.Spec.Containers[0].Ports {
				if port.Name == target.StrVal {
					resolved = port.ContainerPort
				}
			}
		}
		serves, ok := c.serves[rs.Name]
		if !ok {
			// Created with the cluster: the Pods started with c.configMap
			// as the test set it first.
			serves = c.podServes(&rs.Spec.Template)
			c.serves[rs.Name] = serves
		}
		if resolved != serves {
			c.t.Fatalf("%s: %d ready Pods of %s serve ext_proc on %d, but the grpc Service port sends them to %d",
				step, rs.Status.ReadyReplicas, rs.Name, serves, resolved)
		}
	}
}

// podServes is the port a Router Pod of template serves ext_proc on, worked
// out the simple way: expand $(VAR) with the container's env and
// c.configMap, then read flags as Go's flag package does (it stops at "--"
// and at the first non-flag argument, and a bool flag takes a value only as
// -name=value); the last -port wins, else 50051. A template without a grpc
// port (standalone) serves no ext_proc: 0.
func (c *rolloutCluster) podServes(template *corev1.PodTemplateSpec) int32 {
	container := template.Spec.Containers[0]
	grpc := false
	for _, port := range container.Ports {
		grpc = grpc || port.Name == "grpc"
	}
	if !grpc {
		return 0
	}
	values := map[string]string{}
	for _, v := range container.Env {
		if v.ValueFrom != nil {
			values[v.Name] = c.configMap[v.Name]
		} else {
			values[v.Name] = v.Value
		}
	}
	args := make([]string, len(container.Args))
	for i, arg := range container.Args {
		for name, value := range values {
			arg = strings.ReplaceAll(arg, "$("+name+")", value)
		}
		args[i] = arg
	}
	boolFlags := map[string]bool{
		"secure": true, "enable-api": true, "management-remote-exposure": true,
		"download-only": true, "validate-config": true, "migrate-config": true,
	}
	served := DefaultGRPCPort
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" || !strings.HasPrefix(arg, "-") || arg == "-" {
			break
		}
		name, value, hasValue := strings.Cut(strings.TrimPrefix(strings.TrimPrefix(arg, "-"), "-"), "=")
		if !hasValue && !boolFlags[name] && i+1 < len(args) {
			i++
			value = args[i]
		}
		if name != "port" {
			continue
		}
		port, err := strconv.ParseInt(value, 10, 32)
		if err != nil {
			c.t.Fatalf("test Pod template has -port=%q", value)
		}
		served = int32(port)
	}
	return served
}

// probedReady is how many of ready Pods the kubelet reports ready: none,
// when a readiness or startup probe checks a grpc port they do not serve.
func probedReady(template *corev1.PodTemplateSpec, serves, ready int32) int32 {
	container := template.Spec.Containers[0]
	declared := int32(0)
	for _, port := range container.Ports {
		if port.Name == "grpc" {
			declared = port.ContainerPort
		}
	}
	for _, probe := range []*corev1.Probe{container.ReadinessProbe, container.StartupProbe} {
		if probe == nil {
			continue
		}
		port := int32(0)
		switch {
		case probe.GRPC != nil:
			port = probe.GRPC.Port
		case probe.TCPSocket != nil && probe.TCPSocket.Port.Type == intstr.String:
			port = declared
		case probe.TCPSocket != nil:
			port = probe.TCPSocket.Port.IntVal
		case probe.HTTPGet != nil && probe.HTTPGet.Port.Type == intstr.Int:
			port = probe.HTTPGet.Port.IntVal
		default:
			continue
		}
		if port != serves {
			return 0
		}
	}
	return ready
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
	c.serves[name] = c.podServes(&template)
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
	if _, ok := c.serves[name]; !ok {
		c.serves[name] = c.podServes(&rs.Spec.Template)
	}
	ready = probedReady(&rs.Spec.Template, c.serves[name], ready)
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
// serve 50061 but declare grpc on 50051. A port change while they run waits:
// new Pods keep serving 50061 and the Service targets it by number, through
// Service recreation, until the legacy Pods are gone; then the port moves
// under the named target. Every step checks that each ready Pod serves the
// port the Service sends it to.
func TestPortChangeWaitsForLegacyPods(t *testing.T) {
	for _, probes := range []bool{true, false} {
		t.Run(map[bool]string{true: "probes on", false: "probes off"}[probes], func(t *testing.T) {
			sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil, "-port=50061")
			if !probes {
				sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
			}
			c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)

			c.reconcile()
			c.expectGRPCTarget("the upgraded Operator, before any new Pod", intstr.FromInt32(50061))

			// The user moves the port and drops the workaround while only the
			// legacy Pod is ready.
			c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
				sr.Spec.Service.GRPC.TargetPort = 50071
				sr.Spec.Args = nil
			})
			c.reconcile()
			c.reconcile()
			c.expectGRPCTarget("port change, no new Pod yet", intstr.FromInt32(50061))
			c.expectTemplatePort("port change deferred", 50061)
			if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeExtProcPortDeferred) {
				t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeExtProcPortDeferred)
			}

			c.startReplicaSet("router-new", 1, 0)
			c.reconcile()
			c.expectGRPCTarget("new Pod not ready", intstr.FromInt32(50061))

			// A Service recreated now must not resolve grpc to 50051 on the
			// legacy Pod.
			c.deleteService()
			c.reconcile()
			c.expectGRPCTarget("Service recreated while only the legacy Pod is ready", intstr.FromInt32(50061))

			c.scaleReplicaSet("router-new", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("new Pod ready, legacy Pod still running", intstr.FromInt32(50061))
			c.expectTemplatePort("legacy Pod still running", 50061)

			c.scaleReplicaSet("router-legacy", 0, 0)
			c.reconcile()
			c.expectGRPCTarget("legacy Pod gone", intstr.FromString("grpc"))
			c.expectTemplatePort("legacy Pod gone", 50071)
			if meta.FindStatusCondition(c.router().Status.Conditions, typeExtProcPortDeferred) != nil {
				t.Fatalf("%s stayed after the legacy Pods were gone", typeExtProcPortDeferred)
			}

			c.startReplicaSet("router-next", 1, 0)
			c.reconcile()
			c.expectGRPCTarget("port change, new Pod not ready", intstr.FromString("grpc"))
			c.scaleReplicaSet("router-next", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("port change, both Pods ready", intstr.FromString("grpc"))
			c.scaleReplicaSet("router-new", 0, 0)
			c.reconcile()
			c.expectGRPCTarget("port change complete", intstr.FromString("grpc"))
		})
	}
}

// expectTemplatePort checks the ext_proc port of the Deployment's Pod
// template: the grpc container port and the port its Router serves.
func (c *rolloutCluster) expectTemplatePort(step string, want int32) {
	c.t.Helper()
	template := &c.deployment().Spec.Template
	declared, _, _, _ := podTemplateGRPCPorts(template)
	if serves := c.podServes(template); declared != want || serves != want {
		c.t.Fatalf("%s: Pod template declares grpc %d and serves %d, want %d", step, declared, serves, want)
	}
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

// When the whole -port flag comes from a ConfigMap, legacy Pods serve the
// port the Service targeted before the upgrade, and the Service keeps it
// until they are gone, Service recreation included. Pods of the new template
// declare the target port the Operator trusts the ConfigMap to set, so a
// later port change, with the ConfigMap updated, follows the named port.
func TestGRPCServiceTargetKeepsWorkingPortForFlagFromValueFrom(t *testing.T) {
	env := []corev1.EnvVar{{Name: "PORT_FLAG", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router-flags"}, Key: "port"},
	}}}
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "$(PORT_FLAG)")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	c.configMap["PORT_FLAG"] = "-port=50061"

	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	c.deleteService()
	c.reconcile()
	c.expectGRPCTarget("Service recreated, legacy Pod ready", intstr.FromInt32(50061))
	c.startReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("both Pods ready", intstr.FromInt32(50061))

	// The Operator still passes the target port ahead of spec.args, so the
	// Router serves it unless the ConfigMap sets another -port.
	args := c.deployment().Spec.Template.Spec.Containers[0].Args
	if want := []string{"-gateway=extproc", "-port=50061", "$(PORT_FLAG)"}; !reflect.DeepEqual(args, want) {
		t.Fatalf("Deployment args = %v, want %v", args, want)
	}

	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromString("grpc"))

	c.configMap["PORT_FLAG"] = "-port=50071"
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
	c.reconcile()
	c.startReplicaSet("router-next", 1, 0)
	c.reconcile()
	c.expectGRPCTarget("port change, new Pod not ready", intstr.FromString("grpc"))
	c.scaleReplicaSet("router-next", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("port change, both Pods ready", intstr.FromString("grpc"))
	c.scaleReplicaSet("router-new", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("port change complete", intstr.FromString("grpc"))
}

// With several replicas, the 2 legacy / 2 new step of a rollout sends every
// connection to a Pod that serves its target: the new Pods serve the
// legacy port too until the legacy Pods are gone.
func TestPortChangeWaitsForLegacyPodsWithReplicas(t *testing.T) {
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
	c.expectGRPCTarget("2 legacy and 2 new Pods ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-legacy", 1, 1)
	c.scaleReplicaSet("router-new", 3, 3)
	c.reconcile()
	c.expectGRPCTarget("1 legacy and 3 new Pods ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("legacy Pods gone", intstr.FromString("grpc"))
	c.expectTemplatePort("legacy Pods gone", 50071)
	c.startReplicaSet("router-next", 2, 2)
	c.scaleReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("port change rolling out", intstr.FromString("grpc"))
}

// A -port in spec.args that moves the port while legacy Pods run waits too:
// the Operator adds -port with the legacy port after spec.args, which the
// Router reads last. The same holds for a -port from a ConfigMap, whatever
// the ConfigMap says.
func TestPortChangeInArgsWaitsForLegacyPods(t *testing.T) {
	fromConfigMap := []corev1.EnvVar{{Name: "P", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "ports"}, Key: "router"},
	}}}
	for name, test := range map[string]struct {
		args   []string
		env    []corev1.EnvVar
		probes bool
	}{
		"-port in spec.args":                {args: []string{"-port=50071"}, probes: true},
		"-port from a ConfigMap":            {args: []string{"-port=$(P)"}, env: fromConfigMap, probes: true},
		"-port from a ConfigMap, no probes": {args: []string{"-port=$(P)"}, env: fromConfigMap},
	} {
		t.Run(name, func(t *testing.T) {
			sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil, "-port=50061")
			if !test.probes {
				sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
			}
			c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
			c.reconcile()
			c.configMap["P"] = "50071"
			c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
				sr.Spec.Service.GRPC.TargetPort = 50071
				sr.Spec.Args, sr.Spec.Env = test.args, test.env
			})
			c.reconcile()
			c.expectTemplatePort("port change deferred", 50061)
			c.expectGRPCTarget("port change deferred, legacy Pod ready", intstr.FromInt32(50061))
			if got := c.router().Status.Phase; got == "Progressing" {
				t.Fatalf("status.phase = %q for a deferred port change that rolls out", got)
			}
			c.startReplicaSet("router-new", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("new Pod ready", intstr.FromInt32(50061))
			c.scaleReplicaSet("router-legacy", 0, 0)
			c.reconcile()
			c.expectTemplatePort("legacy Pod gone", 50071)
			c.expectGRPCTarget("legacy Pod gone", intstr.FromString("grpc"))
			c.startReplicaSet("router-next", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("port change rolling out", intstr.FromString("grpc"))
		})
	}
}

// When the Router may not read a -port added after spec.args, here because
// the whole flag comes from a ConfigMap, new Pods cannot be made to serve the
// legacy port. The running template stays, reported as not progressing, and
// the Service keeps the port the running Pods serve. Setting the port back
// lets the rollout finish; the port change then applies.
func TestPortChangeKeepsTemplateWhenFlagsUnreadable(t *testing.T) {
	fromConfigMap := []corev1.EnvVar{{Name: "PORT_FLAG", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "flags"}, Key: "port"},
	}}}
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, fromConfigMap, "$(PORT_FLAG)")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	c.configMap["PORT_FLAG"] = "-port=50061"
	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	before := c.deployment().Spec

	c.configMap["PORT_FLAG"] = "-port=50071"
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
	c.reconcile()
	if got := c.deployment().Spec; !reflect.DeepEqual(got, before) {
		t.Fatalf("Deployment args = %v, want the running template kept", got.Template.Spec.Containers[0].Args)
	}
	router := c.router()
	deferred := meta.FindStatusCondition(router.Status.Conditions, typeExtProcPortDeferred)
	if deferred == nil || deferred.Reason != reasonExtProcPodTemplateKept || !strings.Contains(deferred.Message, "and any -port in spec.args or a ConfigMap, back to 50061") {
		t.Fatalf("%s = %+v, want the template kept and the way out", typeExtProcPortDeferred, deferred)
	}
	if progressing := meta.FindStatusCondition(router.Status.Conditions, typeProgressingSemanticRouter); progressing == nil ||
		progressing.Status != metav1.ConditionFalse || router.Status.Phase == "Running" {
		t.Fatalf("phase %q, Progressing %+v, want the kept template reported as not progressing", router.Status.Phase, progressing)
	}
	c.expectGRPCTarget("port change kept", intstr.FromInt32(50061))

	c.configMap["PORT_FLAG"] = "-port=50061"
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50061 })
	c.reconcile()
	if meta.FindStatusCondition(c.router().Status.Conditions, typeExtProcPortDeferred) != nil {
		t.Fatalf("%s stayed after the port was set back", typeExtProcPortDeferred)
	}
	c.startReplicaSet("router-new", 1, 1)
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout finished", intstr.FromString("grpc"))

	c.configMap["PORT_FLAG"] = "-port=50071"
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
	c.reconcile()
	c.expectTemplatePort("port change after the rollout", 50071)
	c.startReplicaSet("router-next", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("port change rolling out", intstr.FromString("grpc"))
}

// A deferred port the new spec makes the Router's API port keeps the running
// template, and the condition gives that reason. A refused spec replaces
// the deferral in the status.
func TestDeferredPortConditionMessages(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, nil, "-enable-api=false", "-port=8080")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	c.reconcile()
	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Service.GRPC.TargetPort = 50071
		sr.Spec.Args = nil
	})
	c.reconcile()
	deferred := meta.FindStatusCondition(c.router().Status.Conditions, typeExtProcPortDeferred)
	if deferred == nil || deferred.Reason != reasonExtProcPodTemplateKept || !strings.Contains(deferred.Message, "management API port") {
		t.Fatalf("%s = %+v, want the API port collision as the reason", typeExtProcPortDeferred, deferred)
	}
	c.expectGRPCTarget("kept", intstr.FromInt32(DefaultAPIPort))

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = DefaultMetricsPort })
	c.reconcile()
	if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
	}
	if got := meta.FindStatusCondition(c.router().Status.Conditions, typeExtProcPortDeferred); got != nil {
		t.Fatalf("%s = %+v stayed beside the refusal", typeExtProcPortDeferred, got)
	}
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

// A CR installed after #8078 whose -port comes from a ConfigMap keeps the
// named target through a port change and a Service recreation: every Pod
// declares the port the Operator passed, which it trusts the ConfigMap to
// set. With probes on, a Pod whose ConfigMap says otherwise never becomes
// ready.
func TestPortChangeWithUnreadablePortKeepsNamedTarget(t *testing.T) {
	fromConfigMap := &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router-flags"}, Key: "port"},
	}
	for name, test := range map[string]struct {
		env, before, after string
		args               []string
		probes             bool
	}{
		"whole flag from a ConfigMap":            {env: "PORT_FLAG", before: "-port=50061", after: "-port=50071", args: []string{"$(PORT_FLAG)"}, probes: true},
		"-port from a ConfigMap":                 {env: "PORT", before: "50061", after: "50071", args: []string{"-port=$(PORT)"}, probes: true},
		"whole flag from a ConfigMap, no probes": {env: "PORT_FLAG", before: "-port=50061", after: "-port=50071", args: []string{"$(PORT_FLAG)"}},
		"-port from a ConfigMap, no probes":      {env: "PORT", before: "50061", after: "50071", args: []string{"-port=$(PORT)"}},
	} {
		t.Run(name, func(t *testing.T) {
			env := []corev1.EnvVar{{Name: test.env, ValueFrom: fromConfigMap}}
			sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, test.args...)
			if !test.probes {
				sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
			}
			c := newRolloutCluster(t, sr)
			c.configMap[test.env] = test.before
			c.reconcile()
			c.startReplicaSet("router-a", 2, 2)
			c.reconcile()
			c.expectGRPCTarget("installed", intstr.FromString("grpc"))

			c.configMap[test.env] = test.after
			c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50071 })
			c.reconcile()
			c.startReplicaSet("router-b", 1, 0)
			c.reconcile()
			c.expectGRPCTarget("port change, new Pod not ready", intstr.FromString("grpc"))
			c.deleteService()
			c.reconcile()
			c.expectGRPCTarget("Service recreated", intstr.FromString("grpc"))
			c.scaleReplicaSet("router-b", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("port change, both Pods ready", intstr.FromString("grpc"))
			c.scaleReplicaSet("router-b", 2, 2)
			c.scaleReplicaSet("router-a", 0, 0)
			c.reconcile()
			c.expectGRPCTarget("port change complete", intstr.FromString("grpc"))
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
	c.configMap["ROUTER_PORT"] = "50061"
	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	c.deleteService()
	c.reconcile()
	c.expectGRPCTarget("Service recreated", intstr.FromInt32(50061))
	c.startReplicaSet("router-new", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("both Pods ready", intstr.FromInt32(50061))
	c.scaleReplicaSet("router-legacy", 0, 0)
	c.reconcile()
	c.expectGRPCTarget("rollout complete", intstr.FromString("grpc"))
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

// An extproc Router may serve grpc on 8801, the standalone listener's port.
// A refused port change keeps it in extproc: the Service keeps its grpc port,
// also when it is recreated while refused, and the fixed port applies.
func TestRefusedPortKeepsExtProcRouterOn8801(t *testing.T) {
	c := newRolloutCluster(t, rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: DefaultListenerPort}, nil))
	c.reconcile()
	c.startReplicaSet("router-a", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("extproc on 8801", intstr.FromString("grpc"))
	c.expectTemplatePort("extproc on 8801", DefaultListenerPort)
	svc := c.service()

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = DefaultAPIPort })
	c.reconcile()
	if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
	}
	if got := c.router().Status.GatewayMode; got != GatewayModeIntegration {
		t.Fatalf("status.gatewayMode = %q while the Pods serve extproc, want %q", got, GatewayModeIntegration)
	}
	if got := c.service(); !reflect.DeepEqual(got.Spec.Ports, svc.Spec.Ports) {
		t.Fatalf("the refused spec changed the Service ports from %+v to %+v", svc.Spec.Ports, got.Spec.Ports)
	}
	c.expectGRPCTarget("refused", intstr.FromString("grpc"))

	c.deleteService()
	c.reconcile()
	if got := c.service(); !reflect.DeepEqual(got.Spec.Ports, svc.Spec.Ports) {
		t.Fatalf("Service recreated while refused with ports %+v, want %+v", got.Spec.Ports, svc.Spec.Ports)
	}
	c.expectGRPCTarget("Service recreated while refused", intstr.FromString("grpc"))

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50061 })
	c.reconcile()
	if meta.FindStatusCondition(c.router().Status.Conditions, typeRouterPortConflict) != nil {
		t.Fatalf("%s stayed after the port was fixed", typeRouterPortConflict)
	}
	c.expectTemplatePort("port fixed", 50061)
	c.startReplicaSet("router-b", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("port fixed, both Pods ready", intstr.FromString("grpc"))
}

func TestPodTemplateGatewayMode(t *testing.T) {
	router := func(ports ...corev1.ContainerPort) corev1.Container {
		return corev1.Container{Name: "semantic-router", Ports: ports}
	}
	for name, test := range map[string]struct {
		containers []corev1.Container
		want       string
	}{
		"extproc":         {[]corev1.Container{router(corev1.ContainerPort{Name: "grpc", ContainerPort: 50051})}, GatewayModeIntegration},
		"extproc on 8801": {[]corev1.Container{router(corev1.ContainerPort{Name: "grpc", ContainerPort: 8801})}, GatewayModeIntegration},
		"standalone":      {[]corev1.Container{router(corev1.ContainerPort{Name: DefaultListenerName, ContainerPort: 8801})}, GatewayModeStandalone},
		"Envoy sidecar": {[]corev1.Container{
			router(corev1.ContainerPort{Name: "grpc", ContainerPort: 50051}),
			{Name: "envoy-proxy", Ports: []corev1.ContainerPort{{Name: "envoy-http", ContainerPort: 8801}}},
		}, GatewayModeStandalone},
		"no traffic port": {[]corev1.Container{router()}, GatewayModeStandalone},
	} {
		template := &corev1.PodTemplateSpec{Spec: corev1.PodSpec{Containers: test.containers}}
		if got := podTemplateGatewayMode(template); got != test.want {
			t.Errorf("%s: podTemplateGatewayMode() = %q, want %q", name, got, test.want)
		}
	}
}

// Legacy Pods whose -port comes from a ConfigMap serve the port the legacy
// Service targeted. When the Service has no grpc port to read it from, the
// Operator uses what it recorded on the Deployment, or, before it recorded
// anything, the spec's port, which the legacy Service targeted.
func TestLegacyUnreadablePortWithoutGRPCServicePort(t *testing.T) {
	env := []corev1.EnvVar{{Name: "PORT_FLAG", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "flags"}, Key: "port"},
	}}}
	newRouter := func() *vllmv1alpha1.SemanticRouter {
		sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "$(PORT_FLAG)")
		sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
		return sr
	}

	t.Run("Service missing at the upgrade", func(t *testing.T) {
		sr := newRouter()
		objects := legacyRouterObjects(t, sr)
		c := newRolloutCluster(t, sr, objects[:2]...)
		c.configMap["PORT_FLAG"] = "-port=50061"
		c.reconcile()
		c.expectGRPCTarget("Service created at the upgrade", intstr.FromInt32(50061))
	})

	t.Run("standalone and back", func(t *testing.T) {
		sr := newRouter()
		c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
		c.configMap["PORT_FLAG"] = "-port=50061"
		c.reconcile()
		c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
		gateway := sr.Spec.Gateway
		c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Gateway = nil })
		c.reconcile()
		if _, ok := servicePortNamed(c.service(), "grpc"); ok {
			t.Fatalf("standalone Service ports = %+v, want no grpc port", c.service().Spec.Ports)
		}
		c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Gateway = gateway })
		c.reconcile()
		c.expectGRPCTarget("back to extproc, legacy Pod ready", intstr.FromInt32(50061))
	})
}

// With neither the grpc Service nor the Deployment's target record left
// from an Operator release before #8078, the port legacy Pods serve is
// unknown when their -port comes from a value the Operator cannot read. A
// refused spec must not become that history: the Operator records it as
// unknown, and the spec it accepts next decides. Before the fix, a refused
// 8080 was recorded and, once the CR was corrected, kept the old
// template and the Service on 8080.
func TestRefusedPortDoesNotBecomeUnknownLegacyTarget(t *testing.T) {
	env := []corev1.EnvVar{{Name: "ROUTER_PORT", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "ports"}, Key: "router"},
	}}}
	for name, refusedPort := range map[string]int32{"management API port": DefaultAPIPort, "metrics port": DefaultMetricsPort} {
		t.Run(name, func(t *testing.T) {
			sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "-port=$(ROUTER_PORT)")
			sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
			// The legacy Deployment and its ready ReplicaSet, without the
			// Service: no record and no Service say which port they serve.
			objects := legacyRouterObjects(t, sr)[:2]
			refused := sr.DeepCopy()
			refused.Spec.Service.GRPC.TargetPort = refusedPort
			c := newRolloutCluster(t, refused, objects...)
			c.configMap["ROUTER_PORT"] = "50061"
			legacyTemplate := c.deployment().Spec.Template

			c.reconcile()
			if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
				t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
			}
			if got := c.deployment().Spec.Template; !reflect.DeepEqual(got, legacyTemplate) {
				t.Fatalf("the refused spec changed the Pod template: args %v", got.Spec.Containers[0].Args)
			}
			if got := c.deployment().Annotations[extProcTargetAnnotation]; got != extProcTargetUnknown {
				t.Fatalf("%s = %q while refused, want %q", extProcTargetAnnotation, got, extProcTargetUnknown)
			}

			c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Service.GRPC.TargetPort = 50061 })
			c.reconcile()
			if meta.FindStatusCondition(c.router().Status.Conditions, typeRouterPortConflict) != nil {
				t.Fatalf("%s stayed after the port was fixed", typeRouterPortConflict)
			}
			if meta.IsStatusConditionTrue(c.router().Status.Conditions, typeExtProcPortDeferred) {
				t.Fatalf("conditions = %+v: the corrected port was deferred", c.router().Status.Conditions)
			}
			args := c.deployment().Spec.Template.Spec.Containers[0].Args
			if slices.Contains(args, "-port="+strconv.Itoa(int(refusedPort))) {
				t.Fatalf("Deployment args = %v: the refused port was kept", args)
			}
			c.expectGRPCTarget("corrected, legacy Pod ready", intstr.FromInt32(50061))
			if got := c.deployment().Annotations[extProcTargetAnnotation]; got != "50061" {
				t.Fatalf("%s = %q after the fix, want %q", extProcTargetAnnotation, got, "50061")
			}

			c.deleteService()
			c.reconcile()
			c.expectGRPCTarget("Service recreated, legacy Pod ready", intstr.FromInt32(50061))
			c.startReplicaSet("router-new", 1, 1)
			c.reconcile()
			c.expectGRPCTarget("both Pods ready", intstr.FromInt32(50061))
			c.scaleReplicaSet("router-legacy", 0, 0)
			c.reconcile()
			c.expectGRPCTarget("rollout complete", intstr.FromString("grpc"))
		})
	}
}

// An unknown record does not hide what the Operator can read: once no
// running Pod depends on it, the target is recorded again.
func TestUnknownLegacyTargetRecordClears(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, nil, "-port=50061")
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	deployment := c.deployment()
	deployment.Annotations = map[string]string{extProcTargetAnnotation: extProcTargetUnknown}
	if err := c.cl.Update(c.ctx, deployment); err != nil {
		t.Fatal(err)
	}
	c.reconcile()
	c.expectGRPCTarget("legacy Pod ready", intstr.FromInt32(50061))
	if got := c.deployment().Annotations[extProcTargetAnnotation]; got != "50061" {
		t.Fatalf("%s = %q, want %q", extProcTargetAnnotation, got, "50061")
	}
}

// A spec refused for another flag than the ext_proc port still says which
// port the legacy Pods serve: the Service created meanwhile reaches them,
// and nothing records it until a spec is accepted.
func TestRefusedSpecKeepsLegacyPodsReachable(t *testing.T) {
	env := []corev1.EnvVar{{Name: "ROUTER_PORT", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "ports"}, Key: "router"},
	}}}
	sr := rolloutRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, env, "-port=$(ROUTER_PORT)")
	sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
	objects := legacyRouterObjects(t, sr)[:2]
	refused := sr.DeepCopy()
	refused.Spec.Args = append(refused.Spec.Args, "-metrics-port=50061")
	c := newRolloutCluster(t, refused, objects...)
	c.configMap["ROUTER_PORT"] = "50061"

	c.reconcile()
	if !meta.IsStatusConditionTrue(c.router().Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("conditions = %+v, want %s", c.router().Status.Conditions, typeRouterPortConflict)
	}
	c.expectGRPCTarget("refused for -metrics-port", intstr.FromInt32(50061))
	if got := c.deployment().Annotations[extProcTargetAnnotation]; got != extProcTargetUnknown {
		t.Fatalf("%s = %q while refused, want %q", extProcTargetAnnotation, got, extProcTargetUnknown)
	}

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Args = []string{"-port=$(ROUTER_PORT)"} })
	c.reconcile()
	c.expectGRPCTarget("fixed, legacy Pod ready", intstr.FromInt32(50061))
	if got := c.deployment().Annotations[extProcTargetAnnotation]; got != "50061" {
		t.Fatalf("%s = %q after the fix, want %q", extProcTargetAnnotation, got, "50061")
	}
}

// listenerTargetOn is the container port the Service port on 8801 resolves
// to for the Pods of a ReplicaSet: the number, or the port the Pods declare
// with that name (0 when they declare none).
func (c *rolloutCluster) listenerTargetOn(rsName string) int32 {
	c.t.Helper()
	var target *intstr.IntOrString
	for _, port := range c.service().Spec.Ports {
		if port.Port == DefaultListenerPort {
			target = &port.TargetPort
		}
	}
	if target == nil {
		c.t.Fatalf("the Service has no port %d: %+v", DefaultListenerPort, c.service().Spec.Ports)
	}
	if target.Type == intstr.Int {
		return target.IntVal
	}
	rs := &appsv1.ReplicaSet{}
	if err := c.cl.Get(c.ctx, types.NamespacedName{Name: rsName, Namespace: c.key.Namespace}, rs); err != nil {
		c.t.Fatal(err)
	}
	for _, container := range rs.Spec.Template.Spec.Containers {
		for _, port := range container.Ports {
			if port.Name == target.StrVal {
				return port.ContainerPort
			}
		}
	}
	return 0
}

// An extproc Router that serves ext_proc on 8801 (Service port and
// targetPort 8801) switches to standalone. The Service port on 8801 keeps
// its name for Ingress rules and NodePorts, but its target must reach the
// standalone listener: the standalone Pods do not declare a "grpc" port.
func TestStandaloneSwitchFromExtProcOn8801(t *testing.T) {
	disabled := false
	sr := rolloutRouter(vllmv1alpha1.PortSpec{Port: DefaultListenerPort, TargetPort: DefaultListenerPort}, nil, "-port=8801")
	for _, probe := range []**vllmv1alpha1.ProbeSpec{&sr.Spec.StartupProbe, &sr.Spec.LivenessProbe, &sr.Spec.ReadinessProbe} {
		*probe = &vllmv1alpha1.ProbeSpec{Enabled: &disabled}
	}
	c := newRolloutCluster(t, sr)
	c.reconcile()
	c.startReplicaSet("router-extproc", 1, 1)
	c.reconcile()
	c.expectGRPCTarget("extproc on 8801", intstr.FromString("grpc"))

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) { sr.Spec.Gateway = nil })
	c.reconcile()
	c.startReplicaSet("router-standalone", 1, 1)
	c.reconcile()
	if got := c.listenerTargetOn("router-standalone"); got != DefaultListenerPort {
		t.Fatalf("both Pods ready: the Service port on %d resolves to %d on the standalone Pods, want %d",
			DefaultListenerPort, got, DefaultListenerPort)
	}

	c.scaleReplicaSet("router-extproc", 0, 0)
	for _, step := range []string{"old Pods gone", "reconciled again"} {
		c.reconcile()
		if got := c.listenerTargetOn("router-standalone"); got != DefaultListenerPort {
			t.Fatalf("%s: the Service port on %d resolves to %d on the standalone Pods (ports %+v), want %d",
				step, DefaultListenerPort, got, c.service().Spec.Ports, DefaultListenerPort)
		}
	}
	if _, ok := servicePortNamed(c.service(), "grpc"); !ok {
		t.Fatalf("Service ports = %+v, want the port name grpc kept for Ingress rules and NodePorts", c.service().Spec.Ports)
	}
}

// The same switch from Pods that worked around #8078: they serve 50061 and
// the Service port on 8801 targets 50061 by number. After the switch the
// standalone Pods listen on 8801, so that number must not be copied.
func TestStandaloneSwitchFromLegacyNumericTarget(t *testing.T) {
	sr := rolloutRouter(vllmv1alpha1.PortSpec{Port: DefaultListenerPort, TargetPort: 50061}, nil, "-port=50061")
	sr.Spec.StartupProbe, sr.Spec.LivenessProbe, sr.Spec.ReadinessProbe = nil, nil, nil
	c := newRolloutCluster(t, sr, legacyRouterObjects(t, sr)...)
	c.reconcile()
	c.expectGRPCTarget("legacy Pods serve 50061", intstr.FromInt32(50061))

	c.edit(func(sr *vllmv1alpha1.SemanticRouter) {
		sr.Spec.Gateway = nil
		sr.Spec.Args = []string{"-port=8801"}
	})
	c.reconcile()
	c.startReplicaSet("router-standalone", 1, 1)
	c.scaleReplicaSet("router-legacy", 0, 0)
	for _, step := range []string{"old Pods gone", "reconciled again"} {
		c.reconcile()
		if got := c.listenerTargetOn("router-standalone"); got != DefaultListenerPort {
			t.Fatalf("%s: the Service port on %d resolves to %d on the standalone Pods (ports %+v), want %d",
				step, DefaultListenerPort, got, c.service().Spec.Ports, DefaultListenerPort)
		}
	}
}
