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
	"strings"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func extProcRouter(grpc vllmv1alpha1.PortSpec, args ...string) *vllmv1alpha1.SemanticRouter {
	sr := probedRouter(args...)
	sr.Spec.Service.GRPC = grpc
	return sr
}

// extProcPorts returns where a gateway-integration Router's ext_proc traffic
// goes: its args, the grpc container port and each probe's port. The grpc
// Service port must target that container port by name.
func extProcPorts(t *testing.T, sr *vllmv1alpha1.SemanticRouter) (args []string, container int32, probes [3]int32) {
	t.Helper()
	r := &SemanticRouterReconciler{}
	c := r.generateContainers(sr, GatewayModeIntegration)[0]
	if c.Ports[0].Name != "grpc" {
		t.Fatalf("first container port = %+v, want grpc", c.Ports[0])
	}
	probePort := func(p *corev1.Probe) int32 {
		if p.GRPC != nil {
			return p.GRPC.Port
		}
		return p.TCPSocket.Port.IntVal
	}
	svc := r.generateService(sr, GatewayModeIntegration).Spec.Ports[0]
	if svc.Name != "grpc" || svc.TargetPort != intstr.FromString("grpc") {
		t.Fatalf("first Service port = %+v, want grpc targeting the grpc container port", svc)
	}
	return c.Args, c.Ports[0].ContainerPort,
		[3]int32{probePort(c.StartupProbe), probePort(c.LivenessProbe), probePort(c.ReadinessProbe)}
}

func TestExtProcFollowsGRPCTargetPort(t *testing.T) {
	for _, test := range []struct {
		name     string
		grpc     vllmv1alpha1.PortSpec
		args     []string
		wantArgs []string
		want     int32
	}{
		{
			// The Pod template of a Router on the defaults is unchanged, so an
			// Operator upgrade does not roll it.
			name:     "defaults",
			wantArgs: []string{"-gateway=extproc"},
			want:     DefaultGRPCPort,
		},
		{
			name:     "explicit default target port",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: DefaultGRPCPort},
			wantArgs: []string{"-gateway=extproc"},
			want:     DefaultGRPCPort,
		},
		{
			name:     "custom target port",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: 50061},
			wantArgs: []string{"-gateway=extproc", "-port=50061"},
			want:     50061,
		},
		{
			name:     "custom target port with spec.args",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: 50061},
			args:     []string{"--secure=false"},
			wantArgs: []string{"-gateway=extproc", "-port=50061", "--secure=false"},
			want:     50061,
		},
		{
			// Remapping only the Service port leaves the Router where it is.
			name:     "service port only",
			grpc:     vllmv1alpha1.PortSpec{Port: 50061},
			wantArgs: []string{"-gateway=extproc"},
			want:     DefaultGRPCPort,
		},
		// A -port in spec.args is what the Router binds, so the Operator adds
		// none and points the container port, probes and Service at it. CRs
		// that worked around the bug this way keep their args.
		{name: "args -port=N", args: []string{"-port=50061"}, wantArgs: []string{"-gateway=extproc", "-port=50061"}, want: 50061},
		{name: "args --port=N", args: []string{"--port=50061"}, wantArgs: []string{"-gateway=extproc", "--port=50061"}, want: 50061},
		{name: "args -port N", args: []string{"-port", "50061"}, wantArgs: []string{"-gateway=extproc", "-port", "50061"}, want: 50061},
		{name: "args --port N", args: []string{"--port", "50061"}, wantArgs: []string{"-gateway=extproc", "--port", "50061"}, want: 50061},
		{
			name:     "args -port matching the target port",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: 50061},
			args:     []string{"-port", "50061"},
			wantArgs: []string{"-gateway=extproc", "-port", "50061"},
			want:     50061,
		},
		{
			// The Router parses -port with base prefixes: 045533 is octal 19291.
			name:     "args octal -port matching the target port",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: 19291},
			args:     []string{"-port=045533"},
			wantArgs: []string{"-gateway=extproc", "-port=045533"},
			want:     19291,
		},
		{
			name:     "args hex -port",
			args:     []string{"-port=0xC36D"},
			wantArgs: []string{"-gateway=extproc", "-port=0xC36D"},
			want:     50029,
		},
		{
			// flag.Int accepts 70000, so the Router parses it and then serves
			// the last -port.
			name:     "last -port wins over an earlier out-of-range one",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: 50061},
			args:     []string{"-port=70000", "-port=50061"},
			wantArgs: []string{"-gateway=extproc", "-port=70000", "-port=50061"},
			want:     50061,
		},
		{
			name:     "last -port wins",
			args:     []string{"-port=1", "-port", "50061"},
			wantArgs: []string{"-gateway=extproc", "-port=1", "-port", "50061"},
			want:     50061,
		},
		// The Router's flag package stops at the first non-flag argument and
		// gives a non-boolean flag the next argument as its value, so none of
		// these -port flags reach it.
		{
			name:     "positional argument before -port",
			args:     []string{"-secure", "false", "-port=50061"},
			wantArgs: []string{"-gateway=extproc", "-secure", "false", "-port=50061"},
			want:     DefaultGRPCPort,
		},
		{
			name:     "lone dash before -port",
			args:     []string{"-", "-port=50061"},
			wantArgs: []string{"-gateway=extproc", "-", "-port=50061"},
			want:     DefaultGRPCPort,
		},
		{
			name:     "-port as another flag's value",
			args:     []string{"-cert-path", "-port=50061"},
			wantArgs: []string{"-gateway=extproc", "-cert-path", "-port=50061"},
			want:     DefaultGRPCPort,
		},
		{
			name:     "boolean flag does not take the next argument",
			args:     []string{"-secure", "-port=50061"},
			wantArgs: []string{"-gateway=extproc", "-secure", "-port=50061"},
			want:     50061,
		},
		{
			// The Router stops parsing flags at "--".
			name:     "flag terminator",
			grpc:     vllmv1alpha1.PortSpec{TargetPort: 50061},
			args:     []string{"--", "-port=1"},
			wantArgs: []string{"-gateway=extproc", "-port=50061", "--", "-port=1"},
			want:     50061,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			sr := extProcRouter(test.grpc, test.args...)
			if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
				t.Fatalf("validateRouterPorts() = %v, want nil", err)
			}
			args, container, probes := extProcPorts(t, sr)
			if !reflect.DeepEqual(args, test.wantArgs) {
				t.Fatalf("args = %v, want %v", args, test.wantArgs)
			}
			if container != test.want || probes != [3]int32{test.want, test.want, test.want} {
				t.Fatalf("container port %d, probes %v; want all %d", container, probes, test.want)
			}
		})
	}
}

func TestExtProcProbeTransportOnCustomPort(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := extProcRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, "--secure=true")
	c := r.generateContainers(sr, GatewayModeIntegration)[0]
	tcp := corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt(50061)}}
	for name, probe := range map[string]*corev1.Probe{
		"startup": c.StartupProbe, "liveness": c.LivenessProbe, "readiness": c.ReadinessProbe,
	} {
		if !reflect.DeepEqual(probe.ProbeHandler, tcp) {
			t.Errorf("%s probe = %+v, want TCP on 50061 for a TLS listener", name, probe.ProbeHandler)
		}
	}
}

// A standalone Router serves its listener: the grpc target port and any
// -port in spec.args do not change it.
func TestStandaloneIgnoresExtProcPort(t *testing.T) {
	r := &SemanticRouterReconciler{}
	sr := extProcRouter(vllmv1alpha1.PortSpec{TargetPort: 8080}, "-port=1")
	if err := validateRouterPorts(sr, GatewayModeStandalone); err != nil {
		t.Fatalf("validateRouterPorts() = %v, want nil in standalone mode", err)
	}
	c := r.generateContainers(sr, GatewayModeStandalone)[0]
	want := append(routerGatewayArgs(GatewayModeStandalone), "-port=1")
	if !reflect.DeepEqual(c.Args, want) {
		t.Fatalf("args = %v, want %v", c.Args, want)
	}
	if c.Ports[0].Name != DefaultListenerName || c.ReadinessProbe.HTTPGet == nil {
		t.Fatalf("standalone traffic port %+v / readiness %+v changed", c.Ports[0], c.ReadinessProbe)
	}
}

func TestValidateRouterPorts(t *testing.T) {
	for _, test := range []struct {
		name string
		grpc vllmv1alpha1.PortSpec
		args []string
		err  string
	}{
		{name: "conflicting -port", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, args: []string{"-port=50062"}, err: "set the same port in both"},
		{name: "conflicting split -port", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, args: []string{"--port", "50062"}, err: "set the same port in both"},
		{name: "-port without a value", args: []string{"-port"}, err: "without a value"},
		{name: "-port not a number", args: []string{"-port=grpc"}, err: "not a valid port"},
		{name: "-port zero", args: []string{"-port=0"}, err: "not a valid port"},
		{name: "-port out of range", args: []string{"-port=70000"}, err: "not a valid port"},
		// The Router's flag package parses every -port in order and exits on
		// the first value it cannot parse, even when a valid one follows.
		{name: "invalid -port before a valid one", args: []string{"-port=grpc", "-port=50061"}, err: "-port=grpc, which is not a valid port"},
		{name: "invalid -port after a valid one", args: []string{"-port=50061", "-port=grpc"}, err: "-port=grpc, which is not a valid port"},
		{name: "invalid split -port before a valid one", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, args: []string{"-port", "x", "-port", "50061"}, err: "-port=x, which is not a valid port"},
		{name: "invalid split -port after a valid one", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, args: []string{"-port", "50061", "-port", "x"}, err: "-port=x, which is not a valid port"},
		{name: "-port without a value after a valid one", args: []string{"-port=50061", "-port"}, err: "without a value"},
		{name: "last valid -port conflicts", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, args: []string{"-port=50061", "-port=50062"}, err: "set the same port in both"},
		{name: "target port on the API port", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, err: "management API port"},
		{name: "-port on the API port", args: []string{"-port=8080"}, err: "management API port"},
		{name: "target port on a custom API port", grpc: vllmv1alpha1.PortSpec{TargetPort: 9000}, args: []string{"-api-port", "9000"}, err: "management API port"},
		{name: "target port on the metrics port", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultMetricsPort}, err: "metrics port"},
		{name: "target port on a custom metrics port", grpc: vllmv1alpha1.PortSpec{TargetPort: 9300}, args: []string{"-metrics-port=9300"}, err: "metrics port"},
		{name: "-api-port=0 keeps the default API port", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, args: []string{"-api-port=0"}, err: "management API port"},
		{name: "API enabled again", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, args: []string{"-enable-api=false", "-enable-api"}, err: "management API port"},
		{name: "API moved away", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, args: []string{"-api-port=8081"}},
		{name: "API disabled", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, args: []string{"-enable-api=false"}},
		{name: "metrics moved away", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultMetricsPort}, args: []string{"-metrics-port=9300"}},
		{name: "metrics disabled", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultMetricsPort}, args: []string{"-metrics-port=0"}},
		{name: "invalid -api-port left to the Router", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, args: []string{"-api-port=x"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := validateRouterPorts(extProcRouter(test.grpc, test.args...), GatewayModeIntegration)
			if test.err == "" {
				if err != nil {
					t.Fatalf("validateRouterPorts() = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), test.err) {
				t.Fatalf("validateRouterPorts() = %v, want an error containing %q", err, test.err)
			}
		})
	}
}

// A port the Router could not serve is refused before the Deployment is
// written: the running Pods keep their template and the reason shows in the
// status. A valid port then rolls out and clears it.
func TestReconcileDeploymentRefusesUnservableExtProcPort(t *testing.T) {
	ctx := context.Background()
	r, sr := deploymentConfigTestRouter(t)
	r.Client = fake.NewClientBuilder().WithScheme(r.Scheme).WithObjects(sr).
		WithStatusSubresource(&vllmv1alpha1.SemanticRouter{}, &appsv1.Deployment{}).Build()
	before := reconcileDeploymentConfigTest(t, r, sr, GatewayModeIntegration)

	sr.Spec.Service.GRPC.TargetPort = DefaultAPIPort
	if err := r.reconcileDeployment(ctx, sr, GatewayModeIntegration); err != nil {
		t.Fatalf("reconcileDeployment() = %v, want nil: a spec error is reported in status, not retried", err)
	}
	condition := meta.FindStatusCondition(sr.Status.Conditions, typeRouterPortConflict)
	if condition == nil || condition.Status != metav1.ConditionTrue || !strings.Contains(condition.Message, "management API port") {
		t.Fatalf("%s condition = %+v, want True naming the API port", typeRouterPortConflict, condition)
	}
	unchanged := &appsv1.Deployment{}
	if err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, unchanged); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(unchanged.Spec, before.Spec) {
		t.Fatalf("the refused spec changed the Deployment: args %v", unchanged.Spec.Template.Spec.Containers[0].Args)
	}

	// The old Pods are all Ready, but the refused generation must not read as
	// rolled out.
	unchanged.Status = appsv1.DeploymentStatus{
		ObservedGeneration: unchanged.Generation, Replicas: 1, UpdatedReplicas: 1, ReadyReplicas: 1, AvailableReplicas: 1,
	}
	if err := r.Status().Update(ctx, unchanged); err != nil {
		t.Fatal(err)
	}
	if err := r.updateStatus(ctx, sr, sr.DeepCopy()); err != nil {
		t.Fatal(err)
	}
	saved := &vllmv1alpha1.SemanticRouter{}
	if err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, saved); err != nil {
		t.Fatal(err)
	}
	progressing := meta.FindStatusCondition(saved.Status.Conditions, typeProgressingSemanticRouter)
	if saved.Status.Phase != "Progressing" || progressing == nil ||
		progressing.Status != metav1.ConditionFalse || progressing.Reason != "RouterPortConflict" ||
		!meta.IsStatusConditionTrue(saved.Status.Conditions, typeRouterPortConflict) {
		t.Fatalf("saved status phase %q, conditions %+v; want Progressing with Progressing=False/RouterPortConflict",
			saved.Status.Phase, saved.Status.Conditions)
	}

	sr.Spec.Service.GRPC.TargetPort = 50061
	after := reconcileDeploymentConfigTest(t, r, sr, GatewayModeIntegration)
	container := after.Spec.Template.Spec.Containers[0]
	if !slices.Contains(container.Args, "-port=50061") || container.Ports[0].ContainerPort != 50061 {
		t.Fatalf("args %v, grpc container port %d; want -port=50061 and 50061", container.Args, container.Ports[0].ContainerPort)
	}
	if meta.FindStatusCondition(sr.Status.Conditions, typeRouterPortConflict) != nil {
		t.Fatalf("%s condition stayed after the port was fixed", typeRouterPortConflict)
	}
}

// The kubelet expands $(VAR) in args with the container's env before the
// Router reads them, so a -port taken from spec.env is the port it serves.
func TestExtProcPortFromSpecEnv(t *testing.T) {
	literal := func(name, value string) corev1.EnvVar { return corev1.EnvVar{Name: name, Value: value} }
	fromConfigMap := corev1.EnvVar{Name: "ROUTER_PORT", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "ports"}, Key: "router"},
	}}
	for _, test := range []struct {
		name string
		grpc vllmv1alpha1.PortSpec
		env  []corev1.EnvVar
		args []string
		want int32
	}{
		{
			name: "matching the target port",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{literal("ROUTER_PORT", "50061")},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "without a target port",
			env:  []corev1.EnvVar{literal("ROUTER_PORT", "50061")},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "split -port",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{literal("ROUTER_PORT", "50061")},
			args: []string{"--port", "$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "variable defined after the args use it",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{literal("OTHER", "x"), literal("ROUTER_PORT", "50061")},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "env value built from an earlier variable",
			env:  []corev1.EnvVar{literal("PREFIX", "500"), literal("ROUTER_PORT", "$(PREFIX)61")},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "later definition wins",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{literal("ROUTER_PORT", "50062"), literal("ROUTER_PORT", "50061")},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		// A value only the kubelet knows (valueFrom, or a variable spec.env
		// does not define) is trusted to be the target port, as before the
		// Operator passed -port.
		{
			name: "valueFrom with a target port",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{fromConfigMap},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "valueFrom without a target port",
			env:  []corev1.EnvVar{fromConfigMap},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: DefaultGRPCPort,
		},
		{
			name: "variable spec.env does not define",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
		{
			name: "env value built from a valueFrom variable",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{{Name: "PREFIX", ValueFrom: fromConfigMap.ValueFrom}, literal("ROUTER_PORT", "$(PREFIX)61")},
			args: []string{"-port=$(ROUTER_PORT)"},
			want: 50061,
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			sr := extProcRouter(test.grpc, test.args...)
			sr.Spec.Env = test.env
			if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
				t.Fatalf("validateRouterPorts() = %v, want nil", err)
			}
			args, container, probes := extProcPorts(t, sr)
			// spec.args set -port, so the Operator adds none.
			if want := append([]string{"-gateway=extproc"}, test.args...); !reflect.DeepEqual(args, want) {
				t.Fatalf("args = %v, want %v", args, want)
			}
			if container != test.want || probes != [3]int32{test.want, test.want, test.want} {
				t.Fatalf("container port %d, probes %v; want all %d", container, probes, test.want)
			}
		})
	}
}

func TestValidateRouterPortsFromSpecEnv(t *testing.T) {
	literal := func(value string) []corev1.EnvVar { return []corev1.EnvVar{{Name: "ROUTER_PORT", Value: value}} }
	for _, test := range []struct {
		name string
		grpc vllmv1alpha1.PortSpec
		env  []corev1.EnvVar
		args []string
		err  string
	}{
		{name: "conflicting the target port", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, env: literal("50062"), args: []string{"-port=$(ROUTER_PORT)"}, err: "set the same port in both"},
		{name: "not a number", env: literal("grpc"), args: []string{"-port=$(ROUTER_PORT)"}, err: `-port=$(ROUTER_PORT) ("grpc" once spec.env is expanded), which is not a valid port`},
		{name: "on the API port", env: literal("8080"), args: []string{"-port=$(ROUTER_PORT)"}, err: "management API port"},
		// $$ is a literal $: the Router gets "$(ROUTER_PORT)".
		{name: "escaped reference", grpc: vllmv1alpha1.PortSpec{TargetPort: 50061}, env: literal("50061"), args: []string{"-port=$$(ROUTER_PORT)"}, err: "not a valid port"},
		{name: "invalid before a valid -port", env: literal("grpc"), args: []string{"-port=$(ROUTER_PORT)", "-port=50061"}, err: "not a valid port"},
		{name: "metrics port from env", grpc: vllmv1alpha1.PortSpec{TargetPort: 9300}, env: literal("9300"), args: []string{"-metrics-port=$(ROUTER_PORT)"}, err: "metrics port"},
	} {
		t.Run(test.name, func(t *testing.T) {
			sr := extProcRouter(test.grpc, test.args...)
			sr.Spec.Env = test.env
			err := validateRouterPorts(sr, GatewayModeIntegration)
			if err == nil || !strings.Contains(err.Error(), test.err) {
				t.Fatalf("validateRouterPorts() = %v, want an error containing %q", err, test.err)
			}
		})
	}
}

func TestExpandContainerArgs(t *testing.T) {
	env := []corev1.EnvVar{
		{Name: "A", Value: "1"},
		{Name: "SECRET", ValueFrom: &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "k"}}},
	}
	for _, test := range []struct {
		in, want string
		unknown  bool
	}{
		{in: "$(A)", want: "1"},
		{in: "x$(A)y$(A)", want: "x1y1"},
		{in: "$$(A)", want: "$(A)"},
		{in: "$$$(A)", want: "$1"},
		{in: "$(A", want: "$(A"},
		{in: "$A", want: "$A"},
		{in: "a$", want: "a$"},
		{in: "$(B)", want: "$(B)", unknown: true},
		{in: "$(SECRET)", want: "$(SECRET)", unknown: true},
	} {
		got, unknown := expandContainerArgs([]string{test.in}, env)
		if got[0] != test.want || unknown[0] != test.unknown {
			t.Errorf("expand %q = %q (unknown %v), want %q (unknown %v)", test.in, got[0], unknown[0], test.want, test.unknown)
		}
	}
}

// Operator releases before #8078 declared the grpc container port as 50051
// whatever -port the Router got. A CR that worked around that with -port in
// spec.args (directly or through $(VAR)) runs Pods that serve the target port
// but declare 50051, so the grpc Service port must keep its numeric target
// until those Pods are gone. Pods that declare the port they serve keep the
// named target, which follows each Pod while a port change rolls out.
func TestServiceGRPCTargetDuringUpgrade(t *testing.T) {
	legacyContainer := func(args []string, env ...corev1.EnvVar) corev1.Container {
		return corev1.Container{
			Name:  "semantic-router",
			Args:  append([]string{"-gateway=extproc"}, args...),
			Env:   env,
			Ports: []corev1.ContainerPort{{Name: "grpc", ContainerPort: DefaultGRPCPort}},
		}
	}
	fromConfigMap := corev1.EnvVar{Name: "ROUTER_PORT", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "ports"}, Key: "router"},
	}}
	currentContainer := func(port int32) corev1.Container {
		sr := extProcRouter(vllmv1alpha1.PortSpec{TargetPort: port})
		return (&SemanticRouterReconciler{}).generateContainers(sr, GatewayModeIntegration)[0]
	}
	for _, test := range []struct {
		name string
		// grpc and args of the CR the new Operator reconciles.
		grpc vllmv1alpha1.PortSpec
		env  []corev1.EnvVar
		args []string
		// old is the template of the ready Pods still running.
		old  corev1.Container
		want intstr.IntOrString
		// service is the grpc target before the reconcile, by default what
		// the Operator wrote before #8078.
		service intstr.IntOrString
		// wantAfter is the target once the old Pods are gone: the named port
		// unless set.
		wantAfter intstr.IntOrString
	}{
		{
			name: "pre-#8078 Pods with -port in spec.args",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			args: []string{"-port=50061"},
			old:  legacyContainer([]string{"-port=50061"}),
			want: intstr.FromInt32(50061),
		},
		{
			name: "pre-#8078 Pods with -port=$(ROUTER_PORT)",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:  []corev1.EnvVar{{Name: "ROUTER_PORT", Value: "50061"}},
			args: []string{"-port=$(ROUTER_PORT)"},
			old:  legacyContainer([]string{"-port=$(ROUTER_PORT)"}, corev1.EnvVar{Name: "ROUTER_PORT", Value: "50061"}),
			want: intstr.FromInt32(50061),
		},
		{
			// The Operator cannot read the port, so no Pod proves it declares
			// the port it serves: the target stays numeric, as before #8078.
			name:      "-port from a ConfigMap",
			grpc:      vllmv1alpha1.PortSpec{TargetPort: 50061},
			env:       []corev1.EnvVar{fromConfigMap},
			args:      []string{"-port=$(ROUTER_PORT)"},
			old:       legacyContainer([]string{"-port=$(ROUTER_PORT)"}, fromConfigMap),
			want:      intstr.FromInt32(50061),
			wantAfter: intstr.FromInt32(50061),
		},
		{
			// validateRouterPorts refuses the new port and the Deployment keeps
			// its Pods, so the Service keeps its target too.
			name:    "refused spec while pre-#8078 Pods are ready",
			grpc:    vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort},
			old:     legacyContainer([]string{"-port=50061"}),
			service: intstr.FromInt32(50061),
			want:    intstr.FromInt32(50061),
		},
		{
			// These Pods serve the port they declare.
			name: "pre-#8078 Pods on the default port",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50061},
			old:  legacyContainer(nil),
			want: intstr.FromString("grpc"),
		},
		{
			name: "port change after #8078",
			grpc: vllmv1alpha1.PortSpec{TargetPort: 50071},
			old:  currentContainer(50061),
			want: intstr.FromString("grpc"),
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			ctx := context.Background()
			sr := extProcRouter(test.grpc, test.args...)
			sr.ObjectMeta = metav1.ObjectMeta{Name: "router", Namespace: "default", UID: types.UID("sr-uid")}
			sr.Spec.Env = test.env
			r := &SemanticRouterReconciler{}
			labels := semanticRouterLabels(sr)
			deployment := &appsv1.Deployment{
				ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace, UID: types.UID("deploy-uid")},
				Spec: appsv1.DeploymentSpec{
					Selector: &metav1.LabelSelector{MatchLabels: labels},
					Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{Labels: labels},
						Spec:       corev1.PodSpec{Containers: r.generateContainers(sr, GatewayModeIntegration)},
					},
				},
			}
			replicaSet := func(name string, container corev1.Container) *appsv1.ReplicaSet {
				return &appsv1.ReplicaSet{
					ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: sr.Namespace, Labels: labels},
					Spec: appsv1.ReplicaSetSpec{Template: corev1.PodTemplateSpec{
						ObjectMeta: metav1.ObjectMeta{Labels: labels},
						Spec:       corev1.PodSpec{Containers: []corev1.Container{container}},
					}},
					Status: appsv1.ReplicaSetStatus{Replicas: 1, ReadyReplicas: 1},
				}
			}
			oldPods := replicaSet(sr.Name+"-old", test.old)
			newPods := replicaSet(sr.Name+"-new", deployment.Spec.Template.Spec.Containers[0])
			target := test.service
			if target == (intstr.IntOrString{}) {
				target = intstr.FromInt32(servicePortOrDefault(test.grpc.TargetPort, DefaultGRPCPort))
			}
			service := &corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Name: sr.Name, Namespace: sr.Namespace},
				Spec: corev1.ServiceSpec{Ports: []corev1.ServicePort{{
					Name: "grpc", Port: DefaultGRPCPort, Protocol: corev1.ProtocolTCP, TargetPort: target,
				}}},
			}

			s := newOperatorTestScheme(t)
			for _, rs := range []*appsv1.ReplicaSet{oldPods, newPods} {
				if err := controllerutil.SetControllerReference(deployment, rs, s); err != nil {
					t.Fatal(err)
				}
			}
			cl := fake.NewClientBuilder().WithScheme(s).WithObjects(sr, deployment, oldPods, newPods, service).Build()
			r = &SemanticRouterReconciler{Client: cl, Scheme: s}

			grpcTarget := func() intstr.IntOrString {
				t.Helper()
				if err := r.reconcileService(ctx, sr, GatewayModeIntegration); err != nil {
					t.Fatalf("reconcileService: %v", err)
				}
				got := &corev1.Service{}
				if err := cl.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, got); err != nil {
					t.Fatal(err)
				}
				return servicePortByNumber(t, got, DefaultGRPCPort).TargetPort
			}
			if got := grpcTarget(); got != test.want {
				t.Fatalf("grpc targetPort = %v while the old Pods are ready, want %v", got, test.want)
			}

			// Once the old ReplicaSet has no ready Pod, the named target takes over.
			oldPods.Status.ReadyReplicas = 0
			if err := cl.Status().Update(ctx, oldPods); err != nil {
				t.Fatal(err)
			}
			wantAfter := test.wantAfter
			if wantAfter == (intstr.IntOrString{}) {
				wantAfter = intstr.FromString("grpc")
			}
			if got := grpcTarget(); got != wantAfter {
				t.Fatalf("grpc targetPort = %v after the old Pods are gone, want %v", got, wantAfter)
			}
		})
	}
}

// Flags the Operator cannot read are left for the Router to report: they do
// not refuse a port that may well be free.
func TestValidateRouterPortsWithUnknownFlags(t *testing.T) {
	secret := corev1.EnvVar{Name: "VALUE", ValueFrom: &corev1.EnvVarSource{
		SecretKeyRef: &corev1.SecretKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router"}, Key: "value"},
	}}
	for _, test := range []struct {
		name string
		grpc vllmv1alpha1.PortSpec
		args []string
	}{
		{name: "-enable-api from a Secret", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, args: []string{"-enable-api=$(VALUE)"}},
		{name: "-api-port from a Secret", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, args: []string{"-api-port=$(VALUE)"}},
		{name: "-metrics-port from a Secret", grpc: vllmv1alpha1.PortSpec{TargetPort: DefaultMetricsPort}, args: []string{"-metrics-port=$(VALUE)"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			sr := extProcRouter(test.grpc, test.args...)
			sr.Spec.Env = []corev1.EnvVar{secret}
			if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
				t.Fatalf("validateRouterPorts() = %v, want nil", err)
			}
		})
	}
}

// The probes read -secure after the kubelet expands spec.env, as the Router does.
func TestExtProcProbeTransportFromSpecEnv(t *testing.T) {
	tcp := corev1.ProbeHandler{TCPSocket: &corev1.TCPSocketAction{Port: intstr.FromInt(int(DefaultGRPCPort))}}
	grpc := corev1.ProbeHandler{GRPC: &corev1.GRPCAction{Port: DefaultGRPCPort}}
	for _, test := range []struct {
		name string
		env  []corev1.EnvVar
		args []string
		want corev1.ProbeHandler
	}{
		{name: "-secure=$(TLS) true", env: []corev1.EnvVar{{Name: "TLS", Value: "true"}}, args: []string{"-secure=$(TLS)"}, want: tcp},
		{name: "-secure=$(TLS) false", env: []corev1.EnvVar{{Name: "TLS", Value: "false"}}, args: []string{"-secure=$(TLS)"}, want: grpc},
		{name: "whole flag from env", env: []corev1.EnvVar{{Name: "FLAG", Value: "-secure"}}, args: []string{"$(FLAG)"}, want: tcp},
	} {
		t.Run(test.name, func(t *testing.T) {
			sr := extProcRouter(vllmv1alpha1.PortSpec{}, test.args...)
			sr.Spec.Env = test.env
			c := (&SemanticRouterReconciler{}).generateContainers(sr, GatewayModeIntegration)[0]
			if !reflect.DeepEqual(c.ReadinessProbe.ProbeHandler, test.want) {
				t.Fatalf("readiness probe = %+v, want %+v", c.ReadinessProbe.ProbeHandler, test.want)
			}
		})
	}
}

// Parsing stops at an argument only the kubelet can name, as it did before
// the Operator expanded spec.env: the Operator passes -port for the target
// port ahead of spec.args.
func TestExtProcPortStopsAtUnknownFlagName(t *testing.T) {
	fromSecret := &corev1.EnvVarSource{SecretKeyRef: &corev1.SecretKeySelector{Key: "k"}}
	for _, args := range [][]string{
		{"$(EXTRA)", "-port=50099"},
		{"-$(EXTRA)=50099"},
	} {
		sr := extProcRouter(vllmv1alpha1.PortSpec{TargetPort: 50061}, args...)
		sr.Spec.Env = []corev1.EnvVar{{Name: "EXTRA", ValueFrom: fromSecret}}
		if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
			t.Fatalf("%v: validateRouterPorts() = %v, want nil", args, err)
		}
		got, container, _ := extProcPorts(t, sr)
		want := append([]string{"-gateway=extproc", "-port=50061"}, args...)
		if !reflect.DeepEqual(got, want) || container != 50061 {
			t.Fatalf("%v: args %v, grpc container port %d; want %v and 50061", args, got, container, want)
		}
	}
}
