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

// servedExtProcPort reads the port a Pod's Router serves from that Pod's own
// args and env, and says when it cannot.
func TestServedExtProcPort(t *testing.T) {
	fromConfigMap := corev1.EnvVar{Name: "PORT_FLAG", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "flags"}, Key: "port"},
	}}
	for _, test := range []struct {
		name  string
		args  []string
		env   []corev1.EnvVar
		want  int32
		known bool
	}{
		{name: "no -port", args: []string{"-gateway=extproc"}, want: DefaultGRPCPort, known: true},
		{name: "-port", args: []string{"-gateway=extproc", "-port=50061"}, want: 50061, known: true},
		{name: "-port from a literal env", args: []string{"-port=$(P)"}, env: []corev1.EnvVar{{Name: "P", Value: "50061"}}, want: 50061, known: true},
		{name: "-port from a ConfigMap", args: []string{"-port=$(PORT_FLAG)"}, env: []corev1.EnvVar{fromConfigMap}},
		{name: "whole flag from a ConfigMap", args: []string{"-gateway=extproc", "$(PORT_FLAG)"}, env: []corev1.EnvVar{fromConfigMap}},
		{name: "-port before a whole flag from a ConfigMap", args: []string{"-port=50061", "$(PORT_FLAG)"}, env: []corev1.EnvVar{fromConfigMap}},
		{name: "flag name from a ConfigMap", args: []string{"-$(PORT_FLAG)=50061"}, env: []corev1.EnvVar{fromConfigMap}},
		{name: "invalid -port", args: []string{"-port=grpc"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, known := servedExtProcPort(&corev1.Container{Args: test.args, Env: test.env})
			if got != test.want || known != test.known {
				t.Fatalf("servedExtProcPort() = %d, %v; want %d, %v", got, known, test.want, test.known)
			}
		})
	}
}

// An argument whose flag name the Operator cannot read stops parsing where it
// stood before the Operator expanded spec.env: a readable -port before it
// still sets the Pod template and is still validated. Only the Service, which
// cannot know what the argument sets, treats the port as unknown.
func TestReadablePortBeforeUnreadableArgument(t *testing.T) {
	env := []corev1.EnvVar{{Name: "EXTRA", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "flags"}, Key: "extra"},
	}}}
	sr := extProcRouter(vllmv1alpha1.PortSpec{}, "-port=50061", "$(EXTRA)")
	sr.Spec.Env = env
	if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
		t.Fatalf("validateRouterPorts() = %v, want nil", err)
	}
	args, container, probes := extProcPorts(t, sr)
	if want := []string{"-gateway=extproc", "-port=50061", "$(EXTRA)"}; !reflect.DeepEqual(args, want) ||
		container != 50061 || probes != [3]int32{50061, 50061, 50061} {
		t.Fatalf("args %v, container port %d, probes %v; want %v on 50061", args, container, probes, want)
	}

	generated := (&SemanticRouterReconciler{}).generateContainers(sr, GatewayModeIntegration)[0]
	if _, known := servedExtProcPort(&generated); known {
		t.Fatal("servedExtProcPort() knows the port of a Router that reads an unreadable argument after -port")
	}

	sr.Spec.Service.GRPC.TargetPort = 50071
	if err := validateRouterPorts(sr, GatewayModeIntegration); err == nil || !strings.Contains(err.Error(), "set the same port in both") {
		t.Fatalf("validateRouterPorts() = %v, want the -port conflict", err)
	}
}

// An argument whose flag name comes from a variable the Operator cannot read
// hides the flags after it, -secure included: the startup and readiness
// probes then check TCP, which works with and without TLS.
func TestProbesCheckTCPWhenFlagsAfterUnreadableArgument(t *testing.T) {
	fromConfigMap := []corev1.EnvVar{{Name: "PORT_FLAG", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router-flags"}, Key: "port"},
	}}}
	r := &SemanticRouterReconciler{}
	for name, test := range map[string]struct {
		args    []string
		env     []corev1.EnvVar
		wantTCP bool
	}{
		"plaintext":                     {wantTCP: false},
		"-secure":                       {args: []string{"-secure"}, wantTCP: true},
		"unreadable flag, then -secure": {args: []string{"$(PORT_FLAG)", "-secure"}, env: fromConfigMap, wantTCP: true},
		"unreadable flag alone":         {args: []string{"$(PORT_FLAG)"}, env: fromConfigMap, wantTCP: true},
		"-port, then unreadable flag":   {args: []string{"-port=50051", "$(PORT_FLAG)"}, env: fromConfigMap, wantTCP: true},
	} {
		sr := extProcRouter(vllmv1alpha1.PortSpec{}, test.args...)
		sr.Spec.Env = test.env
		c := r.generateContainers(sr, GatewayModeIntegration)[0]
		for probeName, probe := range map[string]*corev1.Probe{"startup": c.StartupProbe, "readiness": c.ReadinessProbe} {
			if gotTCP := probe.TCPSocket != nil; gotTCP != test.wantTCP || (!gotTCP && probe.GRPC == nil) {
				t.Errorf("%s: %s probe = %+v, want TCP %v", name, probeName, probe.ProbeHandler, test.wantTCP)
			}
			if gotTCP := probe.TCPSocket != nil; gotTCP && probe.TCPSocket.Port.IntVal != DefaultGRPCPort {
				t.Errorf("%s: %s probe checks %v, want %d", name, probeName, probe.TCPSocket.Port, DefaultGRPCPort)
			}
		}
	}
}

// Flags after an unreadable argument may move the management API or turn it
// off, so a target port that collides with the API port the Operator sees is
// left for the Router to report instead of refused.
func TestUnreadableArgumentLeavesAPICollisionToRouter(t *testing.T) {
	env := []corev1.EnvVar{{Name: "EXTRA", ValueFrom: &corev1.EnvVarSource{
		ConfigMapKeyRef: &corev1.ConfigMapKeySelector{LocalObjectReference: corev1.LocalObjectReference{Name: "router-flags"}, Key: "extra"},
	}}}
	sr := extProcRouter(vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort}, "$(EXTRA)", "-enable-api=false")
	sr.Spec.Env = env
	if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
		t.Fatalf("validateRouterPorts() = %v, want nil", err)
	}
	sr.Spec.Args = []string{"-enable-api=false", "$(EXTRA)"}
	if err := validateRouterPorts(sr, GatewayModeIntegration); err != nil {
		t.Fatalf("validateRouterPorts() = %v, want nil", err)
	}
	sr.Spec.Env, sr.Spec.Args = nil, nil
	if err := validateRouterPorts(sr, GatewayModeIntegration); err == nil {
		t.Fatal("validateRouterPorts() = nil for the API port, want an error")
	}
}
