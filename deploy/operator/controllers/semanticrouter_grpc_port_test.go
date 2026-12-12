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
