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
	"flag"
	"reflect"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	gwapiv1 "sigs.k8s.io/gateway-api/apis/v1"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func listeningPort(t *testing.T, args []string) int {
	t.Helper()
	flags := flag.NewFlagSet("router", flag.ContinueOnError)
	port := flags.Int("metrics-port", int(DefaultMetricsPort), "")
	flags.String("metrics-bind", "", "")
	flags.String("gateway", "extproc", "")
	flags.String("listener-address", "", "")
	flags.Bool("secure", false, "")
	if err := flags.Parse(args); err != nil {
		t.Fatal(err)
	}
	return *port
}

func metricsServicePort(t *testing.T, sr *vllmv1alpha1.SemanticRouter, mode string) (int32, int32, bool) {
	t.Helper()
	r := &SemanticRouterReconciler{}
	svc := r.generateService(sr, mode)
	for _, port := range svc.Spec.Ports {
		if port.Name == "metrics" {
			return port.Port, port.TargetPort.IntVal, true
		}
	}
	return 0, 0, false
}

func metricsContainerPort(t *testing.T, sr *vllmv1alpha1.SemanticRouter, mode string) int32 {
	t.Helper()
	r := &SemanticRouterReconciler{}
	containers := r.generateContainers(sr, mode)
	if len(containers) != 1 {
		t.Fatalf("expected 1 container, got %d", len(containers))
	}
	for _, port := range containers[0].Ports {
		if port.Name == "metrics" {
			return port.ContainerPort
		}
	}
	t.Fatal("container declares no metrics port")
	return 0
}

func TestMetricsPortAgreesAcrossServiceDeploymentAndArgs(t *testing.T) {
	for _, test := range []struct {
		name string
		spec vllmv1alpha1.SemanticRouterSpec
		want int32
	}{
		{
			name: "default",
			spec: vllmv1alpha1.SemanticRouterSpec{},
			want: DefaultMetricsPort,
		},
		{
			// The issue's target-only case: the Service forwarded to 19291
			// while the Router listened on 9190.
			name: "custom target only",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
					},
				},
			},
			want: 19291,
		},
		{
			// The issue's matching-flag case: the declared container port
			// still read 9190 while the Router served 19291.
			name: "custom target with matching explicit flag",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
					},
				},
				Args: []string{"-metrics-port=19291"},
			},
			want: 19291,
		},
		{
			name: "octal flag matches custom target",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
					},
				},
				Args: []string{"-metrics-port=045533"},
			},
			want: 19291,
		},
		{
			name: "hexadecimal flag overrides target",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{TargetPort: 9190},
					},
				},
				Args: []string{"--metrics-port", "0x4b5b"},
			},
			want: 19291,
		},
		{
			name: "explicit flag overrides conflicting target",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
					},
				},
				Args: []string{"-metrics-port=9190"},
			},
			want: DefaultMetricsPort,
		},
		{
			name: "bind address precedes explicit port override",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
					},
				},
				Args: []string{"-metrics-bind=0.0.0.0", "-metrics-port=19292"},
			},
			want: 19292,
		},
		{
			name: "explicit flag without a target",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Args: []string{"-metrics-port=19291"},
			},
			want: 19291,
		},
		{
			name: "space-form flag",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Args: []string{"-metrics-port", "19291"},
			},
			want: 19291,
		},
		{
			name: "last flag wins",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Args: []string{"-metrics-port=1111", "-metrics-port=2222"},
			},
			want: 2222,
		},
		{
			name: "service port stays independent of the target",
			spec: vllmv1alpha1.SemanticRouterSpec{
				Service: vllmv1alpha1.ServiceSpec{
					Metrics: vllmv1alpha1.MetricsPortSpec{
						PortSpec: vllmv1alpha1.PortSpec{Port: 19190, TargetPort: 19291},
					},
				},
			},
			want: 19291,
		},
	} {
		for _, mode := range []string{GatewayModeIntegration, GatewayModeStandalone} {
			t.Run(test.name+"/"+mode, func(t *testing.T) {
				sr := &vllmv1alpha1.SemanticRouter{Spec: test.spec}
				servicePort, target, ok := metricsServicePort(t, sr, mode)
				if !ok {
					t.Fatal("metrics enabled but the Service has no metrics port")
				}
				containerPort := metricsContainerPort(t, sr, mode)
				r := &SemanticRouterReconciler{}
				bound := listeningPort(t, r.generateContainers(sr, mode)[0].Args)
				if target != test.want || containerPort != test.want || bound != int(test.want) {
					t.Fatalf("metrics port mismatch: service target %d, container port %d, listener %d, want %d",
						target, containerPort, bound, test.want)
				}
				if test.name == "service port stays independent of the target" && servicePort != 19190 {
					t.Fatalf("service port = %d, want the declared 19190", servicePort)
				}
			})
		}
	}
}

func TestMetricsDisabledOmitsServicePortButKeepsListenerDeclared(t *testing.T) {
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Service: vllmv1alpha1.ServiceSpec{
				Metrics: vllmv1alpha1.MetricsPortSpec{
					PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
					Enabled:  ptr.To(false),
				},
			},
		},
	}
	if _, _, ok := metricsServicePort(t, sr, GatewayModeIntegration); ok {
		t.Fatal("disabled metrics must not add a Service port")
	}
	// The Router still binds its metrics listener; only the Service exposure
	// is disabled, so the Pod keeps declaring the port it listens on.
	if got := metricsContainerPort(t, sr, GatewayModeIntegration); got != 19291 {
		t.Fatalf("container metrics port = %d, want 19291", got)
	}
}

func TestRouterMetricsPortArgParsing(t *testing.T) {
	for _, test := range []struct {
		name  string
		args  []string
		want  int32
		found bool
	}{
		{name: "no args"},
		{name: "unrelated flags", args: []string{"-config=x", "-secure=true"}},
		{name: "single dash equals", args: []string{"-metrics-port=19291"}, want: 19291, found: true},
		{name: "double dash equals", args: []string{"--metrics-port=19291"}, want: 19291, found: true},
		{name: "space form", args: []string{"-metrics-port", "19291"}, want: 19291, found: true},
		{name: "octal", args: []string{"-metrics-port=045533"}, want: 19291, found: true},
		{name: "explicit octal", args: []string{"--metrics-port", "0o45533"}, want: 19291, found: true},
		{name: "hexadecimal", args: []string{"-metrics-port=0x4b5b"}, want: 19291, found: true},
		{name: "binary", args: []string{"-metrics-port=0b100101101011011"}, want: 19291, found: true},
		{name: "underscores", args: []string{"-metrics-port=19_291"}, want: 19291, found: true},
		{name: "invalid octal", args: []string{"-metrics-port=019291"}},
		{name: "last wins", args: []string{"-metrics-port=1111", "-metrics-port=2222"}, want: 2222, found: true},
		{name: "stops at double dash", args: []string{"-metrics-port=1111", "--", "-metrics-port=2222"}, want: 1111, found: true},
		{name: "after double dash only", args: []string{"--", "-metrics-port=2222"}},
		{name: "boolean positional ends flags", args: []string{"-enable-api", "false", "-metrics-port=2222"}},
		{name: "positional ends flags", args: []string{"positional", "-metrics-port=2222"}},
		{name: "single dash ends flags", args: []string{"-", "-metrics-port=2222"}},
		{name: "metrics flag after API override", args: []string{"-api-port=18080", "-metrics-port=19291"}, want: 19291, found: true},
		{name: "metrics flag after invalid API override", args: []string{"-api-port=abc", "-metrics-port=19291"}},
		{name: "invalid before valid stops parsing", args: []string{"-metrics-port=abc", "-metrics-port=19291"}},
		{name: "not a number", args: []string{"-metrics-port=abc"}},
		{name: "zero disables listener", args: []string{"-metrics-port=0"}, want: 0, found: true},
		{name: "negative disables listener", args: []string{"-metrics-port=-5"}, want: 0, found: true},
		{name: "negative overrides positive", args: []string{"-metrics-port=19291", "--metrics-port", "-1"}, want: 0, found: true},
		{name: "above range", args: []string{"-metrics-port=70000"}},
		{name: "invalid after valid stops parsing", args: []string{"-metrics-port=1111", "-metrics-port=abc"}},
		{name: "bare flag without value", args: []string{"-metrics-port"}},
		{name: "flag followed by flag", args: []string{"-metrics-port", "-secure"}},
		{name: "minimum", args: []string{"-metrics-port=1"}, want: 1, found: true},
		{name: "maximum", args: []string{"-metrics-port=65535"}, want: 65535, found: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, found := routerPortArg(test.args, "metrics-port")
			if found != test.found || got != test.want {
				t.Fatalf("routerPortArg(%v, metrics-port) = (%d, %v), want (%d, %v)",
					test.args, got, found, test.want, test.found)
			}
		})
	}
}

func TestRouterMetricsArgsOnlyForCustomTarget(t *testing.T) {
	for _, test := range []struct {
		name   string
		target int32
		want   []string
	}{
		{name: "omitted", target: 0, want: nil},
		{name: "explicit default", target: DefaultMetricsPort, want: nil},
		{name: "custom", target: 19291, want: []string{"-metrics-port=19291"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			sr := &vllmv1alpha1.SemanticRouter{
				Spec: vllmv1alpha1.SemanticRouterSpec{
					Service: vllmv1alpha1.ServiceSpec{
						Metrics: vllmv1alpha1.MetricsPortSpec{
							PortSpec: vllmv1alpha1.PortSpec{TargetPort: test.target},
						},
					},
				},
			}
			got := routerMetricsArgs(sr)
			if len(got) != len(test.want) {
				t.Fatalf("routerMetricsArgs() = %v, want %v", got, test.want)
			}
			for i := range got {
				if got[i] != test.want[i] {
					t.Fatalf("routerMetricsArgs() = %v, want %v", got, test.want)
				}
			}
		})
	}
}

func TestNonpositiveMetricsPortOmitsServiceAndContainerPort(t *testing.T) {
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Service: vllmv1alpha1.ServiceSpec{
				Metrics: vllmv1alpha1.MetricsPortSpec{
					PortSpec: vllmv1alpha1.PortSpec{TargetPort: DefaultAPIPort},
				},
			},
		},
	}
	r := &SemanticRouterReconciler{}
	for _, mode := range []string{GatewayModeIntegration, GatewayModeStandalone} {
		for _, arg := range []string{"-metrics-port=0", "-metrics-port=-1"} {
			t.Run(mode+"/"+arg, func(t *testing.T) {
				sr.Spec.Args = []string{arg}
				if _, _, ok := metricsServicePort(t, sr, mode); ok {
					t.Fatal("disabled metrics listener must not add a Service port")
				}
				for _, port := range r.generateContainers(sr, mode)[0].Ports {
					if port.Name == "metrics" {
						t.Fatal("disabled metrics listener must not declare a container port")
					}
				}
			})
		}
	}
}

func TestReconcileDeploymentValidatesMetricsPort(t *testing.T) {
	for _, test := range []struct {
		name     string
		mode     string
		target   int32
		args     []string
		disabled bool
		wantErr  string
	}{
		{name: "default", mode: GatewayModeStandalone},
		{name: "custom", mode: GatewayModeStandalone, target: 19291},
		{name: "management collision", mode: GatewayModeStandalone, target: 8080, wantErr: "management API"},
		{name: "hidden metrics still bind", mode: GatewayModeStandalone, target: 8080, disabled: true, wantErr: "management API"},
		{name: "metrics override removes collision", mode: GatewayModeStandalone, target: 8080, args: []string{"-metrics-port=19291"}},
		{name: "metrics override introduces collision", mode: GatewayModeStandalone, target: 19291, args: []string{"-metrics-port=0x1f90"}, wantErr: "management API"},
		{name: "custom API collision", mode: GatewayModeStandalone, target: 19291, args: []string{"--api-port", "045533"}, wantErr: "management API"},
		{name: "API override frees port", mode: GatewayModeStandalone, target: 8080, args: []string{"-api-port=18080"}},
		{name: "boolean positional stops API override", mode: GatewayModeStandalone, target: 8080, args: []string{"-enable-api", "true", "-api-port=18080"}, wantErr: "management API"},
		{name: "boolean positional stops disable", mode: GatewayModeStandalone, target: 8080, args: []string{"-enable-api", "false"}, wantErr: "management API"},
		{name: "positional stops API override", mode: GatewayModeStandalone, target: 8080, args: []string{"positional", "-api-port=18080"}, wantErr: "management API"},
		{name: "zero metrics disables listener", mode: GatewayModeStandalone, target: 8080, args: []string{"-metrics-port=0"}, disabled: true},
		{name: "negative metrics disables listener", mode: GatewayModeStandalone, target: 8080, args: []string{"-metrics-port=-1"}, disabled: true},
		{name: "zero metrics ignores standalone collision", mode: GatewayModeStandalone, target: DefaultListenerPort, args: []string{"-metrics-port=0"}},
		{name: "zero metrics ignores extproc collision", mode: GatewayModeIntegration, target: DefaultGRPCPort, args: []string{"-metrics-port=0"}},
		{name: "API zero restores default", mode: GatewayModeStandalone, target: 8080, args: []string{"-api-port=18080", "-api-port=0"}, wantErr: "management API"},
		{name: "API zero frees previous override", mode: GatewayModeStandalone, target: 18080, args: []string{"-api-port=18080", "-api-port=0"}},
		{name: "disabled API frees port", mode: GatewayModeStandalone, target: 8080, args: []string{"-enable-api=false"}},
		{name: "disabled API boolean form", mode: GatewayModeStandalone, target: 8080, args: []string{"--enable-api=0"}},
		{name: "last API flag enables", mode: GatewayModeStandalone, target: 8080, args: []string{"-enable-api=false", "--enable-api"}, wantErr: "management API"},
		{name: "last API flag disables", mode: GatewayModeStandalone, target: 8080, args: []string{"-enable-api", "--enable-api=false"}},
		{name: "API flag after terminator", mode: GatewayModeStandalone, target: 8080, args: []string{"--", "-enable-api=false"}, wantErr: "management API"},
		{name: "API port after terminator", mode: GatewayModeStandalone, target: 8080, args: []string{"--", "-api-port=18080"}, wantErr: "management API"},
		{name: "standalone collision", mode: GatewayModeStandalone, target: DefaultListenerPort, wantErr: "standalone inference"},
		{name: "inactive standalone port", mode: GatewayModeIntegration, target: DefaultListenerPort},
		{name: "extproc collision", mode: GatewayModeIntegration, target: DefaultGRPCPort, wantErr: "gRPC ExtProc"},
		{name: "inactive extproc port", mode: GatewayModeStandalone, target: DefaultGRPCPort},
		{name: "custom extproc collision", mode: GatewayModeIntegration, target: 19291, args: []string{"-port=045533"}, wantErr: "gRPC ExtProc"},
		{name: "extproc override frees port", mode: GatewayModeIntegration, target: DefaultGRPCPort, args: []string{"-port=50052"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			r, sr := deploymentConfigTestRouter(t)
			sr.Spec.Service.Metrics.TargetPort = test.target
			sr.Spec.Service.Metrics.Enabled = ptr.To(!test.disabled)
			sr.Spec.Args = test.args
			if err := r.reconcileConfigMap(context.Background(), sr); err != nil {
				t.Fatal(err)
			}
			err := r.reconcileDeployment(context.Background(), sr, test.mode)
			if test.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), test.wantErr) {
					t.Fatalf("expected %q conflict, got %v", test.wantErr, err)
				}
			} else if err != nil {
				t.Fatalf("non-conflicting metrics port rejected: %v", err)
			}
		})
	}
}

func TestMetricsPortConflictPreservesExistingDeployment(t *testing.T) {
	for _, mode := range []string{GatewayModeIntegration, GatewayModeStandalone} {
		t.Run(mode, func(t *testing.T) {
			ctx := context.Background()
			r, sr := deploymentConfigTestRouter(t)
			if mode == GatewayModeIntegration {
				if err := gwapiv1.Install(r.Scheme); err != nil {
					t.Fatal(err)
				}
				gateway := &gwapiv1.Gateway{ObjectMeta: metav1.ObjectMeta{Name: "gateway", Namespace: sr.Namespace}}
				if err := r.Create(ctx, gateway); err != nil {
					t.Fatal(err)
				}
				sr.Spec.Gateway = &vllmv1alpha1.GatewaySpec{
					ExistingRef: &vllmv1alpha1.GatewayReference{Name: gateway.Name, Namespace: gateway.Namespace},
				}
			}
			sr.Spec.Service.Metrics.TargetPort = DefaultAPIPort
			if err := r.reconcileConfigMap(ctx, sr); err != nil {
				t.Fatal(err)
			}
			before := r.generateDeployment(sr, mode)
			before.Spec.Template.Spec.Containers[0].Args = routerGatewayArgs(mode)
			for i := range before.Spec.Template.Spec.Containers[0].Ports {
				port := &before.Spec.Template.Spec.Containers[0].Ports[i]
				if port.Name == "metrics" {
					port.ContainerPort = DefaultMetricsPort
				}
			}
			if err := r.Create(ctx, before); err != nil {
				t.Fatal(err)
			}
			serviceBefore := r.generateService(sr, mode)
			if err := r.Create(ctx, serviceBefore); err != nil {
				t.Fatal(err)
			}
			_, err := r.reconcileOwnedResources(ctx, sr, logr.Discard())
			if err == nil || !strings.Contains(err.Error(), "metrics port 8080 conflicts with management API") {
				t.Errorf("expected management API port conflict, got %v", err)
			}
			key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
			after := &appsv1.Deployment{}
			if err := r.Get(ctx, key, after); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(before.Spec, after.Spec) || before.ResourceVersion != after.ResourceVersion {
				t.Fatal("port conflict must leave the existing Deployment unchanged")
			}
			serviceAfter := &corev1.Service{}
			if err := r.Get(ctx, key, serviceAfter); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(serviceBefore.Spec, serviceAfter.Spec) || serviceBefore.ResourceVersion != serviceAfter.ResourceVersion {
				t.Fatal("port conflict must leave the existing Service unchanged")
			}
			sr.Spec.Service.Metrics.TargetPort = 19291
			if _, err := r.reconcileOwnedResources(ctx, sr, logr.Discard()); err != nil {
				t.Fatalf("corrected configuration must reconcile: %v", err)
			}
			if err := r.Get(ctx, key, after); err != nil {
				t.Fatal(err)
			}
			if got := listeningPort(t, after.Spec.Template.Spec.Containers[0].Args); got != 19291 {
				t.Fatalf("corrected listener port = %d, want 19291", got)
			}
			if err := r.Get(ctx, key, serviceAfter); err != nil {
				t.Fatal(err)
			}
			for _, port := range serviceAfter.Spec.Ports {
				if port.Name == "metrics" && port.TargetPort.IntVal != 19291 {
					t.Fatalf("corrected metrics Service target = %v, want 19291", port.TargetPort)
				}
			}
		})
	}
}

func TestGeneratedMetricsFlagPrecedesSpecArgs(t *testing.T) {
	specArgs := []string{"-metrics-port=19291", "-secure=true"}
	sr := &vllmv1alpha1.SemanticRouter{
		Spec: vllmv1alpha1.SemanticRouterSpec{
			Service: vllmv1alpha1.ServiceSpec{
				Metrics: vllmv1alpha1.MetricsPortSpec{
					PortSpec: vllmv1alpha1.PortSpec{TargetPort: 19291},
				},
			},
			Args: specArgs,
		},
	}
	r := &SemanticRouterReconciler{}
	for _, mode := range []string{GatewayModeIntegration, GatewayModeStandalone} {
		t.Run(mode, func(t *testing.T) {
			args := r.generateContainers(sr, mode)[0].Args
			gateway := routerGatewayArgs(mode)
			if len(args) != len(gateway)+1+len(specArgs) {
				t.Fatalf("args = %v, want gateway flags, the metrics flag, then spec.args", args)
			}
			for i, want := range gateway {
				if args[i] != want {
					t.Fatalf("args[%d] = %q, want gateway flag %q", i, args[i], want)
				}
			}
			if args[len(gateway)] != "-metrics-port=19291" {
				t.Fatalf("generated metrics flag must precede spec.args, got %v", args)
			}
			for i, want := range specArgs {
				if args[len(gateway)+1+i] != want {
					t.Fatalf("spec.args must keep their order and last word: %v", args)
				}
			}
		})
	}
}
