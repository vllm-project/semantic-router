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
	"testing"

	"k8s.io/utils/ptr"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// The Service metrics target, the Deployment's named metrics container port,
// and the port the Router's arguments actually bind must be one number (#7822).
// listeningPort reads the generated arguments the way the Router's flag package
// does: the last -metrics-port wins, and no flag means the default.
func listeningPort(args []string) int32 {
	if port, ok := routerMetricsPortArg(args); ok {
		return port
	}
	return DefaultMetricsPort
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
				bound := listeningPort(r.generateContainers(sr, mode)[0].Args)
				if target != test.want || containerPort != test.want || bound != test.want {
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
		{name: "last wins", args: []string{"-metrics-port=1111", "-metrics-port=2222"}, want: 2222, found: true},
		{name: "stops at double dash", args: []string{"-metrics-port=1111", "--", "-metrics-port=2222"}, want: 1111, found: true},
		{name: "after double dash only", args: []string{"--", "-metrics-port=2222"}},
		{name: "not a number", args: []string{"-metrics-port=abc"}},
		{name: "zero", args: []string{"-metrics-port=0"}},
		{name: "negative", args: []string{"-metrics-port=-5"}},
		{name: "above range", args: []string{"-metrics-port=70000"}},
		{name: "invalid after valid keeps last valid", args: []string{"-metrics-port=1111", "-metrics-port=abc"}, want: 1111, found: true},
		{name: "bare flag without value", args: []string{"-metrics-port"}},
		{name: "flag followed by flag", args: []string{"-metrics-port", "-secure"}},
		{name: "minimum", args: []string{"-metrics-port=1"}, want: 1, found: true},
		{name: "maximum", args: []string{"-metrics-port=65535"}, want: 65535, found: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, found := routerMetricsPortArg(test.args)
			if found != test.found || got != test.want {
				t.Fatalf("routerMetricsPortArg(%v) = (%d, %v), want (%d, %v)",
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
