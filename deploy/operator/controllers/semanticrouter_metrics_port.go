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
	"flag"
	"fmt"
	"io"
	"strconv"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// The Router binds its Prometheus listener to -metrics-port (default 9190).
// The Service's metrics target, the Deployment's named metrics container port,
// and the generated startup arguments must all agree on that one port, or
// scraping through the Service fails while readiness stays green (#7822).

// effectiveMetricsPort is the port the Router's metrics listener actually
// binds: spec.service.metrics.targetPort, or DefaultMetricsPort when omitted.
// An explicit -metrics-port in spec.args overrides the declared target, last
// value wins, matching the Router's flag parsing and the convention that
// spec.args overrides operator-generated arguments.
func effectiveMetricsPort(sr *vllmv1alpha1.SemanticRouter) int32 {
	if port, ok := routerPortArg(sr.Spec.Args, "metrics-port"); ok {
		return port
	}
	return servicePortOrDefault(sr.Spec.Service.Metrics.TargetPort, DefaultMetricsPort)
}

// routerMetricsArgs carries the declared metrics target into the Router's
// startup arguments. It precedes spec.args, so an explicit -metrics-port there
// keeps its override; the default port needs no flag.
func routerMetricsArgs(sr *vllmv1alpha1.SemanticRouter) []string {
	target := servicePortOrDefault(sr.Spec.Service.Metrics.TargetPort, DefaultMetricsPort)
	if target == DefaultMetricsPort {
		return nil
	}
	return []string{"-metrics-port=" + strconv.Itoa(int(target))}
}

func validateMetricsPort(sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	metricsPort := effectiveMetricsPort(sr)
	if metricsPort == 0 {
		return nil
	}
	apiPort := DefaultAPIPort
	if port, ok := routerPortArg(sr.Spec.Args, "api-port"); ok {
		apiPort = servicePortOrDefault(port, DefaultAPIPort)
	}
	if routerAPIEnabled(sr.Spec.Args) && metricsPort == apiPort {
		return fmt.Errorf("metrics port %d conflicts with management API; choose a different spec.service.metrics.targetPort or -metrics-port", metricsPort)
	}
	if gatewayMode == GatewayModeStandalone {
		if metricsPort == DefaultListenerPort {
			return fmt.Errorf("metrics port %d conflicts with standalone inference listener", metricsPort)
		}
	} else {
		grpcPort := DefaultGRPCPort
		if port, ok := routerPortArg(sr.Spec.Args, "port"); ok {
			grpcPort = port
		}
		if metricsPort == grpcPort {
			return fmt.Errorf("metrics port %d conflicts with gRPC ExtProc listener", metricsPort)
		}
	}
	return nil
}

func routerAPIEnabled(args []string) bool {
	flags, err := parseRouterFlags(args)
	if err != nil {
		return true
	}
	enabled, _ := flags.Lookup("enable-api").Value.(flag.Getter)
	return enabled.Get().(bool)
}

func parseRouterFlags(args []string) (*flag.FlagSet, error) {
	flags := flag.NewFlagSet("router", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	flags.String("config", "", "")
	flags.Int("port", int(DefaultGRPCPort), "")
	flags.Int("api-port", 0, "")
	flags.String("api-bind", "", "")
	flags.String("management-auth-mode", "", "")
	flags.Bool("management-remote-exposure", false, "")
	flags.Int("metrics-port", int(DefaultMetricsPort), "")
	flags.String("metrics-bind", "", "")
	flags.Bool("enable-api", true, "")
	flags.Bool("secure", false, "")
	flags.String("cert-path", "", "")
	flags.String("kubeconfig", "", "")
	flags.String("namespace", "", "")
	flags.Bool("download-only", false, "")
	flags.Bool("validate-config", false, "")
	flags.Bool("migrate-config", false, "")
	flags.String("gateway", "", "")
	flags.String("listener-address", "", "")
	flags.Int("config-history-limit", 0, "")
	return flags, flags.Parse(args)
}

func routerPortArg(args []string, flagName string) (int32, bool) {
	flags, err := parseRouterFlags(args)
	if err != nil {
		return 0, false
	}
	value, _ := flags.Lookup(flagName).Value.(flag.Getter)
	parsed := int64(value.Get().(int))
	// The Router disables the metrics listener for any nonpositive port.
	if flagName == "metrics-port" && parsed < 0 {
		parsed = 0
	}
	if parsed < 0 || parsed > 65535 {
		return 0, false
	}
	found := false
	flags.Visit(func(parsed *flag.Flag) {
		if parsed.Name == flagName {
			found = true
		}
	})
	if !found {
		return 0, false
	}
	if parsed == 0 && flagName != "api-port" && flagName != "metrics-port" {
		return 0, false
	}
	return int32(parsed), true
}
