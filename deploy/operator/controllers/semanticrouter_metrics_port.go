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
	"fmt"
	"strconv"
	"strings"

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
	enabled := true
	for _, arg := range args {
		if arg == "--" {
			break
		}
		name, value, hasValue := strings.Cut(arg, "=")
		if name != "-enable-api" && name != "--enable-api" {
			continue
		}
		if !hasValue {
			enabled = true
		} else if parsed, err := strconv.ParseBool(value); err == nil {
			enabled = parsed
		}
	}
	return enabled
}

func routerPortArg(args []string, flagName string) (int32, bool) {
	minimum := int64(1)
	if flagName == "api-port" {
		// Zero restores the configured management API port in the Router.
		minimum = 0
	}
	port := int32(0)
	found := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			break
		}
		name, value, hasValue := strings.Cut(arg, "=")
		if name != "-"+flagName && name != "--"+flagName {
			continue
		}
		if !hasValue {
			if i+1 >= len(args) || strings.HasPrefix(args[i+1], "-") {
				continue
			}
			i++
			value = args[i]
		}
		parsed, err := strconv.ParseInt(value, 0, 32)
		if err != nil || parsed < minimum || parsed > 65535 {
			continue
		}
		port = int32(parsed)
		found = true
	}
	return port, found
}
