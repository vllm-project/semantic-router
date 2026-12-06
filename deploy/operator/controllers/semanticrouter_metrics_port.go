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
	if port, ok := routerMetricsPortArg(sr.Spec.Args); ok {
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

// routerMetricsPortArg reads an explicit -metrics-port from spec.args the way
// the Router's flag package does: the -metrics-port=N and -metrics-port N
// forms, last occurrence wins, and parsing stops at "--". A value the Router
// would reject at startup is left to it rather than guessed at here.
func routerMetricsPortArg(args []string) (int32, bool) {
	port := int32(0)
	found := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			break
		}
		name, value, hasValue := strings.Cut(arg, "=")
		if name != "-metrics-port" && name != "--metrics-port" {
			continue
		}
		if !hasValue {
			if i+1 >= len(args) || strings.HasPrefix(args[i+1], "-") {
				continue
			}
			i++
			value = args[i]
		}
		parsed, err := strconv.ParseInt(value, 10, 32)
		if err != nil || parsed < 1 || parsed > 65535 {
			continue
		}
		port = int32(parsed)
		found = true
	}
	return port, found
}
