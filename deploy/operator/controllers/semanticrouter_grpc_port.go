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

	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// routerBoolFlags are the Router's boolean flags (cmd/runtime_bootstrap.go).
// They take a value only as -name=value; every other flag also takes the next
// argument as its value. Flags that libraries register on the Router's
// command line are not listed.
var routerBoolFlags = map[string]bool{
	"enable-api":                 true,
	"management-remote-exposure": true,
	"secure":                     true,
	"download-only":              true,
	"validate-config":            true,
	"migrate-config":             true,
}

// walkRouterFlags calls visit for each flag in args, in order, as the Router's
// flag package reads them: it stops at "--", at the first non-flag argument
// and at malformed syntax (where the Router exits). hasValue is false for a
// non-boolean flag with no value.
func walkRouterFlags(args []string, visit func(name, value string, hasValue bool)) {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if len(arg) < 2 || arg[0] != '-' || arg == "--" {
			return
		}
		name := strings.TrimPrefix(arg[1:], "-")
		if name == "" || name[0] == '-' || name[0] == '=' {
			return
		}
		name, value, hasValue := strings.Cut(name, "=")
		if !hasValue && !routerBoolFlags[name] && i+1 < len(args) {
			i++
			value, hasValue = args[i], true
		}
		visit(name, value, hasValue)
	}
}

// routerBoolFlag returns the last value args give the Router's boolean flag
// name, or fallback. A value the Router cannot parse counts as true; the
// Router exits on it anyway.
func routerBoolFlag(args []string, name string, fallback bool) bool {
	result := fallback
	walkRouterFlags(args, func(flagName, value string, hasValue bool) {
		if flagName != name {
			return
		}
		result = true
		if hasValue {
			parsed, err := strconv.ParseBool(value)
			result = err != nil || parsed
		}
	})
	return result
}

// routerIntFlag returns the last value args give the Router's integer flag
// name, parsed as flag.Int parses it (base prefixes and leading-0 octal too).
func routerIntFlag(args []string, name string) (int64, bool, error) {
	var value string
	found, hasValue := false, false
	walkRouterFlags(args, func(flagName, v string, ok bool) {
		if flagName == name {
			found, value, hasValue = true, v, ok
		}
	})
	if !found {
		return 0, false, nil
	}
	if !hasValue {
		return 0, true, fmt.Errorf("spec.args set -%s without a value", name)
	}
	parsed, err := strconv.ParseInt(value, 0, strconv.IntSize)
	if err != nil {
		return 0, true, fmt.Errorf("spec.args set -%s=%s, which is not a valid port", name, value)
	}
	return parsed, true, nil
}

// routerExtProcPort is the port a gateway-integration Router serves ext_proc
// on: the -port in spec.args, else spec.service.grpc.targetPort, else 50051.
// On an error it returns the target port; reconcileDeployment refuses the spec
// before anything generated from it is written.
func routerExtProcPort(sr *vllmv1alpha1.SemanticRouter) (int32, error) {
	target := servicePortOrDefault(sr.Spec.Service.GRPC.TargetPort, DefaultGRPCPort)
	port, found, err := routerIntFlag(sr.Spec.Args, "port")
	if err != nil {
		return target, err
	}
	if !found {
		return target, nil
	}
	if port < 1 || port > 65535 {
		return target, fmt.Errorf("spec.args set -port=%d, which is not a valid port", port)
	}
	if sr.Spec.Service.GRPC.TargetPort != 0 && int32(port) != sr.Spec.Service.GRPC.TargetPort {
		return target, fmt.Errorf(
			"spec.args set -port=%d, but spec.service.grpc.targetPort is %d: remove -port from spec.args or set the same port in both",
			port, sr.Spec.Service.GRPC.TargetPort)
	}
	return int32(port), nil
}

// routerExtProcArgs adds -port when the ext_proc port is not the Router's
// default and spec.args do not set it, so a Router on the defaults keeps its
// Pod template across Operator upgrades.
func routerExtProcArgs(sr *vllmv1alpha1.SemanticRouter, gatewayMode string) []string {
	if gatewayMode == GatewayModeStandalone {
		return nil
	}
	if _, found, _ := routerIntFlag(sr.Spec.Args, "port"); found {
		return nil
	}
	port, _ := routerExtProcPort(sr)
	if port == DefaultGRPCPort {
		return nil
	}
	return []string{fmt.Sprintf("-port=%d", port)}
}

// validateRouterPorts rejects an ext_proc port the Router cannot serve: an
// invalid or conflicting -port, or its management API or metrics port, on
// which the Router exits at startup.
func validateRouterPorts(sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	if gatewayMode == GatewayModeStandalone {
		return nil
	}
	port, err := routerExtProcPort(sr)
	if err != nil {
		return err
	}
	args := sr.Spec.Args

	// The Operator's config does not set management_api.port, so the API
	// listens on -api-port or the Router's default. Invalid values are left
	// for the Router to report.
	if routerBoolFlag(args, "enable-api", true) {
		apiPort := int64(DefaultAPIPort)
		if value, _, err := routerIntFlag(args, "api-port"); err == nil && value > 0 {
			apiPort = value
		}
		if int64(port) == apiPort {
			return fmt.Errorf("the Router's ext_proc port %d is also its management API port: choose another spec.service.grpc.targetPort", port)
		}
	}
	metricsPort := int64(DefaultMetricsPort)
	if value, found, err := routerIntFlag(args, "metrics-port"); found && err == nil {
		metricsPort = value
	}
	if metricsPort > 0 && int64(port) == metricsPort {
		return fmt.Errorf("the Router's ext_proc port %d is also its metrics port: choose another spec.service.grpc.targetPort", port)
	}
	return nil
}

// updateRouterPortCondition reports a spec that validateRouterPorts refused,
// so the reason shows on the SemanticRouter and not only in the Operator log.
func updateRouterPortCondition(sr *vllmv1alpha1.SemanticRouter, err error) {
	if err == nil {
		meta.RemoveStatusCondition(&sr.Status.Conditions, typeRouterPortConflict)
		return
	}
	meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
		ObservedGeneration: sr.Generation,
		Type:               typeRouterPortConflict,
		Status:             metav1.ConditionTrue,
		Reason:             "UnservableExtProcPort",
		Message:            err.Error() + ". The Deployment keeps its current Pod template until this is fixed.",
	})
}

// reportRefusedRollout keeps a refused generation from reading as rolled out:
// the running Pods may still be Available, but they run the previous spec.
func reportRefusedRollout(sr *vllmv1alpha1.SemanticRouter) {
	conflict := meta.FindStatusCondition(sr.Status.Conditions, typeRouterPortConflict)
	if conflict == nil || conflict.Status != metav1.ConditionTrue {
		return
	}
	if sr.Status.Phase == "Running" {
		sr.Status.Phase = "Progressing"
	}
	meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
		ObservedGeneration: sr.Generation,
		Type:               typeProgressingSemanticRouter,
		Status:             metav1.ConditionFalse,
		Reason:             "RouterPortConflict",
		Message:            conflict.Message,
	})
}
