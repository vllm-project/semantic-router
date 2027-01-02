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
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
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

// routerFlag is one flag on the Router's command line.
type routerFlag struct {
	name     string
	value    string
	hasValue bool
	// written is the value as spec.args write it, before $(VAR) expansion.
	written string
	// unknown is true when the value refers to an environment variable the
	// Operator cannot read, so only the kubelet knows what the Router gets.
	// A flag with unknown set and no name stands for an argument whose flag
	// name the Operator cannot read: parsing stops there, and the Router may
	// read any flag from it.
	unknown bool
}

// routerFlagsUncertain reports whether flags end at an argument whose flag
// name the Operator cannot read, so the Router may get flags it cannot see.
func routerFlagsUncertain(flags []routerFlag) bool {
	return slices.ContainsFunc(flags, routerFlag.isUnreadable)
}

// isUnreadable reports whether flag stands for an argument whose flag name
// the Operator cannot read.
func (flag routerFlag) isUnreadable() bool {
	return flag.unknown && flag.name == ""
}

// routerFlags returns the flags the Router's flag package reads from a
// container's args, in order, after the kubelet expands $(VAR) references
// with the container's env. Parsing stops at "--", at the first non-flag
// argument and at malformed syntax (where the Router exits). It also stops at
// an argument whose flag name comes from a variable the Operator cannot read,
// such as $(PORT_FLAG) from a ConfigMap, and records it as the last flag (see
// isUnreadable). routerIntFlag and routerBoolFlag read the flags before it,
// as they did before the Operator expanded spec.env; servedExtProcPort treats
// it as a -port it cannot read. hasValue is false for a non-boolean flag with
// no value.
func routerFlags(args []string, env []corev1.EnvVar) []routerFlag {
	expanded, unknown := expandContainerArgs(args, env)
	var flags []routerFlag
	for i := 0; i < len(expanded); i++ {
		arg := expanded[i]
		if writtenName, _, _ := strings.Cut(args[i], "="); unknown[i] && strings.Contains(writtenName, "$(") {
			// Only the kubelet knows which flag this is, or whether the
			// Router reads any flag after it.
			flags = append(flags, routerFlag{unknown: true})
			break
		}
		if len(arg) < 2 || arg[0] != '-' || arg == "--" {
			break
		}
		name := strings.TrimPrefix(arg[1:], "-")
		if name == "" || name[0] == '-' || name[0] == '=' {
			break
		}
		flag := routerFlag{unknown: unknown[i]}
		flag.name, flag.value, flag.hasValue = strings.Cut(name, "=")
		if flag.hasValue {
			_, flag.written, _ = strings.Cut(args[i], "=")
		}
		if !flag.hasValue && !routerBoolFlags[flag.name] && i+1 < len(expanded) {
			i++
			flag.value, flag.written, flag.hasValue, flag.unknown = expanded[i], args[i], true, unknown[i]
		}
		flags = append(flags, flag)
	}
	return flags
}

// expandContainerArgs expands $(VAR) references in args as the kubelet does
// before it starts the container: $$ is a literal $, and a reference to a
// variable the container does not define stays as written. unknown[i] is true
// when args[i] refers to a variable whose value the Operator cannot know: one
// set with valueFrom, or one it does not define, which the kubelet may still
// provide (Service links).
func expandContainerArgs(args []string, env []corev1.EnvVar) ([]string, []bool) {
	values := map[string]string{}
	for _, v := range env {
		// An env value can refer to the variables defined before it.
		value, unknown := expandContainerVars(v.Value, values)
		delete(values, v.Name)
		if v.ValueFrom != nil || unknown {
			continue
		}
		values[v.Name] = value
	}
	expanded := make([]string, len(args))
	unknown := make([]bool, len(args))
	for i, arg := range args {
		expanded[i], unknown[i] = expandContainerVars(arg, values)
	}
	return expanded, unknown
}

// expandContainerVars follows the kubelet's expansion syntax
// (k8s.io/kubernetes third_party/forked/golang/expansion).
func expandContainerVars(input string, values map[string]string) (string, bool) {
	var out strings.Builder
	unknown := false
	for i := 0; i < len(input); i++ {
		if input[i] != '$' || i+1 == len(input) {
			out.WriteByte(input[i])
			continue
		}
		switch input[i+1] {
		case '$':
			out.WriteByte('$')
			i++
		case '(':
			end := strings.IndexByte(input[i+2:], ')')
			if end < 0 {
				out.WriteString("$(")
				i++
				continue
			}
			name := input[i+2 : i+2+end]
			if value, ok := values[name]; ok {
				out.WriteString(value)
			} else {
				// valueFrom, or not defined here: kept as written, unless the
				// kubelet has a value for it.
				unknown = true
				out.WriteString("$(" + name + ")")
			}
			i += 2 + end
		default:
			out.WriteByte('$')
		}
	}
	return out.String(), unknown
}

// routerBoolFlag returns the last value flags give the Router's boolean flag
// name, or fallback. A value the Router cannot parse counts as true; the
// Router exits on it anyway. known is false when the last value comes from an
// environment variable the Operator cannot read.
func routerBoolFlag(flags []routerFlag, name string, fallback bool) (value, known bool) {
	value, known = fallback, true
	for _, flag := range flags {
		if flag.name != name {
			continue
		}
		value, known = true, !flag.unknown
		if flag.hasValue {
			parsed, err := strconv.ParseBool(flag.value)
			value = err != nil || parsed
		}
	}
	return value, known
}

// routerIntFlag reads the Router's integer flag name as flag.Int does (base
// prefixes and leading-0 octal too). The Router's flag package parses every
// occurrence in order and exits on the first value it cannot parse, so each
// one is checked; when all parse, the last one wins. known is false when the
// last value comes from an environment variable the Operator cannot read.
func routerIntFlag(flags []routerFlag, name string) (value int64, found, known bool, err error) {
	for _, flag := range flags {
		if flag.name != name {
			continue
		}
		found = true
		if !flag.hasValue {
			return 0, true, true, fmt.Errorf("spec.args set -%s without a value", name)
		}
		if flag.unknown {
			value, known = 0, false
			continue
		}
		parsed, parseErr := strconv.ParseInt(flag.value, 0, strconv.IntSize)
		if parseErr != nil {
			return 0, true, true, fmt.Errorf("spec.args set -%s=%s, which is not a valid port", name, describeFlagValue(flag))
		}
		value, known = parsed, true
	}
	return value, found, known, nil
}

// describeFlagValue shows a value as spec.args write it, and what it expands
// to when that differs.
func describeFlagValue(flag routerFlag) string {
	if flag.written == flag.value {
		return flag.value
	}
	return fmt.Sprintf("%s (%q once spec.env is expanded)", flag.written, flag.value)
}

// servedExtProcPort is the port the Router in container serves ext_proc on,
// as its own args and env say: the -port flag, else the Router's default.
// It returns false when the Operator cannot tell, which includes an argument
// whose flag name it cannot read: that argument may set -port.
func servedExtProcPort(container *corev1.Container) (int32, bool) {
	flags := routerFlags(container.Args, container.Env)
	if routerFlagsUncertain(flags) {
		return 0, false
	}
	port, found, known, err := routerIntFlag(flags, "port")
	switch {
	case !found:
		return DefaultGRPCPort, true
	case err != nil || !known || port < 1 || port > 65535:
		return 0, false
	}
	return int32(port), true
}

// routerExtProcPort is the port a gateway-integration Router serves ext_proc
// on: the -port in spec.args, else spec.service.grpc.targetPort, else 50051.
// spec.args are read after the kubelet expands $(VAR) with spec.env. A -port
// the Operator cannot read (a valueFrom variable, or one spec.env does not
// define) is trusted to be the target port, as before the Operator passed
// -port. On an error it returns the target port; reconcileDeployment refuses
// the spec before the Deployment is written.
func routerExtProcPort(sr *vllmv1alpha1.SemanticRouter) (int32, error) {
	target := servicePortOrDefault(sr.Spec.Service.GRPC.TargetPort, DefaultGRPCPort)
	port, found, known, err := routerIntFlag(routerFlags(sr.Spec.Args, sr.Spec.Env), "port")
	if err != nil {
		return target, err
	}
	if !found || !known {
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
	if _, found, _, _ := routerIntFlag(routerFlags(sr.Spec.Args, sr.Spec.Env), "port"); found {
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
	flags := routerFlags(sr.Spec.Args, sr.Spec.Env)
	if routerFlagsUncertain(flags) {
		// An argument whose flag name the Operator cannot read may set
		// -enable-api, -api-port or -metrics-port: leave those to the Router.
		return nil
	}

	// The Operator's config does not set management_api.port, so the API
	// listens on -api-port or the Router's default. Invalid values, and values
	// the Operator cannot read, are left for the Router to report.
	enableAPI, enableAPIKnown := routerBoolFlag(flags, "enable-api", true)
	apiPort, apiFound, apiKnown, apiErr := routerIntFlag(flags, "api-port")
	if !apiFound || apiErr != nil || (apiKnown && apiPort <= 0) {
		apiPort, apiKnown = int64(DefaultAPIPort), true
	}
	if enableAPI && enableAPIKnown && apiKnown && int64(port) == apiPort {
		return fmt.Errorf("the Router's ext_proc port %d is also its management API port: choose another spec.service.grpc.targetPort", port)
	}
	metricsPort, metricsFound, metricsKnown, metricsErr := routerIntFlag(flags, "metrics-port")
	if !metricsFound || metricsErr != nil {
		metricsPort, metricsKnown = int64(DefaultMetricsPort), true
	}
	if metricsKnown && metricsPort > 0 && int64(port) == metricsPort {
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
		Message:            err.Error() + ". Until this is fixed, the Operator does not write it to the Pod template, and the Service, Ingress and Route keep the gateway mode of the running Pods.",
	})
}

// updateExtProcPortDeferredCondition reports a port change that waits until
// Pods that serve deferred without declaring it are replaced. keepErr says why
// the Pod template could not serve deferred and stays as it is, with every
// other change to it, which reportRefusedRollout reports as not progressing.
func updateExtProcPortDeferredCondition(sr *vllmv1alpha1.SemanticRouter, deferred int32, keepErr error) {
	if deferred == 0 {
		meta.RemoveStatusCondition(&sr.Status.Conditions, typeExtProcPortDeferred)
		return
	}
	want, _ := routerExtProcPort(sr)
	reason := "PodsServeUndeclaredPort"
	message := fmt.Sprintf(
		"Running Pods serve ext_proc on %d but declare another grpc port, as Pods from Operator releases before #8078 do. "+
			"New Pods serve %d too, and the Service targets it by number, until those Pods are replaced; then the port moves to %d.",
		deferred, deferred, want)
	if keepErr != nil {
		reason = reasonExtProcPodTemplateKept
		legacy := fmt.Sprintf(
			"Running Pods serve ext_proc on %d but declare another grpc port, as Pods from Operator releases before #8078 do. ",
			deferred)
		if errors.Is(keepErr, errUnreadableDeferredPort) {
			message = legacy + fmt.Sprintf(
				"New Pods cannot be made to serve %d: %s. The Pod template and every other change to it wait: "+
					"set spec.service.grpc.targetPort, and any -port in spec.args or a ConfigMap, back to %d "+
					"until those Pods are replaced, then move them to %d.",
				deferred, keepErr.Error(), deferred, want)
		} else {
			collision, _, _ := strings.Cut(keepErr.Error(), ": choose another")
			message = legacy + fmt.Sprintf(
				"New Pods cannot serve %d: with the new spec.args, %s. The Pod template and every other change to it wait: "+
					"undo the spec.args change that moved that port until those Pods are replaced.",
				deferred, collision)
		}
	}
	meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
		ObservedGeneration: sr.Generation,
		Type:               typeExtProcPortDeferred,
		Status:             metav1.ConditionTrue,
		Reason:             reason,
		Message:            message,
	})
}

// podTemplateKept reports whether reconcileDeployment kept the running Pod
// template instead of the spec: a refused port, or a port change that could
// not be deferred.
func podTemplateKept(sr *vllmv1alpha1.SemanticRouter) *metav1.Condition {
	if conflict := meta.FindStatusCondition(sr.Status.Conditions, typeRouterPortConflict); conflict != nil && conflict.Status == metav1.ConditionTrue {
		return conflict
	}
	if deferred := meta.FindStatusCondition(sr.Status.Conditions, typeExtProcPortDeferred); deferred != nil &&
		deferred.Status == metav1.ConditionTrue && deferred.Reason == reasonExtProcPodTemplateKept {
		return deferred
	}
	return nil
}

// reportRefusedRollout keeps a refused generation from reading as rolled out:
// the running Pods may still be Available, but they run the previous spec.
func reportRefusedRollout(sr *vllmv1alpha1.SemanticRouter) {
	kept := podTemplateKept(sr)
	if kept == nil {
		return
	}
	if sr.Status.Phase == "Running" {
		sr.Status.Phase = "Progressing"
	}
	meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
		ObservedGeneration: sr.Generation,
		Type:               typeProgressingSemanticRouter,
		Status:             metav1.ConditionFalse,
		Reason:             kept.Type,
		Message:            kept.Message,
	})
}
