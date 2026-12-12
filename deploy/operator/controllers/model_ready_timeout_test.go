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

	corev1 "k8s.io/api/core/v1"
)

func readyTimeouts(container corev1.Container) []string {
	var values []string
	for _, env := range container.Env {
		if env.Name == modelReadyTimeoutEnv {
			values = append(values, env.Value)
		}
	}
	return values
}

func TestRouterModelWaitFollowsTheStartupProbe(t *testing.T) {
	r := &SemanticRouterReconciler{}
	mode := GatewayModeIntegration

	if got := readyTimeouts(r.generateContainers(probedRouter(), mode)[0]); len(got) != 1 || got[0] != "3600s" {
		t.Fatalf("default startup probe: %s = %v, want [3600s]", modelReadyTimeoutEnv, got)
	}

	sr := probedRouter()
	period, failures := int32(20), int32(90)
	sr.Spec.StartupProbe.PeriodSeconds, sr.Spec.StartupProbe.FailureThreshold = &period, &failures
	if got := readyTimeouts(r.generateContainers(sr, mode)[0]); len(got) != 1 || got[0] != "1800s" {
		t.Fatalf("custom startup probe: %s = %v, want [1800s]", modelReadyTimeoutEnv, got)
	}

	disabled := false
	sr.Spec.StartupProbe.Enabled = &disabled
	if got := readyTimeouts(r.generateContainers(sr, mode)[0]); len(got) != 0 {
		t.Fatalf("disabled startup probe: %s = %v, want unset", modelReadyTimeoutEnv, got)
	}

	sr = probedRouter()
	sr.Spec.Env = []corev1.EnvVar{{Name: modelReadyTimeoutEnv, Value: "25m"}}
	if got := readyTimeouts(r.generateContainers(sr, mode)[0]); len(got) != 1 || got[0] != "25m" {
		t.Fatalf("spec.env: %s = %v, want [25m]", modelReadyTimeoutEnv, got)
	}
	if len(sr.Spec.Env) != 1 {
		t.Fatalf("spec.env was modified: %v", sr.Spec.Env)
	}
}
