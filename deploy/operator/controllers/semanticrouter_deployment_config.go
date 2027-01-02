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
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/types"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

const deploymentConfigChecksumAnnotation = "vllm.ai/config-checksum"

// standaloneRequestedAnnotation marks a Deployment that a current image
// switched to standalone on purpose, by removing gateway.existingRef. Its value
// is the image that made the switch: while spec.image still matches, the ready
// legacy ReplicaSet from before the switch is never mistaken for a failed
// upgrade and restored. Once the image changes, even back to a legacy one, the
// marker no longer applies.
const standaloneRequestedAnnotation = "vllm.ai/standalone-requested"

// extProcTargetAnnotation records the grpc Service target on the Router's
// Deployment (a port number, "grpc" for the named port, or
// extProcTargetUnknown), so a recreated
// Service, or one back from standalone mode, keeps reaching Pods that serve
// another port than they declare. An Operator release that does not know
// extProcTargetUnknown reads it as the named port.
const extProcTargetAnnotation = "vllm.ai/ext-proc-target-port"

// extProcTargetUnknown is the extProcTargetAnnotation value when the target
// depends on Pods whose ext_proc port the Operator cannot read, and neither
// the grpc Service nor a record said which port they serve (see
// currentExtProcTarget).
const extProcTargetUnknown = "unknown"

// Roll the Pod when its mounted configuration changes, so backend discovery
// reaches the Router's model selection as one configuration revision.
func (r *SemanticRouterReconciler) annotateDeploymentConfig(
	ctx context.Context,
	sr *vllmv1alpha1.SemanticRouter,
	deployment *appsv1.Deployment,
) error {
	names := []string{sr.Name + "-config"}
	hash := sha256.New()
	encoder := json.NewEncoder(hash)
	for _, name := range names {
		cm := &corev1.ConfigMap{}
		if err := r.Get(ctx, types.NamespacedName{Namespace: sr.Namespace, Name: name}, cm); err != nil {
			return fmt.Errorf("read deployment configuration %s: %w", name, err)
		}
		// JSON orders map keys. Ignore object metadata to avoid a rollout on
		// resource-version or annotation updates that leave the files intact.
		if err := encoder.Encode(struct {
			Name       string
			Data       map[string]string
			BinaryData map[string][]byte
		}{name, cm.Data, cm.BinaryData}); err != nil {
			return fmt.Errorf("hash deployment configuration %s: %w", name, err)
		}
	}
	annotations := maps.Clone(deployment.Spec.Template.Annotations)
	if annotations == nil {
		annotations = make(map[string]string)
	}
	annotations[deploymentConfigChecksumAnnotation] = fmt.Sprintf("%x", hash.Sum(nil))
	deployment.Spec.Template.Annotations = annotations
	return nil
}
