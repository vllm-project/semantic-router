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
	"maps"
	"slices"
	"strings"
)

// An object's annotations are shared. kubectl rollout restart, platform
// controllers and users write keys next to the ones the Operator sets from the
// SemanticRouter. The Operator therefore reconciles only its own keys, and
// records them on the object so that it can tell a key the SemanticRouter
// dropped, which it removes, from a key another actor added, which it keeps.
const (
	// managedAnnotationsAnnotation, on a ServiceAccount or an Ingress, lists
	// the annotation keys the Operator set on that object.
	managedAnnotationsAnnotation = "vllm.ai/managed-annotations"

	// managedPodAnnotationsAnnotation, on a Deployment, lists the annotation
	// keys the Operator set on the pod template. It is on the Deployment and
	// not on the pod template, where writing it would roll the pods.
	managedPodAnnotationsAnnotation = "vllm.ai/managed-pod-annotations"
)

// mergeManagedAnnotations returns current with the Operator's keys brought to
// desired. A key the record lists that desired no longer has is removed. Every
// other key of current belongs to another actor and is kept. The record is the
// value recordManagedAnnotations wrote on the previous reconcile; an object
// from an Operator that kept no record has an empty one, and keeps all its
// keys. Neither map is modified.
func mergeManagedAnnotations(current, desired map[string]string, record string) map[string]string {
	merged := make(map[string]string, len(current)+len(desired))
	maps.Copy(merged, current)
	for key := range strings.SplitSeq(record, ",") {
		if _, wanted := desired[key]; !wanted {
			delete(merged, key)
		}
	}
	maps.Copy(merged, desired)
	return merged
}

// recordManagedAnnotations returns annotations with recordKey listing the keys
// of desired, or without recordKey when desired is empty. Annotation keys
// contain no comma, so the list is comma-separated. annotations is not
// modified.
func recordManagedAnnotations(annotations map[string]string, recordKey string, desired map[string]string) map[string]string {
	recorded := make(map[string]string, len(annotations)+1)
	maps.Copy(recorded, annotations)
	if len(desired) == 0 {
		delete(recorded, recordKey)
		return recorded
	}
	recorded[recordKey] = strings.Join(slices.Sorted(maps.Keys(desired)), ",")
	return recorded
}

// recordStandaloneRequested sets or clears the marker that the given image was
// switched to standalone on purpose. annotations is not modified.
func recordStandaloneRequested(annotations map[string]string, image string, requested bool) map[string]string {
	recorded := make(map[string]string, len(annotations)+1)
	maps.Copy(recorded, annotations)
	if requested {
		recorded[standaloneRequestedAnnotation] = image
	} else {
		delete(recorded, standaloneRequestedAnnotation)
	}
	return recorded
}

// managedObjectAnnotations returns the annotations of an object that carries
// its own record: current with the Operator's keys brought to desired, and the
// record of those keys.
func managedObjectAnnotations(current, desired map[string]string) map[string]string {
	merged := mergeManagedAnnotations(current, desired, current[managedAnnotationsAnnotation])
	return recordManagedAnnotations(merged, managedAnnotationsAnnotation, desired)
}
