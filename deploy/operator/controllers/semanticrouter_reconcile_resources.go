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
	stderrors "errors"
	"fmt"
	"maps"
	"reflect"
	"slices"

	appsv1 "k8s.io/api/apps/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/util/retry"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/log"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

func (r *SemanticRouterReconciler) reconcileServiceAccount(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	if !createsServiceAccount(sr) {
		return nil
	}

	sa := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:        serviceAccountName(sr),
			Namespace:   sr.Namespace,
			Annotations: sr.Spec.ServiceAccount.Annotations,
		},
	}

	if err := controllerutil.SetControllerReference(sr, sa, r.Scheme); err != nil {
		return err
	}

	found := &corev1.ServiceAccount{}
	err := r.Get(ctx, types.NamespacedName{Name: sa.Name, Namespace: sa.Namespace}, found)
	if err != nil && errors.IsNotFound(err) {
		sa.Annotations = managedObjectAnnotations(nil, sa.Annotations)
		return r.Create(ctx, sa)
	} else if err != nil {
		return err
	}

	// Other actors annotate the ServiceAccount too, and the Operator is
	// notified of every change to it. Replacing their keys would have both
	// sides undo each other without end.
	annotations := managedObjectAnnotations(found.Annotations, sa.Annotations)
	if !maps.Equal(found.Annotations, annotations) {
		found.Annotations = annotations
		return r.Update(ctx, found)
	}

	return nil
}

func (r *SemanticRouterReconciler) reconcilePVC(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	if sr.Spec.Persistence.Enabled == nil || !*sr.Spec.Persistence.Enabled {
		return nil
	}

	if sr.Spec.Persistence.ExistingClaim != "" {
		return nil
	}

	// Resolve the managed claim before validating storage. A claim this
	// reconcile already owns needs no StorageClass to keep serving it, so
	// looking the class up first used to abort the whole reconcile -- and with
	// it the Deployment update -- once the class was retired.
	pvc, err := r.generatePVC(sr)
	if err != nil {
		return fmt.Errorf("failed to generate PVC: %w", err)
	}

	found := &corev1.PersistentVolumeClaim{}
	err = r.Get(ctx, types.NamespacedName{Name: pvc.Name, Namespace: pvc.Namespace}, found)
	if err == nil {
		// Nothing here creates another claim, so the class this one was bound
		// with is no longer needed to reconcile the Deployment.
		return nil
	}
	if !errors.IsNotFound(err) {
		return err
	}

	// Only a claim this reconcile has to create needs a StorageClass to exist.
	validatedStorageClass, err := validateStorageClass(ctx, r.Client, sr.Spec.Persistence.StorageClassName)
	if err != nil {
		return fmt.Errorf("StorageClass validation failed: %w", err)
	}

	sr.Spec.Persistence.StorageClassName = validatedStorageClass

	pvc, err = r.generatePVC(sr)
	if err != nil {
		return fmt.Errorf("failed to generate PVC: %w", err)
	}
	if err = controllerutil.SetControllerReference(sr, pvc, r.Scheme); err != nil {
		return err
	}

	return r.Create(ctx, pvc)
}

func (r *SemanticRouterReconciler) reconcileDeployment(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	deployment := r.generateDeployment(sr, gatewayMode)
	hpaEnabled := sr.Spec.Autoscaling.Enabled != nil && *sr.Spec.Autoscaling.Enabled
	if err := r.setDeploymentStrategyForClaims(ctx, deployment); err != nil {
		return err
	}
	updateModelStorageCondition(sr, deployment, hpaEnabled)
	if err := r.annotateDeploymentConfig(ctx, sr, deployment); err != nil {
		return err
	}
	if err := controllerutil.SetControllerReference(sr, deployment, r.Scheme); err != nil {
		return err
	}

	// The pod annotations the Operator sets: spec.podAnnotations and the
	// configuration checksum.
	podAnnotations := deployment.Spec.Template.Annotations

	found := &appsv1.Deployment{}
	err := r.Get(ctx, types.NamespacedName{Name: deployment.Name, Namespace: deployment.Namespace}, found)
	if err != nil && errors.IsNotFound(err) {
		deployment.Annotations = recordManagedAnnotations(nil, managedPodAnnotationsAnnotation, podAnnotations)
		return r.Create(ctx, deployment)
	} else if err != nil {
		return err
	}

	// The HPA owns Deployment replicas while autoscaling is enabled. Keep the
	// current value in the desired spec so ordinary reconciles do not undo its
	// scaling decisions.
	if hpaEnabled {
		deployment.Spec.Replicas = found.Spec.Replicas
	}
	// Other actors annotate the pod template too: kubectl rollout restart
	// records the restart time there. Keep their keys in the desired spec so
	// ordinary reconciles do not undo the restart.
	keepOtherPodAnnotations(deployment, found, podAnnotations)
	annotations := recordManagedAnnotations(found.Annotations, managedPodAnnotationsAnnotation, podAnnotations)

	if !reflect.DeepEqual(found.Spec, deployment.Spec) || !maps.Equal(found.Annotations, annotations) {
		return retry.RetryOnConflict(retry.DefaultRetry, func() error {
			if err := r.Get(ctx, types.NamespacedName{Name: deployment.Name, Namespace: deployment.Namespace}, found); err != nil {
				return err
			}
			if hpaEnabled {
				// Re-read after conflicts so an HPA scale between attempts is kept.
				deployment.Spec.Replicas = found.Spec.Replicas
			}
			// Likewise for a pod annotation another actor wrote between attempts.
			keepOtherPodAnnotations(deployment, found, podAnnotations)
			found.Spec = deployment.Spec
			found.Annotations = recordManagedAnnotations(found.Annotations, managedPodAnnotationsAnnotation, podAnnotations)
			return r.Update(ctx, found)
		})
	}

	return nil
}

func (r *SemanticRouterReconciler) setDeploymentStrategyForClaims(ctx context.Context, deployment *appsv1.Deployment) error {
	for _, volume := range deployment.Spec.Template.Spec.Volumes {
		if volume.PersistentVolumeClaim == nil {
			continue
		}
		key := types.NamespacedName{Namespace: deployment.Namespace, Name: volume.PersistentVolumeClaim.ClaimName}
		var claim corev1.PersistentVolumeClaim
		if err := r.Get(ctx, key, &claim); err != nil {
			if errors.IsNotFound(err) {
				// A referenced claim may be provisioned after the Deployment.
				continue
			}
			return fmt.Errorf("read PVC %s for Deployment strategy: %w", key, err)
		}
		if slices.Contains(claim.Spec.AccessModes, corev1.ReadWriteOncePod) {
			// The old Pod must release this claim before the replacement starts.
			deployment.Spec.Strategy = appsv1.DeploymentStrategy{Type: appsv1.RecreateDeploymentStrategyType}
			break
		}
	}
	return nil
}

func updateModelStorageCondition(sr *vllmv1alpha1.SemanticRouter, deployment *appsv1.Deployment, hpaEnabled bool) {
	// The strategy above is Recreate when the Deployment mounts a ReadWriteOncePod claim.
	exceedsClaimLimit := ptr.Deref(deployment.Spec.Replicas, DefaultReplicas) > 1 ||
		(hpaEnabled && ptr.Deref(sr.Spec.Autoscaling.MaxReplicas, DefaultHPAMaxReplicas) > 1)
	if deployment.Spec.Strategy.Type != appsv1.RecreateDeploymentStrategyType || !exceedsClaimLimit {
		meta.RemoveStatusCondition(&sr.Status.Conditions, typeModelStorageConflict)
		return
	}
	meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
		ObservedGeneration: sr.Generation,
		Type:               typeModelStorageConflict,
		Status:             metav1.ConditionTrue,
		Reason:             "ReadWriteOncePodReplicaLimit",
		Message:            "A ReadWriteOncePod model claim can be mounted by only one Pod. Limit replicas and the HPA maximum to one, or use shared model storage.",
	})
}

// keepOtherPodAnnotations sets the desired Deployment's pod annotations to the
// found Deployment's, with the Operator's own keys brought to podAnnotations.
func keepOtherPodAnnotations(desired, found *appsv1.Deployment, podAnnotations map[string]string) {
	desired.Spec.Template.Annotations = mergeManagedAnnotations(
		found.Spec.Template.Annotations, podAnnotations, found.Annotations[managedPodAnnotationsAnnotation])
}

// retiredEnvoyConfigSuffix names the ConfigMap that the Envoy sidecar of
// Operator releases before standalone mode read.
const retiredEnvoyConfigSuffix = "-envoy-config"

// deleteRetiredEnvoyConfig removes that ConfigMap once every Pod of the
// Deployment runs the current template, which no longer mounts it.
func (r *SemanticRouterReconciler) deleteRetiredEnvoyConfig(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	deployment := &appsv1.Deployment{}
	if err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, deployment); err != nil {
		return client.IgnoreNotFound(err)
	}
	if deployment.Status.ObservedGeneration < deployment.Generation ||
		deployment.Status.UpdatedReplicas != deployment.Status.Replicas {
		return nil
	}
	cm := &corev1.ConfigMap{}
	err := r.Get(ctx, types.NamespacedName{Name: sr.Name + retiredEnvoyConfigSuffix, Namespace: sr.Namespace}, cm)
	if err != nil {
		return client.IgnoreNotFound(err)
	}
	if !metav1.IsControlledBy(cm, sr) {
		return nil
	}
	return client.IgnoreNotFound(r.Delete(ctx, cm))
}

func (r *SemanticRouterReconciler) reconcileService(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	svc := r.generateService(sr, gatewayMode)
	if err := controllerutil.SetControllerReference(sr, svc, r.Scheme); err != nil {
		return err
	}

	found := &corev1.Service{}
	err := r.Get(ctx, types.NamespacedName{Name: svc.Name, Namespace: svc.Namespace}, found)
	if err != nil && errors.IsNotFound(err) {
		return r.Create(ctx, svc)
	} else if err != nil {
		return err
	}

	// Preserve the identity of the inference Service port across the
	// migration to standalone mode (issues #7478, #7479 and #7483): renaming
	// the port from "envoy-http" to "http-8801" or switching its targetPort
	// to a named port reallocates NodePorts, breaks Ingress rules that pin
	// the old port name, and drops still-ready legacy Pods from the
	// Service endpoints.
	for i := range svc.Spec.Ports {
		if svc.Spec.Ports[i].Name != DefaultListenerName {
			continue
		}
		for _, old := range found.Spec.Ports {
			if old.Port != DefaultListenerPort || old.Name == DefaultListenerName {
				continue
			}
			svc.Spec.Ports[i].Name = old.Name
			svc.Spec.Ports[i].TargetPort = old.TargetPort
			if old.NodePort != 0 {
				svc.Spec.Ports[i].NodePort = old.NodePort
			}
		}
	}

	if !reflect.DeepEqual(found.Spec.Ports, svc.Spec.Ports) ||
		found.Spec.Type != svc.Spec.Type ||
		!reflect.DeepEqual(found.Spec.Selector, svc.Spec.Selector) {
		return retry.RetryOnConflict(retry.DefaultRetry, func() error {
			if err := r.Get(ctx, types.NamespacedName{Name: svc.Name, Namespace: svc.Namespace}, found); err != nil {
				return err
			}
			svc.Spec.ClusterIP = found.Spec.ClusterIP
			found.Spec = svc.Spec
			return r.Update(ctx, found)
		})
	}

	return nil
}

// errForeignHPA signals that an HPA with the Router's name is managed by
// someone else. The caller requeues so the Router can create its own HPA as
// soon as the name is free; the foreign object is never modified or deleted.
var errForeignHPA = stderrors.New("HPA name is occupied by an externally managed object")

func (r *SemanticRouterReconciler) reconcileHPA(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	if sr.Spec.Autoscaling.Enabled == nil || !*sr.Spec.Autoscaling.Enabled {
		hpa := &autoscalingv2.HorizontalPodAutoscaler{}
		err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, hpa)
		if err == nil {
			if !metav1.IsControlledBy(hpa, sr) {
				return nil
			}
			// The read above may come from a stale cache. Delete only if the
			// HPA is still the exact object we checked; if it was replaced by
			// another HPA with the same name, the API server returns a
			// Conflict and the next reconcile re-reads it.
			return r.Delete(ctx, hpa, client.Preconditions{
				UID:             &hpa.UID,
				ResourceVersion: &hpa.ResourceVersion,
			})
		}
		return nil
	}

	hpa := r.generateHPA(sr)
	if err := controllerutil.SetControllerReference(sr, hpa, r.Scheme); err != nil {
		return err
	}

	found := &autoscalingv2.HorizontalPodAutoscaler{}
	err := r.Get(ctx, types.NamespacedName{Name: hpa.Name, Namespace: hpa.Namespace}, found)
	if err != nil && errors.IsNotFound(err) {
		return r.Create(ctx, hpa)
	} else if err != nil {
		return err
	}

	// An HPA with this name may be managed by someone else. The disabled
	// branch already leaves foreign HPAs alone; do the same here so enabling
	// autoscaling cannot repoint an externally managed HPA at our Deployment
	// (issue #7889).
	if !metav1.IsControlledBy(found, sr) {
		// Do not touch the foreign object, but ask the caller to retry: the
		// Owns() watch only enqueues HPAs we control, so a late deletion of
		// this name would otherwise leave autoscaling off indefinitely.
		return errForeignHPA
	}

	if !reflect.DeepEqual(found.Spec, hpa.Spec) {
		return retry.RetryOnConflict(retry.DefaultRetry, func() error {
			if err := r.Get(ctx, types.NamespacedName{Name: hpa.Name, Namespace: hpa.Namespace}, found); err != nil {
				return err
			}
			// The object may have been replaced between the Get above and this
			// fresh read. Check ownership again before replacing its spec.
			if !metav1.IsControlledBy(found, sr) {
				return errForeignHPA
			}
			found.Spec = hpa.Spec
			return r.Update(ctx, found)
		})
	}

	return nil
}

func (r *SemanticRouterReconciler) reconcileIngress(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	if sr.Spec.Ingress.Enabled == nil || !*sr.Spec.Ingress.Enabled {
		ing := &networkingv1.Ingress{}
		err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, ing)
		if err != nil || !metav1.IsControlledBy(ing, sr) {
			return nil
		}
		// If the cached Ingress was replaced or changed, the API server returns
		// a conflict and the next reconcile checks ownership again.
		return client.IgnoreNotFound(r.Delete(ctx, ing, client.Preconditions{
			UID:             &ing.UID,
			ResourceVersion: &ing.ResourceVersion,
		}))
	}

	ing := r.generateIngress(sr, gatewayMode)
	if err := controllerutil.SetControllerReference(sr, ing, r.Scheme); err != nil {
		return err
	}

	// The annotations the Operator sets: spec.ingress.annotations.
	desired := ing.Annotations

	found := &networkingv1.Ingress{}
	err := r.Get(ctx, types.NamespacedName{Name: ing.Name, Namespace: ing.Namespace}, found)
	if err != nil && errors.IsNotFound(err) {
		ing.Annotations = managedObjectAnnotations(nil, desired)
		return r.Create(ctx, ing)
	} else if err != nil {
		return err
	}

	// An Ingress controller reads its settings from the annotations, so a
	// change to spec.ingress.annotations has to reach an Ingress that exists.
	if !reflect.DeepEqual(found.Spec, ing.Spec) ||
		!maps.Equal(found.Annotations, managedObjectAnnotations(found.Annotations, desired)) {
		return retry.RetryOnConflict(retry.DefaultRetry, func() error {
			if err := r.Get(ctx, types.NamespacedName{Name: ing.Name, Namespace: ing.Namespace}, found); err != nil {
				return err
			}
			found.Spec = ing.Spec
			// Merge into the Ingress just read, so that an annotation another
			// actor wrote between attempts is kept.
			found.Annotations = managedObjectAnnotations(found.Annotations, desired)
			return r.Update(ctx, found)
		})
	}

	return nil
}

func (r *SemanticRouterReconciler) updateStatus(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, baseSR *vllmv1alpha1.SemanticRouter) error {
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		sr.Status.ObservedGeneration = sr.Generation

		deployment := &appsv1.Deployment{}
		err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, deployment)
		if err != nil {
			if errors.IsNotFound(err) {
				sr.Status.Replicas = 0
				sr.Status.ReadyReplicas = 0
				sr.Status.Phase = "Pending"
				meta.RemoveStatusCondition(&sr.Status.Conditions, typeProgressingSemanticRouter)
				meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
					ObservedGeneration: sr.Generation,
					Type:               typeAvailableSemanticRouter,
					Status:             metav1.ConditionFalse,
					Reason:             "DeploymentNotFound",
					Message:            "Deployment has not been created yet",
				})
				return r.Status().Patch(ctx, sr, client.MergeFrom(baseSR))
			}
			return err
		}

		sr.Status.Replicas = deployment.Status.Replicas
		sr.Status.ReadyReplicas = deployment.Status.ReadyReplicas

		if deployment.Status.ReadyReplicas == 0 {
			sr.Status.Phase = "Pending"
			meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
				ObservedGeneration: sr.Generation,
				Type:               typeAvailableSemanticRouter,
				Status:             metav1.ConditionFalse,
				Reason:             "Pending",
				Message:            "No replicas are ready",
			})
			meta.RemoveStatusCondition(&sr.Status.Conditions, typeProgressingSemanticRouter)
		} else if deployment.Status.ReadyReplicas < deployment.Status.Replicas {
			sr.Status.Phase = "Progressing"
			meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
				ObservedGeneration: sr.Generation,
				Type:               typeProgressingSemanticRouter,
				Status:             metav1.ConditionTrue,
				Reason:             "Progressing",
				Message:            fmt.Sprintf("%d/%d replicas ready", deployment.Status.ReadyReplicas, deployment.Status.Replicas),
			})
			meta.SetStatusCondition(&sr.Status.Conditions, availableCondition(deployment, sr.Generation))
		} else {
			// Every remaining Pod is ready, but there may be fewer of them
			// than spec.replicas asks for (for example 3 desired, 1 left), so
			// Available is still checked against the minimum.
			meta.SetStatusCondition(&sr.Status.Conditions, availableCondition(deployment, sr.Generation))
			// Ready replicas can all belong to the previous revision, for
			// example when a quota blocks the new Pod. Availability stays
			// true, but the current generation has not rolled out yet.
			if rollout := deploymentRolloutState(deployment); rollout != nil {
				sr.Status.Phase = "Progressing"
				meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
					ObservedGeneration: sr.Generation,
					Type:               typeProgressingSemanticRouter,
					Status:             rollout.status,
					Reason:             rollout.reason,
					Message:            rollout.message,
				})
			} else {
				sr.Status.Phase = "Running"
				meta.RemoveStatusCondition(&sr.Status.Conditions, typeProgressingSemanticRouter)
			}
		}

		return r.Status().Patch(ctx, sr, client.MergeFrom(baseSR))
	})
}

// deploymentRollout describes a Deployment whose current revision has not
// finished rolling out.
type deploymentRollout struct {
	status  metav1.ConditionStatus
	reason  string
	message string
}

// deploymentRolloutState applies the checks of kubectl rollout status to the
// Deployment and returns nil once its current revision has fully rolled out.
func deploymentRolloutState(deployment *appsv1.Deployment) *deploymentRollout {
	if deployment.Generation > deployment.Status.ObservedGeneration {
		return &deploymentRollout{
			status:  metav1.ConditionTrue,
			reason:  "RolloutInProgress",
			message: "Waiting for the Deployment controller to observe the latest spec",
		}
	}
	for _, c := range deployment.Status.Conditions {
		if c.Type == appsv1.DeploymentProgressing && c.Reason == "ProgressDeadlineExceeded" {
			return &deploymentRollout{
				status:  metav1.ConditionFalse,
				reason:  "ProgressDeadlineExceeded",
				message: c.Message,
			}
		}
	}
	status := deployment.Status
	if deployment.Spec.Replicas != nil && status.UpdatedReplicas < *deployment.Spec.Replicas {
		return &deploymentRollout{
			status:  metav1.ConditionTrue,
			reason:  "RolloutInProgress",
			message: fmt.Sprintf("%d out of %d new replicas have been updated", status.UpdatedReplicas, *deployment.Spec.Replicas),
		}
	}
	if status.Replicas > status.UpdatedReplicas {
		return &deploymentRollout{
			status:  metav1.ConditionTrue,
			reason:  "RolloutInProgress",
			message: fmt.Sprintf("%d old replicas are pending termination", status.Replicas-status.UpdatedReplicas),
		}
	}
	if status.AvailableReplicas < status.UpdatedReplicas {
		return &deploymentRollout{
			status:  metav1.ConditionTrue,
			reason:  "RolloutInProgress",
			message: fmt.Sprintf("%d of %d updated replicas are available", status.AvailableReplicas, status.UpdatedReplicas),
		}
	}
	return nil
}

// availableCondition reports Available for a Deployment with at least one ready
// Pod, whether or not every Pod that exists is ready. It follows the Deployment
// controller's own availability rule: the router stays Available as long as
// ready replicas cover spec.replicas minus the rolling update's maxUnavailable.
// The count is taken against spec.replicas, not status.replicas, so a Deployment
// that lost Pods (3 desired, 1 left and ready) is not Available, while surge
// Pods created during a rollout raise status.replicas only and do not flip the
// condition.
func availableCondition(deployment *appsv1.Deployment, generation int64) metav1.Condition {
	desired := int32(1)
	if deployment.Spec.Replicas != nil {
		desired = *deployment.Spec.Replicas
	}
	ready := deployment.Status.ReadyReplicas
	minimum := int(desired) - deploymentMaxUnavailable(deployment, desired)

	condition := metav1.Condition{ObservedGeneration: generation, Type: typeAvailableSemanticRouter}
	switch {
	case ready >= desired:
		condition.Status = metav1.ConditionTrue
		condition.Reason = "AllReplicasReady"
		condition.Message = "All replicas are ready"
	case int(ready) >= minimum:
		condition.Status = metav1.ConditionTrue
		condition.Reason = "MinimumReplicasAvailable"
		condition.Message = fmt.Sprintf("%d/%d replicas ready, minimum %d", ready, desired, minimum)
	default:
		condition.Status = metav1.ConditionFalse
		condition.Reason = "MinimumReplicasUnavailable"
		condition.Message = fmt.Sprintf("%d/%d replicas ready, minimum %d", ready, desired, minimum)
	}
	return condition
}

// deploymentMaxUnavailable resolves maxUnavailable the way the Deployment
// controller does: rounded down, zero for Recreate, and the API defaults
// (RollingUpdate, 25%) when the strategy is left unset. maxSurge uses the
// same defaults and is rounded up. If both resolve to 0, unavailable is
// set to 1, matching ResolveFenceposts.
func deploymentMaxUnavailable(deployment *appsv1.Deployment, desired int32) int {
	if desired <= 0 || deployment.Spec.Strategy.Type == appsv1.RecreateDeploymentStrategyType {
		return 0
	}
	maxUnavailable := intstr.FromString("25%")
	maxSurge := intstr.FromString("25%")
	if rolling := deployment.Spec.Strategy.RollingUpdate; rolling != nil {
		if rolling.MaxUnavailable != nil {
			maxUnavailable = *rolling.MaxUnavailable
		}
		if rolling.MaxSurge != nil {
			maxSurge = *rolling.MaxSurge
		}
	}
	unavailable, err := intstr.GetScaledValueFromIntOrPercent(&maxUnavailable, int(desired), false)
	if err != nil || unavailable < 0 {
		return 0
	}
	surge, err := intstr.GetScaledValueFromIntOrPercent(&maxSurge, int(desired), true)
	if err != nil || surge < 0 {
		surge = 0
	}
	if unavailable == 0 && surge == 0 {
		unavailable = 1
	}
	return min(unavailable, int(desired))
}

func (r *SemanticRouterReconciler) finalizeSemanticRouter(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	logger := log.FromContext(ctx)
	logger.Info("Finalizing SemanticRouter", "name", sr.Name, "namespace", sr.Namespace)

	if err := r.deleteOwnedPVCIfPresent(ctx, sr); err != nil {
		return err
	}

	logger.Info("Successfully finalized SemanticRouter")
	return nil
}

func (r *SemanticRouterReconciler) deleteOwnedPVCIfPresent(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	if sr.Spec.Persistence.Enabled == nil || !*sr.Spec.Persistence.Enabled {
		return nil
	}
	if sr.Spec.Persistence.ExistingClaim != "" {
		return nil
	}

	logger := log.FromContext(ctx)
	pvcName := sr.Name + "-models"
	pvc := &corev1.PersistentVolumeClaim{}
	err := r.Get(ctx, types.NamespacedName{Name: pvcName, Namespace: sr.Namespace}, pvc)
	if errors.IsNotFound(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if !metav1.IsControlledBy(pvc, sr) {
		return nil
	}

	logger.Info("Deleting PVC", "name", pvcName)
	// The cached claim may have changed or been replaced since the ownership check.
	if err := client.IgnoreNotFound(r.Delete(ctx, pvc, client.Preconditions{
		UID:             &pvc.UID,
		ResourceVersion: &pvc.ResourceVersion,
	})); err != nil {
		logger.Error(err, "Failed to delete PVC", "name", pvcName)
		return err
	}
	return nil
}
