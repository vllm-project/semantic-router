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
	"strconv"
	"strings"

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

func (r *SemanticRouterReconciler) cleanupRetiredServiceAccounts(
	ctx context.Context,
	sr *vllmv1alpha1.SemanticRouter,
) (bool, error) {
	reader := r.reader()

	// Find ServiceAccounts controlled by this SemanticRouter.
	serviceAccounts := &corev1.ServiceAccountList{}
	if err := reader.List(
		ctx,
		serviceAccounts,
		client.InNamespace(sr.Namespace),
	); err != nil {
		return false, fmt.Errorf(
			"list ServiceAccounts in namespace %q: %w",
			sr.Namespace,
			err,
		)
	}

	desiredName := serviceAccountName(sr)

	var retired []corev1.ServiceAccount

	for i := range serviceAccounts.Items {
		sa := &serviceAccounts.Items[i]

		// Never delete the namespace default account or the desired account.
		if sa.Name == "default" || sa.Name == desiredName {
			continue
		}

		// Ownership must match the current SemanticRouter UID.
		if !metav1.IsControlledBy(sa, sr) {
			continue
		}

		retired = append(retired, *sa.DeepCopy())
	}

	// Nothing to clean up. Do not schedule another reconciliation.
	if len(retired) == 0 {
		return false, nil
	}

	// Read the actual Deployment, bypassing the controller cache.
	deployment := &appsv1.Deployment{}
	key := types.NamespacedName{
		Name:      sr.Name,
		Namespace: sr.Namespace,
	}

	if err := reader.Get(ctx, key, deployment); err != nil {
		if errors.IsNotFound(err) {
			// We cannot establish rollout or reference safety yet.
			return true, nil
		}

		return false, fmt.Errorf(
			"get Router Deployment for ServiceAccount cleanup: %w",
			err,
		)
	}

	if !metav1.IsControlledBy(deployment, sr) {
		// Fail closed if the Deployment is not controlled by this Router.
		return true, nil
	}

	// Rollout completion is necessary, but not sufficient.
	if deploymentRolloutState(deployment) != nil {
		return true, nil
	}

	referenced := make(map[string]struct{})

	addReference := func(name string) {
		if name != "" {
			referenced[name] = struct{}{}
		}
	}

	// Protect ServiceAccounts declared by every SemanticRouter in the namespace.
	// This includes Routers using externally managed accounts (create: false).
	semanticRouters := &vllmv1alpha1.SemanticRouterList{}
	if err := reader.List(
		ctx,
		semanticRouters,
		client.InNamespace(sr.Namespace),
	); err != nil {
		return false, fmt.Errorf(
			"list SemanticRouters for ServiceAccount cleanup in namespace %q: %w",
			sr.Namespace,
			err,
		)
	}

	for i := range semanticRouters.Items {
		addReference(serviceAccountName(&semanticRouters.Items[i]))
	}

	// Protect every Deployment Pod template in the namespace.
	// Do not restrict this to Deployments owned by the current Router.
	deployments := &appsv1.DeploymentList{}
	if err := reader.List(
		ctx,
		deployments,
		client.InNamespace(sr.Namespace),
	); err != nil {
		return false, fmt.Errorf(
			"list Deployments for ServiceAccount cleanup in namespace %q: %w",
			sr.Namespace,
			err,
		)
	}

	for i := range deployments.Items {
		addReference(
			deployments.Items[i].Spec.Template.Spec.ServiceAccountName,
		)
	}

	// Protect every retained ReplicaSet template in the namespace,
	// including zero-replica ReplicaSets that may be used for rollback.
	replicaSets := &appsv1.ReplicaSetList{}
	if err := reader.List(
		ctx,
		replicaSets,
		client.InNamespace(sr.Namespace),
	); err != nil {
		return false, fmt.Errorf(
			"list ReplicaSets for ServiceAccount cleanup in namespace %q: %w",
			sr.Namespace,
			err,
		)
	}

	for i := range replicaSets.Items {
		addReference(
			replicaSets.Items[i].Spec.Template.Spec.ServiceAccountName,
		)
	}

	// Explicitly protect the current Router's actual Deployment template.
	addReference(deployment.Spec.Template.Spec.ServiceAccountName)

	pending := false

	for i := range retired {
		candidate := &retired[i]

		if _, inUse := referenced[candidate.Name]; inUse {
			pending = true
			continue
		}

		// Inspect every Pod in the namespace immediately before deletion.
		// List includes terminating Pods; do not filter by Pod phase or
		// deletionTimestamp.
		pods := &corev1.PodList{}
		if err := reader.List(
			ctx,
			pods,
			client.InNamespace(sr.Namespace),
		); err != nil {
			return false, fmt.Errorf(
				"list Pods before deleting ServiceAccount %q: %w",
				candidate.Name,
				err,
			)
		}

		podReferenceFound := false

		for j := range pods.Items {
			if pods.Items[j].Spec.ServiceAccountName == candidate.Name {
				podReferenceFound = true
				break
			}
		}

		if podReferenceFound {
			pending = true
			continue
		}
		// Re-read the SemanticRouter immediately before deletion. The object
		// passed to reconciliation may be stale.
		liveSR := &vllmv1alpha1.SemanticRouter{}
		if err := reader.Get(ctx, client.ObjectKeyFromObject(sr), liveSR); err != nil {
			if errors.IsNotFound(err) {
				pending = true
				continue
			}

			return false, fmt.Errorf(
				"re-read SemanticRouter before deleting ServiceAccount %q: %w",
				candidate.Name,
				err,
			)
		}

		// Do not perform cleanup using an outdated reconciliation object
		// or a different SemanticRouter instance with the same name.
		if liveSR.UID != sr.UID || liveSR.Generation != sr.Generation {
			pending = true
			continue
		}

		// Protect the account if it is now the live desired account.
		if candidate.Name == serviceAccountName(liveSR) {
			pending = true
			continue
		}
		// Re-read the account immediately before deletion. Its ownership
		// might have changed since the initial namespace-wide list.
		current := &corev1.ServiceAccount{}

		if err := reader.Get(
			ctx,
			client.ObjectKeyFromObject(candidate),
			current,
		); err != nil {
			if errors.IsNotFound(err) {
				continue
			}

			return false, fmt.Errorf(
				"get retired ServiceAccount %q before deletion: %w",
				candidate.Name,
				err,
			)
		}

		if current.Name == "default" ||
			current.Name == desiredName ||
			!metav1.IsControlledBy(current, sr) {
			continue
		}

		// Protect against stale-object deletion and same-name replacement.
		if err := client.IgnoreNotFound(r.Delete(
			ctx,
			current,
			client.Preconditions{
				UID:             &current.UID,
				ResourceVersion: &current.ResourceVersion,
			},
		)); err != nil {
			return false, fmt.Errorf(
				"delete retired ServiceAccount %q: %w",
				current.Name,
				err,
			)
		}
	}

	return pending, nil
}

func (r *SemanticRouterReconciler) reconcilePVC(ctx context.Context, sr *vllmv1alpha1.SemanticRouter) error {
	if sr.Spec.Persistence.Enabled == nil || !*sr.Spec.Persistence.Enabled {
		return nil
	}

	if sr.Spec.Persistence.ExistingClaim != "" {
		return nil
	}

	validatedStorageClass, err := validateStorageClass(ctx, r.Client, sr.Spec.Persistence.StorageClassName)
	if err != nil {
		return fmt.Errorf("StorageClass validation failed: %w", err)
	}

	sr.Spec.Persistence.StorageClassName = validatedStorageClass

	pvc, err := r.generatePVC(sr)
	if err != nil {
		return fmt.Errorf("failed to generate PVC: %w", err)
	}
	if err = controllerutil.SetControllerReference(sr, pvc, r.Scheme); err != nil {
		return err
	}

	found := &corev1.PersistentVolumeClaim{}
	err = r.Get(ctx, types.NamespacedName{Name: pvc.Name, Namespace: pvc.Namespace}, found)
	if err != nil && errors.IsNotFound(err) {
		return r.Create(ctx, pvc)
	}

	return err
}

// legacyRouterArgs reports whether the running Router container was started by
// an Operator release that predates the -gateway flag. That release never
// passed any -gateway argument (issue #7485), whereas a current image in
// gateway-integration mode runs with -gateway=extproc. So "no -gateway= at all"
// distinguishes an old image from a legitimate mode switch: removing an
// existingRef from a current image must switch to standalone args and probes.
func legacyRouterArgs(args []string) bool {
	for _, arg := range args {
		if strings.HasPrefix(arg, "-gateway=") || strings.HasPrefix(arg, "--gateway=") {
			return false
		}
	}
	return true
}

// isLegacyPodTemplate reports whether the template runs a pre-standalone
// Router image pinned by spec.image. Such an image cannot accept the new Pod
// template: it has no -gateway flag and no HTTP listener on 8801.
func isLegacyPodTemplate(template *corev1.PodTemplateSpec, image string) bool {
	if template == nil || len(template.Spec.Containers) == 0 {
		return false
	}
	if template.Spec.Containers[0].Image != image {
		return false // image changed together with the mode: assume compatible
	}
	return podTemplateUsesLegacyArgs(template)
}

// podTemplateUsesLegacyArgs reports whether the Router container was started by
// an Operator release that predates the -gateway flag.
func podTemplateUsesLegacyArgs(template *corev1.PodTemplateSpec) bool {
	if template == nil || len(template.Spec.Containers) == 0 {
		return false
	}
	return legacyRouterArgs(template.Spec.Containers[0].Args)
}

// podTemplateUsesOtherGateway reports whether the Router container runs with a
// -gateway=<other> flag. Only a current image understands -gateway at all, so
// such a template records a deliberate mode switch rather than an old Operator.
func podTemplateUsesOtherGateway(template *corev1.PodTemplateSpec, mode string) bool {
	if template == nil || len(template.Spec.Containers) == 0 {
		return false
	}
	for _, arg := range template.Spec.Containers[0].Args {
		for _, prefix := range []string{"-gateway=", "--gateway="} {
			if strings.HasPrefix(arg, prefix) && strings.TrimPrefix(arg, prefix) != mode {
				return true
			}
		}
	}
	return false
}

// deploymentReplicaSets lists the ReplicaSets that belong to the Deployment.
func (r *SemanticRouterReconciler) deploymentReplicaSets(
	ctx context.Context,
	deployment *appsv1.Deployment,
) ([]appsv1.ReplicaSet, error) {
	return listDeploymentReplicaSets(ctx, r.Client, deployment)
}

func listDeploymentReplicaSets(
	ctx context.Context,
	reader client.Reader,
	deployment *appsv1.Deployment,
) ([]appsv1.ReplicaSet, error) {
	replicaSets := &appsv1.ReplicaSetList{}

	listOptions := []client.ListOption{
		client.InNamespace(deployment.Namespace),
	}

	if deployment.Spec.Selector != nil &&
		len(deployment.Spec.Selector.MatchLabels) > 0 {
		listOptions = append(
			listOptions,
			client.MatchingLabels(deployment.Spec.Selector.MatchLabels),
		)
	}

	if err := reader.List(ctx, replicaSets, listOptions...); err != nil {
		return nil, fmt.Errorf(
			"list ReplicaSets for the Router Deployment: %w",
			err,
		)
	}

	var owned []appsv1.ReplicaSet

	for i := range replicaSets.Items {
		if metav1.IsControlledBy(&replicaSets.Items[i], deployment) {
			owned = append(owned, replicaSets.Items[i])
		}
	}

	return owned, nil
}

// readyLegacyReplicaSets lists the Deployment's owned ReplicaSets that still
// have ready Pods running the pre-standalone Router args.
func (r *SemanticRouterReconciler) readyLegacyReplicaSets(ctx context.Context, deployment *appsv1.Deployment) ([]appsv1.ReplicaSet, error) {
	owned, err := r.deploymentReplicaSets(ctx, deployment)
	if err != nil {
		return nil, err
	}

	var ready []appsv1.ReplicaSet
	for i := range owned {
		if owned[i].Status.ReadyReplicas == 0 || !podTemplateUsesLegacyArgs(&owned[i].Spec.Template) {
			continue
		}
		ready = append(ready, owned[i])
	}
	return ready, nil
}

// hasReadyGatewayReplicaSet reports whether an owned ReplicaSet running a
// -gateway=<other> template on the pinned image still has ready Pods. A pinned
// legacy image cannot start that template, so the failed rollout leaves no
// ready Pod and must not count as a deliberate mode switch. A ready Pod from a
// previous image proves nothing about the pinned one, so it does not count
// either.
func (r *SemanticRouterReconciler) hasReadyGatewayReplicaSet(ctx context.Context, deployment *appsv1.Deployment, mode, image string) (bool, error) {
	owned, err := r.deploymentReplicaSets(ctx, deployment)
	if err != nil {
		return false, err
	}
	for i := range owned {
		template := &owned[i].Spec.Template
		if owned[i].Status.ReadyReplicas == 0 ||
			len(template.Spec.Containers) == 0 ||
			template.Spec.Containers[0].Image != image {
			continue
		}
		if podTemplateUsesOtherGateway(template, mode) {
			return true, nil
		}
	}
	return false, nil
}

// legacyPodTemplate returns the Pod template to keep for a pinned legacy image,
// or nil when the desired template should be applied. It keeps the whole
// running Pod spec — not just the args — because the old Pod also carried the
// Envoy sidecar and gRPC/TCP probes; applying standalone HTTP probes on 8801 to
// a legacy image would keep the rollout stalled even with the old args (issue
// #7485). Only the identity fields the reconciler manages (replicas and pod
// annotations) are applied afterwards.
//
// When an earlier Operator release already overwrote the Deployment with the
// incompatible standalone template, the ready legacy Pods still belong to the
// previous ReplicaSet. Its template is the one those Pods are running, so keep
// it until the image is updated instead of replacing the Pods with a template
// that cannot start.
func (r *SemanticRouterReconciler) legacyPodTemplate(ctx context.Context, found *appsv1.Deployment, sr *vllmv1alpha1.SemanticRouter, gatewayMode string, standaloneRequested bool) (*corev1.PodTemplateSpec, error) {
	if gatewayMode != GatewayModeStandalone || sr.Spec.Image.Repository == "" {
		return nil, nil
	}
	image := semanticRouterImage(sr)
	if isLegacyPodTemplate(&found.Spec.Template, image) {
		return &found.Spec.Template, nil
	}
	// A confirmed deliberate switch has no failed upgrade to recover from.
	// Keep the new template even while the previous Pods are still ready.
	if standaloneRequested {
		return nil, nil
	}

	readyLegacy, err := r.readyLegacyReplicaSets(ctx, found)
	if err != nil {
		return nil, err
	}

	// Pick the ReplicaSet with the most ready Pods so the kept template matches
	// what the Service currently routes to. A ready legacy Pod of the requested
	// image is the fallback even when the Deployment template still runs a
	// newer image: after spec.image is rolled back, the first reconcile must
	// restore that Pod spec instead of starting a rollout that cannot become
	// ready.
	var best *appsv1.ReplicaSet
	for i := range readyLegacy {
		rs := &readyLegacy[i]
		if !isLegacyPodTemplate(&rs.Spec.Template, image) {
			continue
		}
		if best == nil || rs.Status.ReadyReplicas > best.Status.ReadyReplicas {
			best = rs
		}
	}
	if best != nil {
		return &best.Spec.Template, nil
	}

	// No ready legacy Pod of the requested image is left. Apply the desired
	// template: an image change that arrives with the mode switch is
	// deliberate, and a stale legacy ReplicaSet from another image must not be
	// restored.
	return nil, nil
}

func (r *SemanticRouterReconciler) reconcileDeployment(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) error {
	// Refuse a port the Router could not serve before touching the
	// Deployment, so the running Pods keep serving until the spec is fixed.
	// A spec change triggers the next reconcile, so there is nothing to retry.
	portErr := validateRouterPorts(sr, gatewayMode)
	updateRouterPortCondition(sr, portErr)
	if portErr != nil {
		// The refusal is what the status reports until the spec is fixed.
		updateExtProcPortDeferredCondition(sr, 0, nil)
		log.FromContext(ctx).Info("Not updating the Deployment", "reason", portErr.Error())
		return nil
	}
	// While Pods that serve another port than they declare run, new Pods
	// serve that port too, so one Service target reaches every ready Pod.
	// The port change applies once those Pods are replaced.
	spec := sr
	deferred, deferErr := r.deferredExtProcPort(ctx, sr, gatewayMode)
	if deferErr != nil {
		return deferErr
	}
	var keepErr error
	if deferred != 0 {
		spec, keepErr = deferExtProcPort(sr, gatewayMode, deferred)
	}
	updateExtProcPortDeferredCondition(sr, deferred, keepErr)
	if keepErr != nil {
		log.FromContext(ctx).Info("Not updating the Deployment until Pods that serve another ext_proc port are replaced",
			"port", deferred, "reason", keepErr.Error())
		return nil
	}
	deployment := r.generateDeployment(spec, gatewayMode)
	hpaEnabled := sr.Spec.Autoscaling.Enabled != nil && *sr.Spec.Autoscaling.Enabled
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
		if strategyErr := r.applyDeploymentStrategy(ctx, deployment, sr, hpaEnabled); strategyErr != nil {
			return strategyErr
		}
		deployment.Annotations = recordManagedAnnotations(nil, managedPodAnnotationsAnnotation, podAnnotations)
		return r.Create(ctx, deployment)
	} else if err != nil {
		return err
	}

	// Removing gateway.existingRef from a current image switches the Deployment
	// to standalone on purpose. Record it before the template changes, so the
	// next reconcile does not restore the ready legacy ReplicaSet. The marker
	// names the image that made the switch: after spec.image changes, even back
	// to a legacy image, it no longer suppresses the fallback. A template in
	// integration mode only proves the switch when its Pods became ready on that
	// image: a pinned legacy image cannot start it, and that failed rollout must
	// still fall back to the ready legacy ReplicaSet.
	image := semanticRouterImage(sr)
	standaloneRequested := gatewayMode == GatewayModeStandalone &&
		found.Annotations[standaloneRequestedAnnotation] == image
	if gatewayMode == GatewayModeStandalone &&
		podTemplateUsesOtherGateway(&found.Spec.Template, GatewayModeStandalone) {
		readyGateway, readyErr := r.hasReadyGatewayReplicaSet(ctx, found, GatewayModeStandalone, image)
		if readyErr != nil {
			return readyErr
		}
		if readyGateway {
			standaloneRequested = true
		}
	}

	// A pinned image that predates -gateway=standalone cannot run the new Pod
	// template. Keep the running Pod spec — args, the Envoy sidecar, and the
	// gRPC/TCP probes — so the Pod stays ready and the Service keeps its
	// inference endpoint until spec.image is updated.
	legacyTemplate, err := r.legacyPodTemplate(ctx, found, sr, gatewayMode, standaloneRequested)
	if err != nil {
		return err
	}
	if legacyTemplate != nil {
		deployment.Spec.Template.Spec = *legacyTemplate.Spec.DeepCopy()
		log.FromContext(ctx).Info(
			"Deferring standalone Pod template for a pinned legacy image; update spec.image to complete the migration",
			"image", semanticRouterImage(sr))
	}

	// Calculate the strategy from the final Pod template. A deferred legacy
	// template can still mount a ReadWriteOncePod claim even when the CR has
	// already disabled persistence, and without Recreate the replacement Pod
	// cannot attach the claim while the old Pod is still running.
	if strategyErr := r.applyDeploymentStrategy(ctx, deployment, sr, hpaEnabled); strategyErr != nil {
		return strategyErr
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
	annotations = recordStandaloneRequested(annotations, image, standaloneRequested)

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
			found.Annotations = recordStandaloneRequested(
				recordManagedAnnotations(found.Annotations, managedPodAnnotationsAnnotation, podAnnotations),
				image,
				standaloneRequested,
			)
			return r.Update(ctx, found)
		})
	}

	return nil
}

// applyDeploymentStrategy derives the rollout strategy and the model-storage
// condition from the Deployment's final Pod template.
func (r *SemanticRouterReconciler) applyDeploymentStrategy(ctx context.Context, deployment *appsv1.Deployment, sr *vllmv1alpha1.SemanticRouter, hpaEnabled bool) error {
	deployment.Spec.Strategy = appsv1.DeploymentStrategy{}
	if err := r.setDeploymentStrategyForClaims(ctx, deployment); err != nil {
		return err
	}
	updateModelStorageCondition(sr, deployment, hpaEnabled)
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

// podTemplateExposesPort reports whether any container in the template declares
// the named container port. A Service targetPort that names a port no container
// exposes resolves to no endpoints.
func podTemplateExposesPort(template *corev1.PodTemplateSpec, name string) bool {
	for i := range template.Spec.Containers {
		for _, port := range template.Spec.Containers[i].Ports {
			if port.Name == name {
				return true
			}
		}
	}
	return false
}

// podTemplateReferencesConfigMap reports whether the Pod template still mounts
// or reads the named ConfigMap. A deferred legacy template keeps the Envoy
// sidecar and its ConfigMap volume, so the retired ConfigMap must stay until
// the template itself is replaced.
func podTemplateReferencesConfigMap(template *corev1.PodTemplateSpec, name string) bool {
	for i := range template.Spec.Volumes {
		volume := &template.Spec.Volumes[i]
		if ref := volume.ConfigMap; ref != nil && ref.Name == name {
			return true
		}
		if projected := volume.Projected; projected != nil {
			for j := range projected.Sources {
				if ref := projected.Sources[j].ConfigMap; ref != nil && ref.Name == name {
					return true
				}
			}
		}
	}
	containers := make([]corev1.Container, 0, len(template.Spec.InitContainers)+len(template.Spec.Containers))
	containers = append(containers, template.Spec.InitContainers...)
	containers = append(containers, template.Spec.Containers...)
	for i := range containers {
		for _, envFrom := range containers[i].EnvFrom {
			if envFrom.ConfigMapRef != nil && envFrom.ConfigMapRef.Name == name {
				return true
			}
		}
		for _, env := range containers[i].Env {
			if env.ValueFrom != nil && env.ValueFrom.ConfigMapKeyRef != nil &&
				env.ValueFrom.ConfigMapKeyRef.Name == name {
				return true
			}
		}
	}
	return false
}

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
	if podTemplateReferencesConfigMap(&deployment.Spec.Template, sr.Name+retiredEnvoyConfigSuffix) {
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
	if err != nil && !errors.IsNotFound(err) {
		return err
	}
	exists := err == nil
	if gatewayMode != GatewayModeStandalone {
		var current *corev1.Service
		if exists {
			current = found
		}
		if err := r.applyExtProcServiceTarget(ctx, sr, gatewayMode, svc, current); err != nil {
			return err
		}
	}
	if !exists {
		return r.Create(ctx, svc)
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
			if old.TargetPort != intstr.FromInt32(DefaultListenerPort) &&
				old.TargetPort != intstr.FromString(DefaultListenerName) {
				// An extproc Service port on 8801 targets the Router's "grpc"
				// container port by name, or the port legacy Pods serve by
				// number. Standalone Pods declare neither and listen on 8801,
				// so copying that target would leave the port without
				// endpoints once the old Pods are gone.
				svc.Spec.Ports[i].TargetPort = intstr.FromInt32(DefaultListenerPort)
			}
			if old.NodePort != 0 {
				svc.Spec.Ports[i].NodePort = old.NodePort
			}
		}
	}

	// An earlier Operator may already have written the standalone named port
	// into the Service before the Pod template was deferred back to a legacy
	// image. A named targetPort resolves only when a container declares it, and
	// a legacy Pod has no "http-8801" port, so it would silently drop out of the
	// Service endpoints. Target the numeric listener port the Envoy sidecar
	// still serves until the image update completes the migration.
	deployment := &appsv1.Deployment{}
	if err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, deployment); err == nil {
		keepNumericTarget := isLegacyPodTemplate(&deployment.Spec.Template, semanticRouterImage(sr))
		readyLegacyPods := false
		if !keepNumericTarget {
			// The image update starts a rollout, but the ready legacy Pods only
			// expose "envoy-http" until their ReplicaSet scales down. Switching to
			// the named target now would drop them from the endpoints.
			readyLegacy, listErr := r.readyLegacyReplicaSets(ctx, deployment)
			if listErr != nil {
				return listErr
			}
			readyLegacyPods = len(readyLegacy) > 0
		}
		if keepNumericTarget || readyLegacyPods {
			for i := range svc.Spec.Ports {
				if svc.Spec.Ports[i].Port != DefaultListenerPort {
					continue
				}
				target := svc.Spec.Ports[i].TargetPort
				if target.Type == intstr.String &&
					(readyLegacyPods || !podTemplateExposesPort(&deployment.Spec.Template, target.StrVal)) {
					svc.Spec.Ports[i].TargetPort = intstr.FromInt32(DefaultListenerPort)
				}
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
		if err != nil {
			// A missing HPA needs no cleanup. Any other read error must be
			// returned so controller-runtime retries the reconcile instead of
			// reporting success while the resource stays in place.
			return client.IgnoreNotFound(err)
		}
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
		if err != nil {
			// A missing Ingress needs no cleanup. Any other read error must
			// be returned so controller-runtime retries instead of reporting
			// success while the resource stays in place.
			return client.IgnoreNotFound(err)
		}
		if !metav1.IsControlledBy(ing, sr) {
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
			if rollout := deploymentDeadlineExceeded(deployment); rollout != nil {
				setProgressingCondition(sr, rollout)
			} else {
				meta.RemoveStatusCondition(&sr.Status.Conditions, typeProgressingSemanticRouter)
			}
		} else if deployment.Status.ReadyReplicas < deployment.Status.Replicas {
			sr.Status.Phase = "Progressing"
			rollout := deploymentDeadlineExceeded(deployment)
			if rollout == nil {
				rollout = &deploymentRollout{
					status:  metav1.ConditionTrue,
					reason:  "Progressing",
					message: fmt.Sprintf("%d/%d replicas ready", deployment.Status.ReadyReplicas, deployment.Status.Replicas),
				}
			}
			setProgressingCondition(sr, rollout)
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
				setProgressingCondition(sr, rollout)
			} else {
				sr.Status.Phase = "Running"
				meta.RemoveStatusCondition(&sr.Status.Conditions, typeProgressingSemanticRouter)
			}
		}
		reportRefusedRollout(sr)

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
	if rollout := deploymentDeadlineExceeded(deployment); rollout != nil {
		return rollout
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

// deploymentDeadlineExceeded returns the Deployment's ProgressDeadlineExceeded
// condition, unless it predates a spec the Deployment controller has not yet
// observed.
func deploymentDeadlineExceeded(deployment *appsv1.Deployment) *deploymentRollout {
	if deployment.Generation > deployment.Status.ObservedGeneration {
		return nil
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
	return nil
}

func setProgressingCondition(sr *vllmv1alpha1.SemanticRouter, rollout *deploymentRollout) {
	meta.SetStatusCondition(&sr.Status.Conditions, metav1.Condition{
		ObservedGeneration: sr.Generation,
		Type:               typeProgressingSemanticRouter,
		Status:             rollout.status,
		Reason:             rollout.reason,
		Message:            rollout.message,
	})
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

// applyExtProcServiceTarget chooses what the grpc Service port targets.
//
// The named grpc container port resolves on each Pod to the port it declares,
// so it follows each Pod while a port change rolls out, as long as every Pod
// serves the port it declares. Operator releases before #8078 declared grpc
// on 50051 whatever -port the Router got: a CR that worked around that with
// -port in spec.args runs Pods that serve another port than they declare.
// While such Pods run, the Service targets the port they serve by number,
// and reconcileDeployment makes new Pods serve that port too (see
// legacyExtProcPort and deferExtProcPort).
//
// current is the Service as it is, or nil when it does not exist yet.
func (r *SemanticRouterReconciler) applyExtProcServiceTarget(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, gatewayMode string, svc, current *corev1.Service) error {
	deployment := &appsv1.Deployment{}
	if err := r.Get(ctx, types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}, deployment); err != nil {
		return client.IgnoreNotFound(err)
	}
	currentTarget, known := currentExtProcTarget(current, deployment, sr, gatewayMode)
	target, fromCurrentTarget, err := r.legacyExtProcPort(ctx, deployment, currentTarget)
	if err != nil {
		return err
	}
	if target != 0 {
		for i := range svc.Spec.Ports {
			if svc.Spec.Ports[i].Name == "grpc" {
				svc.Spec.Ports[i].TargetPort = intstr.FromInt32(target)
			}
		}
	}
	if !known && fromCurrentTarget {
		// The target depends on the port Pods the Operator cannot read
		// serve, and nothing says which port that is: record that, not a
		// guess, so the next spec the Operator accepts decides.
		return r.recordExtProcTargetValue(ctx, deployment, extProcTargetUnknown)
	}
	return r.recordExtProcTarget(ctx, deployment, target)
}

// currentExtProcTarget is the port the grpc Service port targets by number,
// or 0 when it targets the named port. Without a grpc Service port (the
// Service does not exist yet, or the Router served standalone meanwhile), it
// is what recordExtProcTarget recorded on the Deployment. A record of
// extProcTargetUnknown overrides the Service: its target may come from a
// refused spec.
//
// A Deployment with no record was last reconciled by an Operator release
// before #8078, whose Service targeted the spec's port by number; this
// assumes the port did not change while that Service was missing, so the
// first spec that validateRouterPorts accepts gives that port. A refused
// spec gives it only for this reconcile: known is false, nothing records it
// (extProcTargetUnknown is recorded instead, see applyExtProcServiceTarget),
// and the next accepted spec decides. An accepted spec is trusted even if
// its port is not the one those Pods serve: the Operator cannot tell it from
// a deliberate port change, which must wait for them (deferExtProcPort).
func currentExtProcTarget(svc *corev1.Service, deployment *appsv1.Deployment, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) (target int32, known bool) {
	recorded, ok := deployment.Annotations[extProcTargetAnnotation]
	if recorded != extProcTargetUnknown && svc != nil {
		for _, port := range svc.Spec.Ports {
			if port.Name != "grpc" {
				continue
			}
			if port.TargetPort.Type == intstr.Int {
				return port.TargetPort.IntVal, true
			}
			return 0, true
		}
	}
	if ok && recorded != extProcTargetUnknown {
		if port, err := strconv.ParseInt(recorded, 10, 32); err == nil {
			return int32(port), true
		}
		return 0, true
	}
	port, _ := routerExtProcPort(sr)
	return port, validateRouterPorts(sr, gatewayMode) == nil
}

// legacyExtProcPort returns the port served by the Deployment's Pods that may
// not serve the grpc port they declare, or 0 when there are none. Pods that
// serve different ports cannot share one Service target, so while such Pods
// run, even not ready ones, the Service targets their port by number and new
// Pods serve it too. A port change waits until they are replaced. If they
// serve several ports, as when the Operator is upgraded in the middle of a
// rollout that changed -port in spec.args, the port most of them serve wins
// (ready ones first, then the lower port); the others stay in the endpoints
// and refuse its connections until they are replaced. fromCurrentTarget
// reports whether the port any running Pods serve came from currentTarget
// (see podTemplateExtProcPort).
func (r *SemanticRouterReconciler) legacyExtProcPort(ctx context.Context, deployment *appsv1.Deployment, currentTarget int32) (legacy int32, fromCurrentTarget bool, err error) {
	replicaSets, err := r.deploymentReplicaSets(ctx, deployment)
	if err != nil {
		return 0, false, err
	}
	type count struct{ ready, pods int32 }
	counts := map[int32]count{}
	for i := range replicaSets {
		rs := &replicaSets[i]
		if !replicaSetHasPods(rs) {
			continue
		}
		port, mismatched, fromTarget := podTemplateExtProcPort(&rs.Spec.Template, currentTarget)
		fromCurrentTarget = fromCurrentTarget || fromTarget
		if !mismatched {
			continue
		}
		c := counts[port]
		c.ready += rs.Status.ReadyReplicas
		c.pods += rs.Status.Replicas
		counts[port] = c
	}
	for port, c := range counts {
		best := counts[legacy]
		if legacy == 0 || c.ready > best.ready ||
			(c.ready == best.ready && (c.pods > best.pods || (c.pods == best.pods && port < legacy))) {
			legacy = port
		}
	}
	return legacy, fromCurrentTarget, nil
}

// podTemplateExtProcPort returns the port the template's ready Pods serve
// ext_proc on, and whether it differs from the grpc port they declare:
//   - a readiness or startup probe on the declared port makes a Pod ready only
//     once it serves that port;
//   - else the Router's own args and env say which port it serves;
//   - else, for a -port the Operator cannot read, the current numeric Service
//     target, which reached those Pods before, or the declared port, which
//     the Operator trusts to be the port it passed; fromTarget is true.
//
// A template without a grpc port serves no ext_proc and never differs.
func podTemplateExtProcPort(template *corev1.PodTemplateSpec, currentTarget int32) (port int32, mismatched, fromTarget bool) {
	declared, served, known, ok := podTemplateGRPCPorts(template)
	switch {
	case !ok:
		return 0, false, false
	case probesPort(&template.Spec.Containers[0], declared):
		return declared, false, false
	case known:
		return served, served != declared, false
	case currentTarget != 0:
		return currentTarget, currentTarget != declared, true
	}
	return declared, false, true
}

// errUnreadableDeferredPort means the Router may not read a -port added
// after spec.args: they stop its flag parsing earlier, or the Operator cannot
// tell where it stops.
var errUnreadableDeferredPort = stderrors.New("the Router may not read a -port added after spec.args")

// deferExtProcPort returns the spec whose Pod template serves ext_proc on
// port: spec.args get -port=port after them, which the Router's flag package
// reads last, so it wins over a -port they set, readable or not. It returns
// errUnreadableDeferredPort, or the validateRouterPorts error when the new
// spec makes port another port of the Router.
func deferExtProcPort(sr *vllmv1alpha1.SemanticRouter, gatewayMode string, port int32) (*vllmv1alpha1.SemanticRouter, error) {
	deferred := sr.DeepCopy()
	deferred.Spec.Service.GRPC.TargetPort = port
	deferred.Spec.Args = append(slices.Clone(sr.Spec.Args), fmt.Sprintf("-port=%d", port))
	flags := routerFlags(deferred.Spec.Args, deferred.Spec.Env)
	if len(flags) == 0 || routerFlagsUncertain(flags) || flags[len(flags)-1].name != "port" ||
		flags[len(flags)-1].written != strconv.Itoa(int(port)) {
		return nil, errUnreadableDeferredPort
	}
	if err := validateRouterPorts(deferred, gatewayMode); err != nil {
		return nil, err
	}
	return deferred, nil
}

// probesPort reports whether the container's readiness or startup probe
// checks port, by number or as the grpc container port.
func probesPort(container *corev1.Container, port int32) bool {
	for _, probe := range []*corev1.Probe{container.ReadinessProbe, container.StartupProbe} {
		if probe == nil {
			continue
		}
		var target *intstr.IntOrString
		switch {
		case probe.GRPC != nil:
			if probe.GRPC.Port == port {
				return true
			}
		case probe.TCPSocket != nil:
			target = &probe.TCPSocket.Port
		case probe.HTTPGet != nil:
			target = &probe.HTTPGet.Port
		}
		if target != nil && ((target.Type == intstr.Int && target.IntVal == port) ||
			(target.Type == intstr.String && target.StrVal == "grpc")) {
			return true
		}
	}
	return false
}

// deferredExtProcPort returns the port the Pod template keeps while Pods that
// may not serve their declared grpc port run (see legacyExtProcPort), or 0
// when the template can use the port the spec asks for.
func (r *SemanticRouterReconciler) deferredExtProcPort(ctx context.Context, sr *vllmv1alpha1.SemanticRouter, gatewayMode string) (int32, error) {
	if gatewayMode == GatewayModeStandalone {
		return 0, nil
	}
	key := types.NamespacedName{Name: sr.Name, Namespace: sr.Namespace}
	deployment := &appsv1.Deployment{}
	if err := r.Get(ctx, key, deployment); err != nil {
		return 0, client.IgnoreNotFound(err)
	}
	var current *corev1.Service
	svc := &corev1.Service{}
	if err := r.Get(ctx, key, svc); err == nil {
		current = svc
	} else if !errors.IsNotFound(err) {
		return 0, err
	}
	currentTarget, _ := currentExtProcTarget(current, deployment, sr, gatewayMode)
	legacy, _, err := r.legacyExtProcPort(ctx, deployment, currentTarget)
	if err != nil {
		return 0, err
	}
	if want, _ := routerExtProcPort(sr); legacy == want {
		return 0, nil
	}
	return legacy, nil
}

// recordExtProcTarget records the grpc Service target on the Deployment's
// metadata, which does not roll its Pods: the port number, or "grpc" for the
// named port (target 0).
func (r *SemanticRouterReconciler) recordExtProcTarget(ctx context.Context, deployment *appsv1.Deployment, target int32) error {
	value := "grpc"
	if target != 0 {
		value = strconv.Itoa(int(target))
	}
	return r.recordExtProcTargetValue(ctx, deployment, value)
}

// recordExtProcTargetValue sets the extProcTargetAnnotation value.
func (r *SemanticRouterReconciler) recordExtProcTargetValue(ctx context.Context, deployment *appsv1.Deployment, value string) error {
	if recorded, ok := deployment.Annotations[extProcTargetAnnotation]; ok && recorded == value {
		return nil
	}
	base := deployment.DeepCopy()
	if deployment.Annotations == nil {
		deployment.Annotations = map[string]string{}
	}
	deployment.Annotations[extProcTargetAnnotation] = value
	return client.IgnoreNotFound(r.Patch(ctx, deployment, client.MergeFrom(base)))
}

// replicaSetHasPods reports whether the ReplicaSet still runs Pods. Clusters
// that report terminatingReplicas (Kubernetes 1.35 by default) keep it true
// while its Pods terminate; elsewhere a terminating Pod gets no new
// connections anyway.
func replicaSetHasPods(rs *appsv1.ReplicaSet) bool {
	return rs.Status.Replicas > 0 || rs.Status.ReadyReplicas > 0 ||
		(rs.Status.TerminatingReplicas != nil && *rs.Status.TerminatingReplicas > 0)
}

// podTemplateGRPCPorts returns the grpc port the template's Router container
// declares and the port it serves ext_proc on; known is false when the
// Operator cannot read the latter. ok is false for a template with no grpc
// port, which does not serve ext_proc.
func podTemplateGRPCPorts(template *corev1.PodTemplateSpec) (declared, served int32, known, ok bool) {
	if len(template.Spec.Containers) == 0 {
		return 0, 0, false, false
	}
	container := &template.Spec.Containers[0]
	for _, port := range container.Ports {
		if port.Name == "grpc" {
			served, known = servedExtProcPort(container)
			return port.ContainerPort, served, known, true
		}
	}
	return 0, 0, false, false
}
