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
	"strings"
	"time"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/util/retry"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/log"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// isRunningOnOpenShift reports whether the cluster serves route.openshift.io.
// Only a successful List (the group exists) or a NoMatch error (it does not)
// is cached as a verdict. A transient API error - 429, 5xx, cancelled context -
// proves nothing either way, so the answer stays unset and the error is returned
// so controller-runtime retries with backoff instead of applying non-OpenShift
// defaults while the platform is unknown.
func (r *SemanticRouterReconciler) isRunningOnOpenShift(ctx context.Context) (bool, error) {
	r.isOpenShiftMu.Lock()
	defer r.isOpenShiftMu.Unlock()
	if r.isOpenShift != nil {
		return *r.isOpenShift, nil
	}

	logger := log.FromContext(ctx)

	route := &metav1.PartialObjectMetadata{}
	route.SetGroupVersionKind(schema.GroupVersionKind{
		Group:   "route.openshift.io",
		Version: "v1",
		Kind:    "Route",
	})

	err := r.List(ctx, &metav1.PartialObjectMetadataList{
		TypeMeta: metav1.TypeMeta{
			APIVersion: "route.openshift.io/v1",
			Kind:       "Route",
		},
	}, &client.ListOptions{Limit: 1})

	detected := false
	switch {
	case err == nil:
		detected = true
	case meta.IsNoMatchError(err) || runtime.IsNotRegisteredError(err):
		detected = false
	default:
		logger.Error(err, "Cannot determine whether the cluster is OpenShift yet; will retry")
		return false, fmt.Errorf("detect OpenShift platform: %w", err)
	}

	r.isOpenShift = &detected
	if detected {
		logger.Info("Detected OpenShift platform - will use OpenShift-compatible security contexts")
	} else {
		logger.Info("Detected standard Kubernetes platform - will use standard security contexts")
	}
	return detected, nil
}

func (r *SemanticRouterReconciler) isOpenShiftPlatform() bool {
	r.isOpenShiftMu.Lock()
	defer r.isOpenShiftMu.Unlock()
	return r.isOpenShift != nil && *r.isOpenShift
}

func (r *SemanticRouterReconciler) fetchSemanticRouter(ctx context.Context, req ctrl.Request) (*vllmv1alpha1.SemanticRouter, error) {
	logger := log.FromContext(ctx)

	semanticrouter := &vllmv1alpha1.SemanticRouter{}
	err := r.Get(ctx, req.NamespacedName, semanticrouter)
	if err != nil {
		if errors.IsNotFound(err) {
			logger.Info("SemanticRouter resource not found. Ignoring since object must be deleted")
			return nil, nil
		}
		logger.Error(err, "Failed to get SemanticRouter")
		return nil, err
	}

	return semanticrouter, nil
}

func (r *SemanticRouterReconciler) handleFinalizerFlow(ctx context.Context, semanticrouter *vllmv1alpha1.SemanticRouter) (done bool, err error) {
	if semanticrouter.DeletionTimestamp.IsZero() {
		if !controllerutil.ContainsFinalizer(semanticrouter, SemanticRouterFinalizer) {
			base := semanticrouter.DeepCopy()
			controllerutil.AddFinalizer(semanticrouter, SemanticRouterFinalizer)
			if err := r.patchFinalizers(ctx, semanticrouter, base); err != nil {
				return false, err
			}
		}
		return false, nil
	}

	if !controllerutil.ContainsFinalizer(semanticrouter, SemanticRouterFinalizer) {
		return true, nil
	}

	if err := r.finalizeSemanticRouter(ctx, semanticrouter); err != nil {
		return false, err
	}

	base := semanticrouter.DeepCopy()
	controllerutil.RemoveFinalizer(semanticrouter, SemanticRouterFinalizer)
	if err := r.patchFinalizers(ctx, semanticrouter, base); err != nil {
		return false, err
	}
	return true, nil
}

// patchFinalizers writes a finalizer change as a merge patch against base, so
// the request carries metadata.finalizers and never the spec. A full Update
// serializes the spec from Go types, and a field the serializer drops is
// defaulted again by the API server. The optimistic lock keeps the conflict
// check Update had, because a merge patch replaces the whole finalizer list.
func (r *SemanticRouterReconciler) patchFinalizers(ctx context.Context, semanticrouter, base *vllmv1alpha1.SemanticRouter) error {
	return r.Patch(ctx, semanticrouter, client.MergeFromWithOptions(base, client.MergeFromWithOptimisticLock{}))
}

func (r *SemanticRouterReconciler) ensureInitialProgressingStatus(
	ctx context.Context,
	req ctrl.Request,
	semanticrouter *vllmv1alpha1.SemanticRouter,
) (requeue bool, err error) {
	if len(semanticrouter.Status.Conditions) != 0 {
		return false, nil
	}

	meta.SetStatusCondition(&semanticrouter.Status.Conditions, metav1.Condition{
		ObservedGeneration: semanticrouter.Generation,
		Type:               typeProgressingSemanticRouter,
		Status:             metav1.ConditionTrue,
		Reason:             "Reconciling",
		Message:            "Starting reconciliation",
	})

	err = retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &vllmv1alpha1.SemanticRouter{}
		if getErr := r.Get(ctx, req.NamespacedName, current); getErr != nil {
			return getErr
		}
		meta.SetStatusCondition(&current.Status.Conditions, metav1.Condition{
			ObservedGeneration: current.Generation,
			Type:               typeProgressingSemanticRouter,
			Status:             metav1.ConditionTrue,
			Reason:             "Reconciling",
			Message:            "Starting reconciliation",
		})
		return r.Status().Update(ctx, current)
	})
	if err != nil {
		// Returned so that controller-runtime counts and logs the failure and
		// retries with its backoff, like any other reconcile error.
		return false, fmt.Errorf("failed to update initial SemanticRouter status: %w", err)
	}
	return true, nil
}

// foreignHPARetryDelay is how soon a reconcile retries an HPA name that is
// still occupied by a foreign object. The Owns() watch does not enqueue on a
// foreign delete, so a timed retry is needed; it is deliberately not an error
// so the rest of the reconciliation (Ingress, Route, status) still runs.
const foreignHPARetryDelay = 10 * time.Second

// reconcileOwnedResources reconciles the resources the Router owns and
// returns a delay when a retry should be scheduled without failing the
// reconcile. A foreign HPA is the only such case today.
func (r *SemanticRouterReconciler) reconcileOwnedResources(
	ctx context.Context,
	semanticrouter *vllmv1alpha1.SemanticRouter,
	logger logr.Logger,
) (time.Duration, error) {
	var retryAfter time.Duration
	if err := r.reconcileServiceAccount(ctx, semanticrouter); err != nil {
		logger.Error(err, "Failed to reconcile ServiceAccount")
		return 0, err
	}

	if err := r.reconcileConfigMap(ctx, semanticrouter); err != nil {
		logger.Error(err, "Failed to reconcile ConfigMap")
		return 0, err
	}

	if err := r.reconcilePVC(ctx, semanticrouter); err != nil {
		logger.Error(err, "Failed to reconcile PersistentVolumeClaim")
		return 0, err
	}

	gatewayMode, progressErr := reconcileGatewayIntegration(ctx, r.Client, semanticrouter)
	if progressErr != nil {
		logger.Error(progressErr, "Gateway integration failed")
		return 0, progressErr
	}
	semanticrouter.Status.GatewayMode = gatewayMode
	logger.Info("Gateway mode determined", "mode", gatewayMode)

	if err := r.reconcileDeployment(ctx, semanticrouter, gatewayMode); err != nil {
		logger.Error(err, "Failed to reconcile Deployment")
		return 0, err
	}

	if err := r.deleteRetiredEnvoyConfig(ctx, semanticrouter); err != nil {
		logger.Error(err, "Failed to delete the retired Envoy ConfigMap")
		return 0, err
	}

	if err := r.reconcileService(ctx, semanticrouter, gatewayMode); err != nil {
		logger.Error(err, "Failed to reconcile Service")
		return 0, err
	}

	if err := r.reconcileHPA(ctx, semanticrouter); err != nil {
		if stderrors.Is(err, errForeignHPA) {
			// Not a failure: another actor owns the name. Schedule a timed
			// retry (the Owns() watch does not enqueue on a foreign delete),
			// but keep reconciling Ingress, Route and status below.
			logger.Info("HPA name is externally managed; will retry", "name", semanticrouter.Name)
			retryAfter = foreignHPARetryDelay
		} else {
			logger.Error(err, "Failed to reconcile HorizontalPodAutoscaler")
			return 0, err
		}
	}

	if err := r.reconcileIngress(ctx, semanticrouter, gatewayMode); err != nil {
		logger.Error(err, "Failed to reconcile Ingress")
		return 0, err
	}

	if err := reconcileRoute(ctx, r.Client, r.Scheme, semanticrouter, r.isOpenShiftPlatform(), gatewayMode); err != nil {
		logger.Error(err, "Route reconciliation failed")
		return 0, err
	}

	return retryAfter, nil
}

func (r *SemanticRouterReconciler) updateBackendDiscoveryStatus(
	ctx context.Context,
	sr *vllmv1alpha1.SemanticRouter,
	discoveryErr *backendDiscoveryError,
) error {
	names := discoveryErr.DependencyNames()
	message := fmt.Sprintf("Backend discovery failed for: %s", strings.Join(names, ", "))
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		current := &vllmv1alpha1.SemanticRouter{}
		if err := r.Get(ctx, client.ObjectKeyFromObject(sr), current); err != nil {
			return err
		}
		if current.Generation != sr.Generation {
			return nil
		}

		condition := meta.FindStatusCondition(current.Status.Conditions, typeDegradedSemanticRouter)
		if condition != nil &&
			condition.ObservedGeneration == current.Generation &&
			condition.Status == metav1.ConditionTrue &&
			condition.Reason == "BackendDiscoveryFailed" &&
			condition.Message == message &&
			current.Status.Phase == "Degraded" {
			return nil
		}

		current.Status.ObservedGeneration = sr.Generation
		current.Status.Phase = "Degraded"
		meta.SetStatusCondition(&current.Status.Conditions, metav1.Condition{
			ObservedGeneration: sr.Generation,
			Type:               typeDegradedSemanticRouter,
			Status:             metav1.ConditionTrue,
			Reason:             "BackendDiscoveryFailed",
			Message:            message,
		})
		return r.Status().Update(ctx, current)
	})
}
