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
	"fmt"
	"sync"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	autoscalingv2 "k8s.io/api/autoscaling/v2"
	corev1 "k8s.io/api/core/v1"
	networkingv1 "k8s.io/api/networking/v1"
	"k8s.io/apimachinery/pkg/runtime"
	coreclient "k8s.io/client-go/kubernetes/typed/core/v1"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"

	vllmv1alpha1 "github.com/vllm-project/semantic-router/operator/api/v1alpha1"
)

// SemanticRouterReconciler reconciles a SemanticRouter object
type SemanticRouterReconciler struct {
	client.Client
	Scheme *runtime.Scheme

	// Read migration Pods and ReplicaSets without starting shared informers.
	migrationReader client.Reader
	probeLogs       coreclient.PodsGetter

	// Cache for OpenShift detection
	isOpenShift   *bool
	isOpenShiftMu sync.Mutex
}

// +kubebuilder:rbac:groups=vllm.ai,resources=semanticrouters,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=vllm.ai,resources=semanticrouters/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=vllm.ai,resources=semanticrouters/finalizers,verbs=update
// +kubebuilder:rbac:groups=apps,resources=deployments,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=apps,resources=replicasets,verbs=list
// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;create;delete
// +kubebuilder:rbac:groups=core,resources=pods/log,verbs=get
// +kubebuilder:rbac:groups=core,resources=services,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=core,resources=serviceaccounts,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=core,resources=configmaps,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=core,resources=secrets,verbs=get;list;watch
// +kubebuilder:rbac:groups=core,resources=persistentvolumeclaims,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=autoscaling,resources=horizontalpodautoscalers,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=networking.k8s.io,resources=ingresses,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=route.openshift.io,resources=routes,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=serving.kserve.io,resources=inferenceservices,verbs=get;list;watch
// +kubebuilder:rbac:groups=gateway.networking.k8s.io,resources=gateways;httproutes,verbs=get;list;watch;create;update;patch;delete
// +kubebuilder:rbac:groups=storage.k8s.io,resources=storageclasses,verbs=get;list;watch

// Reconcile is part of the main kubernetes reconciliation loop which aims to
// move the current state of the cluster closer to the desired state.
func (r *SemanticRouterReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	logger := log.FromContext(ctx)
	r.isRunningOnOpenShift(ctx)

	semanticrouter, err := r.fetchSemanticRouter(ctx, req)
	if err != nil || semanticrouter == nil {
		return ctrl.Result{}, err
	}

	done, err := r.handleFinalizerFlow(ctx, semanticrouter)
	if err != nil || done {
		return ctrl.Result{}, err
	}

	requeue, err := r.ensureInitialProgressingStatus(ctx, req, semanticrouter, logger)
	if err != nil {
		return ctrl.Result{}, err
	}
	if requeue {
		return ctrl.Result{Requeue: true}, nil //nolint:staticcheck // SA1019: keep rate-limited requeue semantics until the status flow moves to RequeueAfter
	}

	if err = r.reconcileServiceAccount(ctx, semanticrouter); err != nil {
		return ctrl.Result{}, err
	}
	baseSR := semanticrouter.DeepCopy()

	migration, err := r.checkStandaloneMigration(ctx, semanticrouter)
	if err != nil {
		return ctrl.Result{}, err
	}
	if migration != nil && !migration.approved {
		// Poll promptly while the check is making progress. Back off for errors
		// that need the cluster or the user to act.
		requeueAfter := time.Minute
		if migration.progress.Reason == checkingRouterImage {
			requeueAfter = 5 * time.Second
		}
		return ctrl.Result{RequeueAfter: requeueAfter}, r.reportMigration(ctx, semanticrouter, baseSR, migration)
	}
	if err := r.reconcileOwnedResources(ctx, semanticrouter, logger, migration != nil); err != nil {
		return ctrl.Result{}, err
	}

	if migration != nil {
		return ctrl.Result{}, r.reportMigration(ctx, semanticrouter, baseSR, migration)
	}
	if err := r.updateStatus(ctx, semanticrouter, baseSR); err != nil {
		logger.Error(err, "Failed to update SemanticRouter status, will retry on next reconcile")
	}

	return ctrl.Result{}, nil
}

// SetupWithManager sets up the controller with the Manager.
func (r *SemanticRouterReconciler) SetupWithManager(mgr ctrl.Manager) error {
	pods, err := coreclient.NewForConfig(mgr.GetConfig())
	if err != nil {
		return err
	}
	if err := mgr.GetFieldIndexer().IndexField(context.Background(), &vllmv1alpha1.SemanticRouter{}, kservePredictorServiceIndex, kservePredictorServiceNames); err != nil {
		return fmt.Errorf("failed to index SemanticRouters by KServe predictor Service: %w", err)
	}
	r.migrationReader = mgr.GetAPIReader()
	r.probeLogs = pods

	return ctrl.NewControllerManagedBy(mgr).
		For(&vllmv1alpha1.SemanticRouter{}).
		Owns(&appsv1.Deployment{}).
		Owns(&corev1.Service{}).
		Watches(&corev1.Service{}, handler.EnqueueRequestsFromMapFunc(r.routersForKServePredictorService)).
		Owns(&corev1.ServiceAccount{}).
		Owns(&corev1.ConfigMap{}).
		Owns(&corev1.PersistentVolumeClaim{}).
		Owns(&autoscalingv2.HorizontalPodAutoscaler{}).
		Owns(&networkingv1.Ingress{}).
		Complete(r)
}
