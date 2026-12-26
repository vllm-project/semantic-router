package k8s

import (
	"context"
	"encoding/json"
	"fmt"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apis/vllm.ai/v1alpha1"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// The reconciler accepts one route per namespace, so one fixed name lets RBAC
// scope get and update with resourceNames.
const (
	lastActiveConfigMapName = "semantic-router-last-active-config"
	lastActiveDataKey       = "snapshot.json"
)

// lastActiveSnapshot holds only the pool and route specs. The canonical config
// is rebuilt with each pod's static config, which can carry provider keys.
type lastActiveSnapshot struct {
	PoolUID         types.UID                     `json:"poolUID"`
	PoolGeneration  int64                         `json:"poolGeneration"`
	RouteUID        types.UID                     `json:"routeUID"`
	RouteGeneration int64                         `json:"routeGeneration"`
	Pool            v1alpha1.IntelligentPoolSpec  `json:"pool"`
	Route           v1alpha1.IntelligentRouteSpec `json:"route"`
}

func (s *lastActiveSnapshot) matches(pool *v1alpha1.IntelligentPool, route *v1alpha1.IntelligentRoute) bool {
	return s.PoolUID == pool.UID && s.RouteUID == route.UID
}

// supersedes never lets a replica roll the stored generation back.
func (s *lastActiveSnapshot) supersedes(stored *lastActiveSnapshot) bool {
	if s.PoolUID != stored.PoolUID || s.RouteUID != stored.RouteUID {
		return true
	}
	if s.PoolGeneration < stored.PoolGeneration || s.RouteGeneration < stored.RouteGeneration {
		return false
	}
	return s.PoolGeneration > stored.PoolGeneration || s.RouteGeneration > stored.RouteGeneration
}

func decodeLastActive(cm *corev1.ConfigMap) (*lastActiveSnapshot, error) {
	snapshot := &lastActiveSnapshot{}
	if err := json.Unmarshal([]byte(cm.Data[lastActiveDataKey]), snapshot); err != nil {
		return nil, fmt.Errorf("decode %s/%s: %w", cm.Namespace, cm.Name, err)
	}
	return snapshot, nil
}

// saveLastActive records the generation this replica activated, unless the
// stored one is the same or newer. resourceVersion guards each update.
func (r *Reconciler) saveLastActive(ctx context.Context, pool *v1alpha1.IntelligentPool, route *v1alpha1.IntelligentRoute) error {
	snapshot := &lastActiveSnapshot{
		PoolUID: pool.UID, PoolGeneration: pool.Generation,
		RouteUID: route.UID, RouteGeneration: route.Generation,
		Pool: pool.Spec, Route: route.Spec,
	}
	data, err := json.Marshal(snapshot)
	if err != nil {
		return err
	}
	owner := []metav1.OwnerReference{{
		APIVersion: v1alpha1.GroupVersion.String(), Kind: "IntelligentRoute",
		Name: route.Name, UID: route.UID,
	}}

	key := client.ObjectKey{Namespace: route.Namespace, Name: lastActiveConfigMapName}
	// A conflict means another replica wrote first: reread, and write only if
	// this generation is still newer.
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		cm := &corev1.ConfigMap{}
		err := r.apiReader.Get(ctx, key, cm)
		if apierrors.IsNotFound(err) {
			cm = &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: key.Name, Namespace: key.Namespace, OwnerReferences: owner},
				Data:       map[string]string{lastActiveDataKey: string(data)},
			}
			err = r.client.Create(ctx, cm)
			if apierrors.IsAlreadyExists(err) {
				return apierrors.NewConflict(corev1.Resource("configmaps"), key.Name, err)
			}
			return err
		}
		if err != nil {
			return err
		}
		if stored, decodeErr := decodeLastActive(cm); decodeErr == nil && !snapshot.supersedes(stored) {
			return nil
		}
		cm.OwnerReferences = owner
		cm.Data = map[string]string{lastActiveDataKey: string(data)}
		return r.client.Update(ctx, cm)
	})
}

// servePreviousGeneration activates the stored snapshot when this replica has
// nothing active and the current candidate fails before activation. It returns
// what this replica serves, or "" when it serves nothing.
func (r *Reconciler) servePreviousGeneration(ctx context.Context, pool *v1alpha1.IntelligentPool, route *v1alpha1.IntelligentRoute) string {
	r.mu.RLock()
	active, serving := r.lastRoute != nil, r.servingPrevious
	r.mu.RUnlock()
	if active || serving != "" {
		return serving
	}
	// Every tick retries a rejected candidate, so skip reasons log at debug.

	cm := &corev1.ConfigMap{}
	key := client.ObjectKey{Namespace: route.Namespace, Name: lastActiveConfigMapName}
	getCtx, cancel := context.WithTimeout(ctx, statusUpdateTimeout)
	err := r.apiReader.Get(getCtx, key, cm)
	cancel()
	if err != nil {
		if !apierrors.IsNotFound(err) {
			logging.Debugf("Cannot read last active configuration: %v", err)
		}
		return ""
	}
	snapshot, err := decodeLastActive(cm)
	if err != nil {
		logging.Debugf("Ignoring last active configuration: %v", err)
		return ""
	}
	if !snapshot.matches(pool, route) {
		logging.Debugf("Ignoring last active configuration: it belongs to a replaced IntelligentPool or IntelligentRoute")
		return ""
	}

	storedPool := pool.DeepCopy()
	storedPool.Generation, storedPool.Spec = snapshot.PoolGeneration, snapshot.Pool
	storedRoute := route.DeepCopy()
	storedRoute.Generation, storedRoute.Spec = snapshot.RouteGeneration, snapshot.Route
	candidate, err := r.buildCandidate(storedPool, storedRoute)
	if err == nil {
		err = r.activate(ctx, candidate)
	}
	if err != nil {
		logging.Debugf("Cannot activate last active configuration (route generation %d): %v", snapshot.RouteGeneration, err)
		return ""
	}

	serving = fmt.Sprintf("this router serves the last activated pool generation %d and route generation %d",
		snapshot.PoolGeneration, snapshot.RouteGeneration)
	r.mu.Lock()
	r.servingPrevious = serving
	r.mu.Unlock()
	logging.Warnf("ServingPreviousGeneration: %s", serving)
	return serving
}
