package k8s

import (
	"context"
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apis/vllm.ai/v1alpha1"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// startReplica returns a replica that shares the API server with r but has
// activated nothing yet, as after a scale-out or a rollout restart.
func startReplica(r *Reconciler, activations *[]*config.RouterConfig) *Reconciler {
	return &Reconciler{
		client:       r.client,
		apiReader:    r.apiReader,
		scheme:       r.scheme,
		namespace:    r.namespace,
		converter:    NewCRDConverter(),
		staticConfig: r.staticConfig,
		onConfigUpdate: func(_ context.Context, cfg *config.RouterConfig) error {
			*activations = append(*activations, cfg)
			return nil
		},
	}
}

func lastActiveFixture(t *testing.T) (*Reconciler, *v1alpha1.IntelligentPool, *v1alpha1.IntelligentRoute) {
	t.Helper()
	pool := buildConflictPool("default", "pool")
	pool.UID, pool.Generation = types.UID("pool-uid"), 1
	route := buildConflictRoute("default", "route")
	route.UID, route.Generation = types.UID("route-uid"), 1
	return buildConflictReconciler(t, "default", pool, route), pool, route
}

func breakRoute(t *testing.T, r *Reconciler, route *v1alpha1.IntelligentRoute, generation int64) {
	t.Helper()
	ctx := context.Background()
	if err := r.client.Get(ctx, client.ObjectKeyFromObject(route), route); err != nil {
		t.Fatal(err)
	}
	route.Generation = generation
	route.Spec.Decisions[0].Plugins = []v1alpha1.DecisionPlugin{{
		Type: "system_prompt", Configuration: &runtime.RawExtension{Raw: []byte(`{"system_prompt":"x","mode":"append"}`)},
	}}
	if err := r.client.Update(ctx, route); err != nil {
		t.Fatal(err)
	}
}

func storedLastActive(t *testing.T, r *Reconciler) *lastActiveSnapshot {
	t.Helper()
	cm := &corev1.ConfigMap{}
	key := client.ObjectKey{Namespace: "default", Name: lastActiveConfigMapName}
	if err := r.client.Get(context.Background(), key, cm); err != nil {
		t.Fatal(err)
	}
	snapshot, err := decodeLastActive(cm)
	if err != nil {
		t.Fatal(err)
	}
	return snapshot
}

// A replica that starts while the current route generation is invalid serves
// the generation another replica activated instead of never becoming ready.
func TestNewReplicaServesLastActiveGenerationWhileRouteIsInvalid(t *testing.T) {
	ctx := context.Background()
	a, _, route := lastActiveFixture(t)
	var aActivations []*config.RouterConfig
	a.onConfigUpdate = func(_ context.Context, cfg *config.RouterConfig) error {
		aActivations = append(aActivations, cfg)
		return nil
	}
	if err := a.reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	breakRoute(t, a, route, 2)
	if err := a.reconcile(ctx); err == nil {
		t.Fatal("invalid generation 2 was accepted")
	}
	assertReadyConditionByName(t, a, "default", "route", "route", metav1.ConditionFalse, "ValidationFailed")

	var bActivations []*config.RouterConfig
	b := startReplica(a, &bActivations)
	for tick := 0; tick < 3; tick++ {
		if err := b.reconcile(ctx); err == nil || !strings.Contains(err.Error(), "system_prompt mode") {
			t.Fatalf("tick %d: reconcile = %v, want the generation 2 rejection", tick, err)
		}
	}
	if len(bActivations) != 1 {
		t.Fatalf("new replica activations = %d, want 1 activation of the stored generation", len(bActivations))
	}
	if !reflect.DeepEqual(bActivations[0].Decisions, aActivations[0].Decisions) {
		t.Fatal("new replica did not activate the generation replica a activated")
	}
	assertReadyConditionByName(t, b, "default", "route", "route", metav1.ConditionFalse, "ValidationFailed")
	if err := b.client.Get(ctx, client.ObjectKeyFromObject(route), route); err != nil {
		t.Fatal(err)
	}

	route.Generation = 3
	route.Spec.Decisions[0].Plugins = nil
	if err := b.client.Update(ctx, route); err != nil {
		t.Fatal(err)
	}
	if err := b.reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	if len(bActivations) != 2 {
		t.Fatal("corrected generation 3 was not activated over the stored generation")
	}
	assertReadyConditionByName(t, b, "default", "route", "route", metav1.ConditionTrue, "Ready")
	if got := storedLastActive(t, b).RouteGeneration; got != 3 {
		t.Fatalf("stored route generation = %d, want 3", got)
	}
}

func TestReplicaWithActiveConfigDoesNotFallBack(t *testing.T) {
	ctx := context.Background()
	a, _, route := lastActiveFixture(t)
	activations := 0
	a.onConfigUpdate = func(context.Context, *config.RouterConfig) error { activations++; return nil }
	if err := a.reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	breakRoute(t, a, route, 2)
	_ = a.reconcile(ctx)
	_ = a.reconcile(ctx)
	if activations != 1 {
		t.Fatalf("active replica reactivated: activations=%d", activations)
	}
}

func TestLastActiveSnapshotNeverMovesBack(t *testing.T) {
	ctx := context.Background()
	r, pool, route := lastActiveFixture(t)
	save := func(poolGen, routeGen int64) {
		t.Helper()
		p, rt := pool.DeepCopy(), route.DeepCopy()
		p.Generation, rt.Generation = poolGen, routeGen
		if err := r.saveLastActive(ctx, p, rt); err != nil {
			t.Fatal(err)
		}
	}
	save(2, 2)
	for _, older := range [][2]int64{{1, 1}, {2, 1}, {1, 3}} {
		save(older[0], older[1])
		if s := storedLastActive(t, r); s.PoolGeneration != 2 || s.RouteGeneration != 2 {
			t.Fatalf("save of pool %d route %d moved the snapshot to pool %d route %d",
				older[0], older[1], s.PoolGeneration, s.RouteGeneration)
		}
	}
	save(2, 3)
	if s := storedLastActive(t, r); s.RouteGeneration != 3 {
		t.Fatalf("newer route generation was not stored: %d", s.RouteGeneration)
	}
}

// Another replica writes a newer generation between this replica's read and
// update. The update conflicts, the reread sees the newer generation, and this
// replica leaves it in place.
func TestLastActiveSnapshotConflictKeepsNewerWrite(t *testing.T) {
	ctx := context.Background()
	r, pool, route := lastActiveFixture(t)
	if err := r.saveLastActive(ctx, pool, route); err != nil {
		t.Fatal(err)
	}
	other := &Reconciler{client: r.client, apiReader: r.apiReader, staticConfig: r.staticConfig}
	updates := 0
	r.client = interceptor.NewClient(r.client.(client.WithWatch), interceptor.Funcs{
		Update: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.UpdateOption) error {
			updates++
			if updates == 1 {
				newer := route.DeepCopy()
				newer.Generation = 3
				if err := other.saveLastActive(ctx, pool, newer); err != nil {
					t.Fatal(err)
				}
			}
			return c.Update(ctx, obj, opts...)
		},
	})
	route.Generation = 2
	if err := r.saveLastActive(ctx, pool, route); err != nil {
		t.Fatalf("conflict was not resolved: %v", err)
	}
	if updates != 1 {
		t.Fatalf("updates = %d, want the conflicting update only", updates)
	}
	if got := storedLastActive(t, r).RouteGeneration; got != 3 {
		t.Fatalf("stored route generation = %d, want the newer 3", got)
	}
}

func TestNewReplicaIgnoresSnapshotOfReplacedRoute(t *testing.T) {
	ctx := context.Background()
	a, _, route := lastActiveFixture(t)
	if err := a.reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	if err := a.client.Delete(ctx, route); err != nil {
		t.Fatal(err)
	}
	replacement := buildConflictRoute("default", "route")
	replacement.UID = types.UID("replacement-uid")
	if err := a.client.Create(ctx, replacement); err != nil {
		t.Fatal(err)
	}
	breakRoute(t, a, replacement, 2)

	var activations []*config.RouterConfig
	b := startReplica(a, &activations)
	if err := b.reconcile(ctx); err == nil {
		t.Fatal("invalid replacement was accepted")
	}
	if len(activations) != 0 {
		t.Fatal("new replica activated a snapshot of the deleted route")
	}
	assertReadyConditionByName(t, b, "default", "route", "route", metav1.ConditionFalse, "ValidationFailed")
}

func TestLastActiveSnapshotHoldsNoStaticConfig(t *testing.T) {
	ctx := context.Background()
	r, pool, route := lastActiveFixture(t)
	const sentinel = "static-config-sentinel"
	r.staticConfig.Observability.Tracing.Resource.ServiceName = sentinel
	r.onConfigUpdate = func(_ context.Context, cfg *config.RouterConfig) error {
		if cfg.Observability.Tracing.Resource.ServiceName != sentinel {
			t.Error("activated config lost the static config sentinel")
		}
		return nil
	}
	if err := r.reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	cm := &corev1.ConfigMap{}
	if err := r.client.Get(ctx, client.ObjectKey{Namespace: "default", Name: lastActiveConfigMapName}, cm); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(cm.Data[lastActiveDataKey], sentinel) {
		t.Fatal("snapshot contains static config content")
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal([]byte(cm.Data[lastActiveDataKey]), &fields); err != nil {
		t.Fatal(err)
	}
	keys := make([]string, 0, len(fields))
	for k := range fields {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	want := []string{"pool", "poolGeneration", "poolUID", "route", "routeGeneration", "routeUID"}
	if !slices.Equal(keys, want) || len(cm.Data) != 1 {
		t.Fatalf("snapshot fields = %v, data keys = %d", keys, len(cm.Data))
	}
	snapshot := storedLastActive(t, r)
	if !reflect.DeepEqual(snapshot.Pool, pool.Spec) || !reflect.DeepEqual(snapshot.Route, route.Spec) {
		t.Fatal("snapshot specs differ from the activated pool and route")
	}
	if len(cm.OwnerReferences) != 1 || cm.OwnerReferences[0].UID != route.UID || cm.OwnerReferences[0].Kind != "IntelligentRoute" {
		t.Fatalf("owner references = %+v", cm.OwnerReferences)
	}
}

// A transient write failure is retried on the next tick; missing RBAC is not
// retried every tick for the life of the pod.
func TestLastActiveWriteRetriesOnlyTransientErrors(t *testing.T) {
	for _, tc := range []struct {
		name      string
		err       error
		wantReads int
	}{
		{"transient", apierrors.NewServiceUnavailable("etcd leader change"), 2},
		{"forbidden", apierrors.NewForbidden(corev1.Resource("configmaps"), lastActiveConfigMapName, nil), 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, _, _ := lastActiveFixture(t)
			reads := 0
			r.apiReader = interceptor.NewClient(r.client.(client.WithWatch), interceptor.Funcs{
				Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
					if key.Name != lastActiveConfigMapName {
						return c.Get(ctx, key, obj, opts...)
					}
					reads++
					if reads == 1 {
						return tc.err
					}
					return c.Get(ctx, key, obj, opts...)
				},
			})
			for tick := 0; tick < 3; tick++ {
				if err := r.reconcile(context.Background()); err != nil {
					t.Fatal(err)
				}
			}
			if reads != tc.wantReads {
				t.Fatalf("snapshot reads = %d, want %d", reads, tc.wantReads)
			}
		})
	}
}

// Replicas that serve the same generation, one from its own activation and one
// from the stored snapshot, write the same status, so they never take turns
// overwriting it.
func TestReplicasAgreeOnStatusOfRejectedGeneration(t *testing.T) {
	ctx := context.Background()
	a, pool, route := lastActiveFixture(t)
	if err := a.reconcile(ctx); err != nil {
		t.Fatal(err)
	}
	breakRoute(t, a, route, 2)
	_ = a.reconcile(ctx)

	resourceVersions := func() [2]string {
		t.Helper()
		if err := a.client.Get(ctx, client.ObjectKeyFromObject(pool), pool); err != nil {
			t.Fatal(err)
		}
		if err := a.client.Get(ctx, client.ObjectKeyFromObject(route), route); err != nil {
			t.Fatal(err)
		}
		return [2]string{pool.ResourceVersion, route.ResourceVersion}
	}
	want := resourceVersions()
	var activations []*config.RouterConfig
	b := startReplica(a, &activations)
	for tick, replica := range []*Reconciler{b, a, b, a} {
		_ = replica.reconcile(ctx)
		if got := resourceVersions(); got != want {
			t.Fatalf("tick %d wrote the status again: resourceVersions %v, want %v", tick, got, want)
		}
	}
	if len(activations) != 1 {
		t.Fatalf("new replica activations = %d, want the stored generation", len(activations))
	}
	assertReadyConditionByName(t, a, "default", "pool", "pool", metav1.ConditionFalse, "ValidationFailed")
	assertReadyConditionByName(t, a, "default", "route", "route", metav1.ConditionFalse, "ValidationFailed")
}

func replaceRoute(t *testing.T, r *Reconciler, route *v1alpha1.IntelligentRoute) *v1alpha1.IntelligentRoute {
	t.Helper()
	ctx := context.Background()
	if err := r.client.Delete(ctx, route); err != nil {
		t.Fatal(err)
	}
	replacement := buildConflictRoute("default", "route")
	replacement.UID, replacement.Generation = types.UID("replacement-uid"), 1
	replacement.Spec.Decisions[0].Name = "decision_replacement"
	if err := r.client.Create(ctx, replacement); err != nil {
		t.Fatal(err)
	}
	return replacement
}

// A replica that still serves a deleted route moves to the stored generation
// of its replacement, whether it activated the deleted one itself or read it
// from the snapshot.
func TestReplicaLeavesReplacedRouteForStoredGeneration(t *testing.T) {
	for _, tc := range []struct {
		name          string
		fromSnapshot  bool
		wantDecisions []string
	}{
		{"activated itself", false, []string{"decision_route", "decision_replacement"}},
		{"served from the snapshot", true, []string{"decision_route", "decision_replacement"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			a, _, route := lastActiveFixture(t)
			var activations []*config.RouterConfig
			b := startReplica(a, &activations)
			if err := a.reconcile(ctx); err != nil {
				t.Fatal(err)
			}
			if tc.fromSnapshot {
				breakRoute(t, a, route, 2)
				_ = b.reconcile(ctx)
			} else if err := b.reconcile(ctx); err != nil {
				t.Fatal(err)
			}

			replacement := replaceRoute(t, a, route)
			if err := a.reconcile(ctx); err != nil {
				t.Fatal(err)
			}
			breakRoute(t, a, replacement, 2)
			for tick := 0; tick < 3; tick++ {
				if err := b.reconcile(ctx); err == nil {
					t.Fatal("invalid replacement generation 2 was accepted")
				}
			}
			var got []string
			for _, cfg := range activations {
				got = append(got, cfg.Decisions[0].Name)
			}
			if !slices.Equal(got, tc.wantDecisions) {
				t.Fatalf("activated decisions = %v, want %v", got, tc.wantDecisions)
			}
		})
	}
}

// A replica that finishes activating a route after it was replaced must not
// put it back: its owner is gone, so Kubernetes would delete the ConfigMap.
func TestSlowActivationOfDeletedCRKeepsReplacementSnapshot(t *testing.T) {
	for _, replaced := range []string{"route", "pool"} {
		t.Run(replaced, func(t *testing.T) {
			ctx := context.Background()
			a, pool, route := lastActiveFixture(t)
			var activations []*config.RouterConfig
			b := startReplica(a, &activations)
			a.onConfigUpdate = func(context.Context, *config.RouterConfig) error {
				if replaced == "route" {
					replaceRoute(t, b, route)
				} else {
					if err := b.client.Delete(ctx, pool); err != nil {
						t.Fatal(err)
					}
					replacement := buildConflictPool("default", "pool")
					replacement.UID, replacement.Generation = types.UID("replacement-uid"), 1
					if err := b.client.Create(ctx, replacement); err != nil {
						t.Fatal(err)
					}
				}
				return b.reconcile(ctx)
			}
			if err := a.reconcile(ctx); err != nil {
				t.Fatal(err)
			}

			stored := storedLastActive(t, b)
			if got := map[string]types.UID{"route": stored.RouteUID, "pool": stored.PoolUID}[replaced]; got != "replacement-uid" {
				t.Fatalf("stored %s UID = %q, want the replacement", replaced, got)
			}
			cm := &corev1.ConfigMap{}
			if err := b.client.Get(ctx, client.ObjectKey{Namespace: "default", Name: lastActiveConfigMapName}, cm); err != nil {
				t.Fatal(err)
			}
			if got := cm.OwnerReferences[0].UID; got != stored.RouteUID {
				t.Fatalf("owner UID = %q, want the stored route %q", got, stored.RouteUID)
			}
		})
	}
}
