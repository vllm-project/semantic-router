package k8s

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apis/vllm.ai/v1alpha1"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestPoolServiceBackendConversion(t *testing.T) {
	pool := buildConflictPool("inference", "pool")
	route := buildConflictRoute("inference", "route")
	pool.Spec.Models[0].Backend = poolTestService("model-a")
	pool.Spec.Models[0].ProviderModelID = "served/model"
	converter := &CRDConverter{gatewayMode: config.GatewayStandalone, serviceDNSSuffix: "svc.private.test"}
	base := &config.CanonicalConfig{
		Providers: config.CanonicalProviders{Models: []config.CanonicalProviderModel{{Name: "deepseek-v3"}}},
	}

	cfg, err := converter.Convert(pool, route, base)
	require.NoError(t, err)
	require.Empty(t, base.Providers.Models[0].BackendRefs)
	got := cfg.Providers.Models[0]
	require.Equal(t, "served/model", got.ProviderModelID)
	require.Equal(t, "model-a.inference.svc.private.test:8000", got.BackendRefs[0].Endpoint)

	base.Providers.Models[0].BackendRefs = got.BackendRefs
	_, err = converter.Convert(pool, route, base)
	require.ErrorContains(t, err, "already declared in static configuration")

	converter.gatewayMode = config.GatewayExtProc
	_, err = converter.Convert(pool, route, nil)
	require.ErrorContains(t, err, "require standalone mode")
}

func TestPoolServiceBackendReconcileLifecycle(t *testing.T) {
	ctx := context.Background()
	pool := buildConflictPool("inference", "pool")
	route := buildConflictRoute(pool.Namespace, "route")
	r := buildConflictReconciler(t, pool.Namespace)
	r.converter.gatewayMode = config.GatewayStandalone
	r.converter.serviceDNSSuffix = "svc.private.test"
	require.NoError(t, r.client.Create(ctx, pool))
	require.NoError(t, r.client.Create(ctx, route))

	var active *config.RouterConfig
	rejectActivation := false
	r.onConfigUpdate = func(_ context.Context, cfg *config.RouterConfig) error {
		if rejectActivation {
			return errors.New("test upstream preparation failed")
		}
		active = cfg
		return nil
	}
	updatePool := func(edit func(*v1alpha1.IntelligentPool)) {
		t.Helper()
		require.NoError(t, r.client.Get(ctx, client.ObjectKeyFromObject(pool), pool))
		edit(pool)
		pool.Generation++
		require.NoError(t, r.client.Update(ctx, pool))
	}
	require.NoError(t, r.reconcile(ctx))
	updatePool(func(pool *v1alpha1.IntelligentPool) { pool.Spec.Models[0].Backend = poolTestService("model-a") })
	require.NoError(t, r.reconcile(ctx))
	require.Contains(t, active.VLLMEndpoints[0].Address, "model-a.inference.svc.private.test")

	updatePool(func(pool *v1alpha1.IntelligentPool) { pool.Spec.Models[0].Backend.Service.Name = "model-b" })
	rejectActivation = true
	require.ErrorContains(t, r.reconcile(ctx), "test upstream preparation failed")
	assertReadyConditionByName(t, r, pool.Namespace, "pool", pool.Name, metav1.ConditionFalse, "ActivationFailed")
	require.Contains(t, active.VLLMEndpoints[0].Address, "model-a.inference.svc.private.test")
	rejectActivation = false
	require.NoError(t, r.reconcile(ctx))
	require.Contains(t, active.VLLMEndpoints[0].Address, "model-b.inference.svc.private.test")

	updatePool(func(pool *v1alpha1.IntelligentPool) { pool.Spec.Models[0].Backend = nil })
	require.ErrorContains(t, r.reconcile(ctx), "cannot remove backend")
	assertReadyConditionByName(t, r, pool.Namespace, "pool", pool.Name, metav1.ConditionFalse, "ValidationFailed")
	require.Contains(t, active.VLLMEndpoints[0].Address, "model-b.inference.svc.private.test")

	updatePool(func(pool *v1alpha1.IntelligentPool) {
		pool.Spec.DefaultModel = "fallback"
		pool.Spec.Models = []v1alpha1.ModelConfig{{Name: "fallback", Backend: poolTestService("fallback")}}
	})
	require.NoError(t, r.client.Get(ctx, client.ObjectKeyFromObject(route), route))
	route.Spec.Decisions[0].ModelRefs[0].Model = "fallback"
	route.Generation++
	require.NoError(t, r.client.Update(ctx, route))
	require.NoError(t, r.reconcile(ctx))
	require.Len(t, active.VLLMEndpoints, 1)
	require.Contains(t, active.VLLMEndpoints[0].Address, "fallback.inference.svc.private.test")
	assertReadyConditionByName(t, r, pool.Namespace, "pool", pool.Name, metav1.ConditionTrue, "Ready")
}

func poolTestService(name string) *v1alpha1.PoolBackend {
	return &v1alpha1.PoolBackend{Type: "service", Service: v1alpha1.PoolServiceBackend{Name: name, Port: 8000}}
}
