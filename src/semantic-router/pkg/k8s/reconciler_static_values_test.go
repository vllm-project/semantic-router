package k8s

import (
	"context"
	"testing"

	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// activationsAfterChange starts a reconciler on a static file, applies the
// change to its pool and route, and returns the configuration activated at
// the start and the one activated after the change.
func activationsAfterChange(t *testing.T, static string, change func(pool, route client.Object) client.Object) [2]*config.RouterConfig {
	t.Helper()
	ctx := context.Background()
	pool, route := buildConflictPool("default", "pool"), buildConflictRoute("default", "route")
	r := buildConflictReconciler(t, "default", pool, route)
	parsed, err := config.ParseYAMLBytes([]byte(static))
	if err != nil {
		t.Fatalf("parse static file: %v", err)
	}
	r.staticConfig = parsed
	var activated []*config.RouterConfig
	r.onConfigUpdate = func(_ context.Context, cfg *config.RouterConfig) error {
		activated = append(activated, cfg)
		return nil
	}
	if err := r.reconcile(ctx); err != nil {
		t.Fatalf("first reconcile: %v", err)
	}

	changed := change(pool, route)
	if err := r.client.Get(ctx, client.ObjectKeyFromObject(changed), changed); err != nil {
		t.Fatal(err)
	}
	changed.SetGeneration(changed.GetGeneration() + 1)
	if err := r.client.Update(ctx, changed); err != nil {
		t.Fatal(err)
	}
	if err := r.reconcile(ctx); err != nil {
		t.Fatalf("reconcile after the change: %v", err)
	}
	if len(activated) != 2 {
		t.Fatalf("%d activations, want one at the start and one after the change", len(activated))
	}
	return [2]*config.RouterConfig{activated[0], activated[1]}
}

func TestPoolOrRouteChangeKeepsStaticValues(t *testing.T) {
	const head = "version: v0.5\nglobal:\n  router:\n    config_source: kubernetes\n"
	changes := map[string]func(pool, route client.Object) client.Object{
		"pool change":  func(pool, _ client.Object) client.Object { return pool },
		"route change": func(_, route client.Object) client.Object { return route },
	}
	for name, tc := range map[string]struct {
		static     string
		enabled    bool
		maxEntries int
	}{
		"off and zero": {
			static: head + "    model_selection:\n      enabled: false\n  stores:\n    response_cache:\n      max_entries: 0\n",
		},
		"nothing set": {static: head, enabled: true, maxEntries: 1000},
	} {
		for changeName, change := range changes {
			t.Run(name+"/"+changeName, func(t *testing.T) {
				for i, cfg := range activationsAfterChange(t, tc.static, change) {
					if cfg.ModelSelection.Enabled != tc.enabled || cfg.SemanticCache.MaxEntries != tc.maxEntries {
						t.Errorf("activation %d: model_selection.enabled = %t, response_cache.max_entries = %d, want %t and %d",
							i+1, cfg.ModelSelection.Enabled, cfg.SemanticCache.MaxEntries, tc.enabled, tc.maxEntries)
					}
				}
			})
		}
	}
}
