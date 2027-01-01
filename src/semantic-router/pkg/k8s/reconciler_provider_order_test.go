package k8s

import (
	"context"
	"net"
	"reflect"
	"strconv"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apis/vllm.ai/v1alpha1"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// The standalone data plane serves the default route from the first authored
// model that has a backend and is not a System One backend. The static config
// authors mid-chat first; the pool lists the same models in another order,
// makes another one its default model and adds beta-chat, which has no backend.
// None of that may move the default route.
func TestReconcileKeepsStaticProviderModelOrder(t *testing.T) {
	candidate := reconcileStaticConfig(t, `
version: v0.5
providers:
  defaults:
    model: zeta-chat
  models:
    - name: mid-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8001, protocol: http}]
    - name: zeta-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8002, protocol: http}]
    - name: alpha-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8003, protocol: http}]
global:
  router:
    config_source: kubernetes
`, "alpha-chat", "beta-chat", "zeta-chat", "mid-chat")

	assertProviderOrder(t, candidate, []string{"mid-chat", "zeta-chat", "alpha-chat", "beta-chat"})
	assertClusters(t, candidate, []string{"mid-chat 127.0.0.1:8001", "zeta-chat 127.0.0.1:8002", "alpha-chat 127.0.0.1:8003"}, "mid-chat")
}

// Two models authored first have no backend. The static export leaves out
// bare-chat, which has no metadata either, so the pool adds it back after the
// exported models; priced-chat keeps its order among them. Neither gets a
// cluster.
func TestReconcileProviderModelsWithoutBackend(t *testing.T) {
	const staticYAML = `
version: v0.5
providers:
  defaults:
    model: zeta-chat
  models:
    - name: bare-chat
    - name: priced-chat
      pricing: {prompt_per_1m: 1}
    - name: zeta-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8001, protocol: http}]
    - name: alpha-chat
      backend_refs: [{name: primary, endpoint: 127.0.0.1:8002, protocol: http}]
global:
  router:
    config_source: kubernetes
`
	static, err := config.ParseYAMLBytes([]byte(staticYAML))
	if err != nil {
		t.Fatalf("parse static config: %v", err)
	}
	var exported []string
	for _, model := range config.CanonicalStaticConfigFromRouterConfig(static).Providers.Models {
		exported = append(exported, model.Name)
	}
	if want := []string{"priced-chat", "zeta-chat", "alpha-chat"}; !reflect.DeepEqual(exported, want) {
		t.Errorf("static export models = %q, want %q", exported, want)
	}

	candidate := reconcileStaticConfig(t, staticYAML, "bare-chat", "alpha-chat", "priced-chat", "zeta-chat")

	assertProviderOrder(t, candidate, []string{"priced-chat", "zeta-chat", "alpha-chat", "bare-chat"})
	assertClusters(t, candidate, []string{"zeta-chat 127.0.0.1:8001", "alpha-chat 127.0.0.1:8002"}, "zeta-chat")
}

// reconcileStaticConfig runs one reconcile over the static config, with a pool
// that lists poolModels and has zeta-chat as its default model, and returns the
// candidate passed to onConfigUpdate.
func reconcileStaticConfig(t *testing.T, staticYAML string, poolModels ...string) *config.RouterConfig {
	t.Helper()
	static, err := config.ParseYAMLBytes([]byte(staticYAML))
	if err != nil {
		t.Fatalf("parse static config: %v", err)
	}

	pool := buildConflictPool("default", "pool")
	pool.Spec.DefaultModel = "zeta-chat"
	pool.Spec.Models = nil
	for _, name := range poolModels {
		pool.Spec.Models = append(pool.Spec.Models, v1alpha1.ModelConfig{Name: name})
	}
	route := buildConflictRoute("default", "route")
	route.Spec.Decisions[0].ModelRefs = []v1alpha1.ModelRef{{Model: "zeta-chat"}}

	r := buildConflictReconciler(t, "default", pool, route)
	r.staticConfig = static
	var candidate *config.RouterConfig
	r.onConfigUpdate = func(_ context.Context, cfg *config.RouterConfig) error {
		candidate = cfg
		return nil
	}
	if err = r.reconcile(context.Background()); err != nil {
		t.Fatalf("reconcile: %v", err)
	}
	if candidate == nil {
		t.Fatal("reconcile passed no candidate to onConfigUpdate")
	}
	return candidate
}

func assertProviderOrder(t *testing.T, candidate *config.RouterConfig, want []string) {
	t.Helper()
	if !reflect.DeepEqual(candidate.ProviderModelOrder, want) {
		t.Errorf("candidate provider model order = %q, want %q", candidate.ProviderModelOrder, want)
	}
}

// assertClusters compares the clusters, each written as its name and the
// addresses of its endpoints, and the default cluster.
func assertClusters(t *testing.T, candidate *config.RouterConfig, want []string, wantDefault string) {
	t.Helper()
	topology, err := upstream.Compile(candidate)
	if err != nil {
		t.Fatalf("compile candidate: %v", err)
	}
	clusters := make([]string, 0, len(topology.Clusters))
	for _, cluster := range topology.Clusters {
		at := cluster.Name
		for _, endpoint := range cluster.Endpoints {
			at += " " + net.JoinHostPort(endpoint.Host, strconv.Itoa(endpoint.Port))
		}
		clusters = append(clusters, at)
	}
	if !reflect.DeepEqual(clusters, want) {
		t.Errorf("candidate clusters = %q, want %q", clusters, want)
	}
	if topology.DefaultCluster != wantDefault {
		t.Errorf("candidate default cluster = %q, want %q", topology.DefaultCluster, wantDefault)
	}
}
