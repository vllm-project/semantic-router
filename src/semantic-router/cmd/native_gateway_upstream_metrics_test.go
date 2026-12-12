//go:build !windows

package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/extproc"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// replicatedModel is a model of its own, so other tests' upstream series do
// not share its cluster label.
const replicatedModel = "replicated"

type replica struct{ name, url string }

// replicaConfig serves replicatedModel from the replicas.
func replicaConfig(t *testing.T, replicas ...replica) (string, *config.RouterConfig) {
	t.Helper()
	var refs strings.Builder
	for _, r := range replicas {
		refs.WriteString("        - name: " + r.name + "\n" +
			"          endpoint: " + strings.TrimPrefix(r.url, "http://") + "\n" +
			"          protocol: http\n" +
			"          provider: vllm\n")
	}
	document := `version: v0.5
listeners:
  - name: http-8899
    address: 127.0.0.1
    port: 8899
providers:
  defaults:
    model: ` + replicatedModel + `
  models:
    - name: ` + replicatedModel + `
      backend_refs:
` + refs.String() + `recipes:
  - name: default
`
	cfg, err := config.ParseYAMLBytes([]byte(document))
	if err != nil {
		t.Fatal(err)
	}
	return document, cfg
}

// endpointServing names the active upstream endpoint that sends to server.
func endpointServing(t *testing.T, pin func() (*extproc.Lease, error), server *httptest.Server) string {
	t.Helper()
	u, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatal(err)
	}
	lease, err := pin()
	if err != nil {
		t.Fatal(err)
	}
	defer lease.Release()
	for _, cluster := range upstreamOf(t, lease.Snapshot).Topology().Clusters {
		for _, ep := range cluster.Endpoints {
			if cluster.Name == replicatedModel && ep.Port == port {
				return ep.Name
			}
		}
	}
	t.Fatalf("no endpoint of %s sends to %s", replicatedModel, server.URL)
	return ""
}

// upstreamSeries names the llm_upstream_* metrics the default registry holds
// a series of for one endpoint of replicatedModel.
func upstreamSeries(t *testing.T, endpoint string) []string {
	t.Helper()
	families, err := prometheus.DefaultGatherer.Gather()
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, family := range families {
		if !strings.HasPrefix(family.GetName(), "llm_upstream_") {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, pair := range metric.GetLabel() {
				labels[pair.GetName()] = pair.GetValue()
			}
			if labels["cluster"] == replicatedModel && labels["endpoint"] == endpoint {
				names = append(names, family.GetName())
				break
			}
		}
	}
	return names
}

// Applying a configuration that drops one backend of a model that stays
// configured removes that backend's llm_upstream_* series once the
// generation that served it drains, and keeps the other backend's.
func TestNativeGatewayReloadDropsTheMetricsOfARemovedBackend(t *testing.T) {
	kept, removed := namedBackend("kept"), namedBackend("removed")
	defer kept.Close()
	defer removed.Close()
	t.Setenv(configsnapshot.HistoryDirEnv, t.TempDir())
	// Other tests in this package leave a shut-down process default behind.
	previous := modelservice.DefaultManager()
	modelservice.SetDefault(nil)
	t.Cleanup(func() { modelservice.SetDefault(previous) })
	document, cfg := replicaConfig(t, replica{"kept", kept.URL}, replica{"removed", removed.URL})
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(document), 0o600); err != nil {
		t.Fatal(err)
	}
	server, err := extproc.NewServer(path, 0, false, "", routerruntime.NewRegistry(cfg),
		extproc.WithConfigParts(upstreamPart(config.GatewayStandalone)))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	served := make(chan error, 1)
	go func() { served <- server.StartContextWithoutExtProc(ctx, nil) }()
	defer func() { cancel(); <-served; _ = server.Shutdown(context.Background()) }()
	if err = server.WaitForServing(ctx); err != nil {
		t.Fatal(err)
	}
	engine := routing.DefaultOptions
	engine.ExecutesFallback = true
	handler, err := gateway.NewHandler(gateway.Options{Serving: nativeServing{pin: server.Pin, engine: engine}, Listener: "http-8899"})
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(handler)
	defer front.Close()

	answered := map[string]bool{}
	for range 8 {
		resp, postErr := http.Post(front.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"`+replicatedModel+`","messages":[{"role":"user","content":"hello"}]}`))
		if postErr != nil {
			t.Fatal(postErr)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("chat got %d", resp.StatusCode)
		}
		answered[resp.Header.Get("X-Backend")] = true
	}
	if !answered["kept"] || !answered["removed"] {
		t.Fatalf("backends that answered = %v, want both", answered)
	}
	keptName, removedName := endpointServing(t, server.Pin, kept), endpointServing(t, server.Pin, removed)
	if got := upstreamSeries(t, removedName); !slices.Contains(got, "llm_upstream_attempts_total") {
		t.Fatalf("before the reload the removed backend has %v, want its attempts", got)
	}

	_, keptOnly := replicaConfig(t, replica{"kept", kept.URL})
	if err = server.ActivateKubernetesConfig(ctx, keptOnly); err != nil {
		t.Fatal(err)
	}
	// The replaced generation drains on its own.
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		left := upstreamSeries(t, removedName)
		if len(left) == 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("after the reload the removed backend %s still has %v", removedName, left)
		}
	}
	got := upstreamSeries(t, keptName)
	for _, want := range []string{"llm_upstream_attempts_total", "llm_upstream_endpoint_healthy"} {
		if !slices.Contains(got, want) {
			t.Errorf("after the reload the kept backend %s has %v, want %s", keptName, got, want)
		}
	}
}
