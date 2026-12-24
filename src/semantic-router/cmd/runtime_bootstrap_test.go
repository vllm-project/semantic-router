//go:build !windows

package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/runtimetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/startupstatus"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/vectorstore"
)

func TestBoolFlagOverrideOnlyWhenExplicitlySet(t *testing.T) {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	value := fs.Bool("management-remote-exposure", false, "")
	if err := fs.Parse([]string{}); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	if got := boolFlagOverride(fs, "management-remote-exposure", *value); got != nil {
		t.Fatalf("unset flag override = %v, want nil", *got)
	}

	fs = flag.NewFlagSet("test", flag.ContinueOnError)
	value = fs.Bool("management-remote-exposure", false, "")
	if err := fs.Parse([]string{"-management-remote-exposure=true"}); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	got := boolFlagOverride(fs, "management-remote-exposure", *value)
	if got == nil || !*got {
		t.Fatalf("explicit true override = %v, want true", got)
	}

	fs = flag.NewFlagSet("test", flag.ContinueOnError)
	value = fs.Bool("management-remote-exposure", false, "")
	if err := fs.Parse([]string{"-management-remote-exposure=false"}); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	got = boolFlagOverride(fs, "management-remote-exposure", *value)
	if got == nil || *got {
		t.Fatalf("explicit false override = %v, want false", got)
	}
}

func TestResolveRuntimeManagementOptionsUsesConfigListener(t *testing.T) {
	cfg := &config.RouterConfig{ManagementAPI: config.ManagementAPIConfig{
		BindAddress: "0.0.0.0",
		Port:        9090,
		Auth:        config.ManagementAPIAuthConfig{Mode: config.ManagementAuthModeDisabled},
	}}
	t.Setenv(config.ManagementInternalListenerEnv, "true")
	resolved, err := resolveRuntimeManagementOptions(runtimeOptions{enableAPI: true}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.apiBind != "0.0.0.0" || resolved.apiPort != 9090 || resolved.managementAuthMode != config.ManagementAuthModeDisabled {
		t.Fatalf("resolved options = %#v", resolved)
	}
}

func TestResolveRuntimeManagementOptionsRejectsInvalidConfiguredPort(t *testing.T) {
	cfg := &config.RouterConfig{ManagementAPI: config.ManagementAPIConfig{
		BindAddress: "127.0.0.1",
		Port:        70000,
		Auth:        config.ManagementAPIAuthConfig{Mode: config.ManagementAuthModeDisabled},
	}}
	if _, err := resolveRuntimeManagementOptions(runtimeOptions{enableAPI: true}, cfg); err == nil {
		t.Fatal("invalid management port must fail before the startup goroutine")
	}
}

func TestResolveRuntimeManagementOptionsRejectsRouterServicePortConflict(t *testing.T) {
	cfg := &config.RouterConfig{ManagementAPI: config.ManagementAPIConfig{
		BindAddress: "127.0.0.1",
		Port:        50051,
		Auth:        config.ManagementAPIAuthConfig{Mode: config.ManagementAuthModeDisabled},
	}}
	if _, err := resolveRuntimeManagementOptions(runtimeOptions{
		enableAPI:   true,
		port:        50051,
		metricsPort: 9190,
	}, cfg); err == nil {
		t.Fatal("management port conflict must fail before startup")
	}
}

func TestStartProfilingServerKeepsExplicitPortZeroEphemeral(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.Observability.Profiling = config.ProfilingConfig{Enabled: true, Port: 0, Bind: "127.0.0.1"}

	// Reserving the default profiling port means a 0 -> 6060 rewrite would be
	// rejected as a service conflict instead of taking an ephemeral port.
	hooks := startProfilingForTest(t, cfg, runtimeOptions{port: config.DefaultProfilingPort})
	if len(hooks) != 1 {
		t.Fatalf("profiling shutdown hooks = %d, want 1", len(hooks))
	}
}

func TestStartProfilingServerReusesMetricsPortWhenMetricsDisabled(t *testing.T) {
	metricsPort := freePort(t)
	cfg := &config.RouterConfig{}
	metricsDisabled := false
	cfg.Observability.Metrics.Enabled = &metricsDisabled
	cfg.Observability.Profiling = config.ProfilingConfig{Enabled: true, Port: metricsPort, Bind: "127.0.0.1"}

	hooks := startProfilingForTest(t, cfg, runtimeOptions{port: 50051, metricsPort: metricsPort})
	if len(hooks) != 1 {
		t.Fatalf("profiling shutdown hooks = %d, want 1 when the metrics server is disabled", len(hooks))
	}
}

func TestStartProfilingServerRejectsLiveMetricsPort(t *testing.T) {
	metricsPort := freePort(t)
	cfg := &config.RouterConfig{}
	cfg.Observability.Profiling = config.ProfilingConfig{Enabled: true, Port: metricsPort, Bind: "127.0.0.1"}

	hooks := startProfilingForTest(t, cfg, runtimeOptions{port: 50051, metricsPort: metricsPort})
	if len(hooks) != 0 {
		t.Fatalf("profiling shutdown hooks = %d, want 0 when the port collides with the metrics server", len(hooks))
	}
}

func startProfilingForTest(t *testing.T, cfg *config.RouterConfig, opts runtimeOptions) []func(context.Context) error {
	t.Helper()
	hooks := make([]func(context.Context) error, 0)
	t.Cleanup(func() {
		if err := runShutdownHooks(context.Background(), &hooks); err != nil {
			t.Errorf("shutdown profiling server: %v", err)
		}
	})
	startProfilingServerIfEnabled(cfg, opts, &hooks)
	return hooks
}

// givenPorts are the ports freePort has returned in this test binary.
var givenPorts sync.Map

// freePort returns a port that is free on every address and that freePort
// has not returned before. The Router binds it later, so it comes from
// outside the kernel's ephemeral range: a released ephemeral port can be
// given to any other socket on the host, such as another test package's
// listener or outgoing connection, before the Router binds it.
func freePort(t *testing.T) int {
	t.Helper()
	low, high := nonEphemeralPorts()
	for range 100 {
		port := low + rand.IntN(high-low+1)
		if _, given := givenPorts.LoadOrStore(port, struct{}{}); given {
			continue
		}
		listener, err := net.Listen("tcp", fmt.Sprintf(":%d", port))
		if err != nil {
			continue
		}
		if err := listener.Close(); err != nil {
			t.Fatalf("failed to release the reserved port: %v", err)
		}
		return port
	}
	t.Fatalf("no free port between %d and %d", low, high)
	return 0
}

// nonEphemeralPorts is a port range the kernel does not assign to sockets
// on its own: above Linux's ip_local_port_range, or below the IANA dynamic
// range that other systems assign from.
func nonEphemeralPorts() (low, high int) {
	if data, err := os.ReadFile("/proc/sys/net/ipv4/ip_local_port_range"); err == nil {
		var first, last int
		if _, err := fmt.Sscan(string(data), &first, &last); err == nil && last < 64536 {
			return last + 1, 65535
		}
	}
	return 32768, 49151
}

func TestInitializeRuntimeDependenciesReportsInitializedOnlyAfterSuccess(t *testing.T) {
	previous := modelservice.DefaultManager()
	t.Cleanup(func() { modelservice.SetDefault(previous) })
	const initialized = "Runtime dependencies initialized. Starting router services..."

	for _, tc := range []struct {
		name        string
		vectorStore *config.VectorStoreConfig
		wantErr     bool
	}{
		{name: "success"},
		{name: "vector store failure", vectorStore: &config.VectorStoreConfig{Enabled: true}, wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := &config.RouterConfig{VectorStore: tc.vectorStore}
			hooks := make([]func(context.Context) error, 0)
			t.Cleanup(func() {
				if err := runShutdownHooks(context.Background(), &hooks); err != nil {
					t.Errorf("shutdown runtime dependencies: %v", err)
				}
			})
			log := &stateLog{}

			err := initializeRuntimeDependencies(cfg, log, &hooks, routerruntime.NewRegistry(cfg))
			if (err != nil) != tc.wantErr {
				t.Fatalf("initializeRuntimeDependencies() error = %v, wantErr %v", err, tc.wantErr)
			}
			states := log.snapshot()
			if len(states) == 0 {
				t.Fatal("no startup state written")
			}
			reported := slices.ContainsFunc(states, func(state startupstatus.State) bool { return state.Message == initialized })
			if reported == tc.wantErr {
				t.Fatalf("initialized status reported = %v with error %v: %+v", reported, err, states)
			}
			if !tc.wantErr && states[len(states)-1].Message != initialized {
				t.Fatalf("last state = %+v, want the initialized status", states[len(states)-1])
			}
		})
	}
}

func TestRunShutdownHooksCompletesInReverseRegistrationOrder(t *testing.T) {
	completed := make([]string, 0, 2)
	hooks := []func(context.Context) error{
		func(context.Context) error {
			completed = append(completed, "model-runtime")
			return nil
		},
		func(context.Context) error {
			completed = append(completed, "vector-store")
			return nil
		},
	}

	if err := runShutdownHooks(context.Background(), &hooks); err != nil {
		t.Fatalf("runShutdownHooks() error = %v", err)
	}

	want := []string{"vector-store", "model-runtime"}
	if !reflect.DeepEqual(completed, want) {
		t.Fatalf("shutdown hook order = %v, want %v", completed, want)
	}
}

func TestRunShutdownHooksJoinsFailures(t *testing.T) {
	modelErr := errors.New("model shutdown")
	storeErr := errors.New("store shutdown")
	hooks := []func(context.Context) error{
		func(context.Context) error { return modelErr },
		func(context.Context) error { return nil },
		func(context.Context) error { return storeErr },
	}
	err := runShutdownHooks(t.Context(), &hooks)
	if !errors.Is(err, storeErr) || !errors.Is(err, modelErr) {
		t.Fatalf("expected both failures, got %v", err)
	}
}

func TestRunShutdownHooksStopsAfterDeadlineExceeded(t *testing.T) {
	earlierRan := false
	hooks := []func(context.Context) error{
		func(context.Context) error {
			earlierRan = true
			return nil
		},
		func(context.Context) error {
			return fmt.Errorf("drain timed out: %w", context.DeadlineExceeded)
		},
	}
	err := runShutdownHooks(t.Context(), &hooks)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded, got %v", err)
	}
	if earlierRan {
		t.Fatal("earlier hook ran after later hook timed out")
	}
}

func TestComposedRuntimeShutdownKeepsEmbeddingRuntimeAvailable(t *testing.T) {
	for _, tc := range []struct {
		name          string
		expectTimeout bool
	}{
		{name: "graceful drain"},
		{name: "drain deadline expires", expectTimeout: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			previous := modelservice.DefaultManager()
			t.Cleanup(func() { modelservice.SetDefault(previous) })

			fake := runtimetest.New(runtimetest.Model{
				ID:        "served",
				Embedding: &runtimetest.Embedder{Dimensions: []int{3}},
			})
			embedStarted := make(chan struct{})
			releaseEmbed := make(chan struct{})
			unblock := sync.OnceFunc(func() { close(releaseEmbed) })
			var gateArmed atomic.Bool
			var gateOnce sync.Once
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/embeddings" && gateArmed.Load() {
					gateOnce.Do(func() {
						close(embedStarted)
						<-releaseEmbed
					})
				}
				fake.Handler().ServeHTTP(w, r)
			}))
			t.Cleanup(func() {
				unblock()
				worker.Close()
			})

			cfg := &config.RouterConfig{
				VectorStore: &config.VectorStoreConfig{
					Enabled:                      true,
					BackendType:                  "memory",
					MetadataStore:                "memory",
					FileStorageDir:               t.TempDir(),
					Embedding:                    &config.EmbeddingBinding{Dimension: 3},
					IngestionWorkers:             1,
					IngestionDrainTimeoutSeconds: 5,
				},
			}
			cfg.EmbeddingDeployment = "embed"
			cfg.ModelDeployments = map[string]config.ModelDeployment{
				"embed": {
					Provider: config.ModelRuntimeProvider,
					Artifact: "example/embed",
					Endpoint: worker.URL,
					Model:    "served",
				},
			}

			registry := routerruntime.NewRegistry(cfg)
			hooks := make([]func(context.Context) error, 0)
			if err := initializeRuntimeDependencies(cfg, &stateLog{}, &hooks, registry); err != nil {
				t.Fatalf("initializeRuntimeDependencies() error = %v", err)
			}
			t.Cleanup(func() {
				unblock()
				_ = runShutdownHooks(context.Background(), &hooks)
			})

			rt := registry.VectorStoreRuntime()
			if rt == nil {
				t.Fatal("VectorStoreRuntime() = nil")
			}
			vs, err := rt.Manager.CreateStore(t.Context(), vectorstore.CreateStoreRequest{Name: tc.name})
			if err != nil {
				t.Fatal(err)
			}
			file, err := rt.FileStore.Save("notes.txt", fmt.Appendf(nil, "composed shutdown test %s %d", tc.name, time.Now().UnixNano()), "assistants")
			if err != nil {
				t.Fatal(err)
			}
			gateArmed.Store(true)
			vsf, err := rt.Pipeline.AttachFile(vs.ID, file.ID, nil)
			if err != nil {
				t.Fatal(err)
			}
			select {
			case <-embedStarted:
			case <-time.After(5 * time.Second):
				t.Fatal("accepted ingestion job never reached embedding runtime")
			}

			tracingStopped := false
			stopTracing := func(context.Context) error {
				tracingStopped = true
				return nil
			}

			if tc.expectTimeout {
				shortCtx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
				defer cancel()
				if timeoutErr := shutdownRouterComponents(shortCtx, nil, nil, &hooks, stopTracing); !errors.Is(timeoutErr, context.DeadlineExceeded) {
					t.Fatalf("shutdownRouterComponents() error = %v, want DeadlineExceeded", timeoutErr)
				}
				mgr := modelservice.DefaultManager()
				if mgr == nil || mgr.Published() == nil {
					t.Fatal("embedding runtime was shut down despite drain deadline expiration")
				}
				if _, cardErr := mgr.Published().Card(t.Context(), "embed"); cardErr != nil {
					t.Fatalf("embedding runtime became unavailable after drain timeout: %v", cardErr)
				}
				unblock()
				retryCtx, retryCancel := context.WithTimeout(t.Context(), 5*time.Second)
				defer retryCancel()
				if retryErr := shutdownRouterComponents(retryCtx, nil, nil, &hooks, stopTracing); retryErr != nil {
					t.Fatalf("retry shutdownRouterComponents() error = %v", retryErr)
				}
				if mgr.Published() != nil {
					t.Fatalf("retry did not finish closing embedding runtime: published=%v", mgr.Published())
				}
				return
			}

			shutdownDone := make(chan error, 1)
			drainCtx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			go func() {
				shutdownDone <- shutdownRouterComponents(drainCtx, nil, nil, &hooks, stopTracing)
			}()
			select {
			case drainErr := <-shutdownDone:
				t.Fatalf("shutdown completed while ingestion job was still blocked: %v", drainErr)
			case <-time.After(50 * time.Millisecond):
			}
			mgr := modelservice.DefaultManager()
			if mgr == nil || mgr.Published() == nil {
				t.Fatal("embedding runtime was shut down before accepted ingestion work drained")
			}
			if _, cardErr := mgr.Published().Card(t.Context(), "embed"); cardErr != nil {
				t.Fatalf("embedding runtime unavailable while ingestion job still active: %v", cardErr)
			}

			unblock()
			select {
			case drainErr := <-shutdownDone:
				if drainErr != nil {
					t.Fatalf("shutdownRouterComponents() error = %v", drainErr)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("shutdownRouterComponents() did not finish after work released")
			}
			got, err := rt.Pipeline.GetFileStatus(vsf.ID)
			if err != nil || got.Status != "completed" {
				t.Fatalf("attachment status after graceful drain = %+v, %v", got, err)
			}
			if mgr.Published() != nil || !tracingStopped {
				t.Fatalf("graceful shutdown did not close remaining dependencies: published=%v tracingStopped=%v", mgr.Published(), tracingStopped)
			}
		})
	}
}

// Exercise the actual startup loader in a subprocess because invalid config
// terminates the process. Returning from this boundary would allow startup to
// create registries, servers, model runtimes, and background workers.
func TestStartupRejectsInvalidKubernetesGlobals(t *testing.T) {
	const configPathEnv = "VSR_TEST_STARTUP_VALIDATION_CONFIG"
	if path := os.Getenv(configPathEnv); path != "" {
		if _, err := logging.InitLoggerFromEnv(); err != nil {
			t.Fatal(err)
		}
		loadRuntimeConfigOrFatal(path)
		os.Exit(0)
	}

	cases := []struct {
		name   string
		global string
		want   string
	}{
		{"cache", "  plugins: [{type: response_cache, configuration: {enabled: true, semantic: {match: {recall: {top_k: 1, min_similarity: 1.5}}}}}]", "min_similarity"},
		{"memory", "  stores: {memory: {default_similarity_threshold: 1.5}}", "default_similarity_threshold"},
		{"admission", "  model_catalog: {admission: {primary: {max_concurrency: 1, max_queue: -1}}}", "max_queue"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "config.yaml")
			raw := "version: v0.5\nglobal:\n  router: {config_source: kubernetes}\n" + tc.global + "\n"
			if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			//nolint:gosec // G204: runs the current Go test binary with a fixed test selector.
			cmd := exec.CommandContext(ctx, os.Args[0], "-test.run=^TestStartupRejectsInvalidKubernetesGlobals$")
			cmd.Env = append(os.Environ(), configPathEnv+"="+path)
			output, err := cmd.CombinedOutput()
			var exitErr *exec.ExitError
			if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
				t.Fatalf("startup loader must exit with code 1, got %v\n%s", err, output)
			}
			for _, want := range []string{"runtime_config_load_failed", tc.want} {
				if !strings.Contains(string(output), want) {
					t.Errorf("startup output must contain %q:\n%s", want, output)
				}
			}
		})
	}
}
