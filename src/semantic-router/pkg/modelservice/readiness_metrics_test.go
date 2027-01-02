package modelservice

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/runtimetest"
)

type probedRuntime struct {
	*runtimetest.Runtime
	url    string
	probes atomic.Int64
}

func newProbedRuntime(t *testing.T) *probedRuntime {
	t.Helper()
	r := &probedRuntime{Runtime: runtimetest.New(runtimetest.Model{ID: "worker", Repo: poolArtifact, ModelSHA256: strings.Repeat("a", 64)})}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		r.Handler().ServeHTTP(w, req)
		if req.URL.Path == "/health" {
			r.probes.Add(1)
		}
	}))
	t.Cleanup(server.Close)
	r.url = server.URL
	return r
}

func attachedAt(url string, timeoutMS int) config.ModelDeployment {
	return config.ModelDeployment{Provider: config.ModelRuntimeProvider, Endpoint: url, Model: "worker", TimeoutMs: timeoutMS}
}

func replicasAt(url string, timeoutMS int) config.ModelDeployment {
	return config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: poolArtifact, TimeoutMs: timeoutMS, Replicas: []config.ModelReplica{{Endpoint: url, Model: "worker"}}}
}

func readinessManager(t *testing.T) *Manager {
	t.Helper()
	manager := NewManager()
	t.Cleanup(func() { _ = manager.Shutdown(context.Background()) })
	return manager
}

func acquireOne(t *testing.T, manager *Manager, deployment config.ModelDeployment) (*Lease, *group) {
	t.Helper()
	lease, err := manager.AcquireDeployments(map[string]config.ModelDeployment{t.Name(): deployment})
	if err != nil {
		t.Fatal(err)
	}
	return lease, lease.groups[0]
}

func acquireReady(t *testing.T, manager *Manager, deployment config.ModelDeployment) (*Lease, *group) {
	t.Helper()
	lease, g := acquireOne(t, manager, deployment)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	if _, err := lease.Card(ctx, t.Name()); err != nil {
		t.Fatal(err)
	}
	return lease, g
}

func eventually(t *testing.T, what string, done func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); !done(); time.Sleep(5 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}

// probeAgain probes twice: the second starts only after the first refresh returned.
func (r *probedRuntime) probeAgain(t *testing.T, g *group) {
	t.Helper()
	for range 2 {
		seen := r.probes.Load()
		g.requestProbe()
		eventually(t, "a health probe", func() bool { return r.probes.Load() > seen })
	}
}

func replicaGauge(g *group) float64 {
	return testutil.ToFloat64(replicaReadyGauge.WithLabelValues(g.plan.logical, g.plan.replica))
}

// wantGauges must run before Statuses, which rewrites the deployment series.
func wantGauges(t *testing.T, when string, g *group, want float64) {
	t.Helper()
	replica, deployment := replicaGauge(g), testutil.ToFloat64(readyGauge.WithLabelValues(g.plan.logical))
	if replica != want || deployment != want {
		t.Fatalf("%s: replica ready = %v, deployment ready = %v, want %v", when, replica, deployment, want)
	}
}

func TestRetiredGroupKeepsItsReplacementReady(t *testing.T) {
	for name, declare := range map[string]func(string, int) config.ModelDeployment{"endpoint": attachedAt, "replicas": replicasAt} {
		t.Run(name, func(t *testing.T) {
			runtime, manager := newProbedRuntime(t), readinessManager(t)
			first, old := acquireReady(t, manager, declare(runtime.url, 1000))
			second, current := acquireReady(t, manager, declare(runtime.url, 2000))
			if old == current || old.plan.replica != current.plan.replica {
				t.Fatalf("want two groups of one replica: same group %t, replicas %s and %s", old == current, old.plan.replica, current.plan.replica)
			}
			wantGauges(t, "both ready", current, 1)

			_ = first.Close()
			wantGauges(t, "old group stopped", current, 1)
			runtime.probeAgain(t, current)
			wantGauges(t, "unchanged probe", current, 1)
			if status := second.Statuses()[0]; status.ReadyReplicas != 1 {
				t.Fatalf("inventory = %+v", status)
			}

			runtime.SetReady("worker", false)
			current.requestProbe()
			eventually(t, "the readiness loss", func() bool { return replicaGauge(current) == 0 })
			if status := second.Statuses()[0]; status.ReadyReplicas != 0 {
				t.Fatalf("inventory after the loss = %+v", status)
			}
			runtime.SetReady("worker", true)
			current.requestProbe()
			eventually(t, "the recovery", func() bool { return replicaGauge(current) == 1 })

			_ = second.Close()
			wantGauges(t, "last group stopped", current, 0)
		})
	}
}

func TestReadinessLossDuringOverlapIsReported(t *testing.T) {
	runtime, manager := newProbedRuntime(t), readinessManager(t)
	_, old := acquireReady(t, manager, attachedAt(runtime.url, 1000))
	_, current := acquireReady(t, manager, attachedAt(runtime.url, 2000))
	runtime.SetReady("worker", false)
	old.requestProbe()
	current.requestProbe()
	eventually(t, "both groups' readiness loss", func() bool { return !old.everyReady() && !current.everyReady() })
	eventually(t, "the gauge", func() bool { return replicaGauge(current) == 0 })
}

func TestStartingGroupKeepsTheServingOneReady(t *testing.T) {
	runtime, manager := newProbedRuntime(t), readinessManager(t)
	serving, old := acquireReady(t, manager, attachedAt(runtime.url, 1000))
	runtime.SetReady("worker", false) // the serving group polls too slowly to see it
	candidate, starting := acquireOne(t, manager, attachedAt(runtime.url, 2000))
	runtime.probeAgain(t, starting)
	wantGauges(t, "candidate starting", old, 1)
	_ = candidate.Close()
	wantGauges(t, "candidate dropped", old, 1)
	_ = serving.Close()
	wantGauges(t, "last group stopped", old, 0)
}

func TestMovedDeploymentStaysReadyWhenItsOldReplicaStops(t *testing.T) {
	from, to, manager := newProbedRuntime(t), newProbedRuntime(t), readinessManager(t)
	first, old := acquireReady(t, manager, attachedAt(from.url, 1000))
	_, current := acquireReady(t, manager, attachedAt(to.url, 1000))
	_ = first.Close()
	wantGauges(t, "old endpoint retired", current, 1)
	if got := replicaGauge(old); got != 0 {
		t.Fatalf("retired replica ready = %v, want 0", got)
	}
}

func TestSharedGroupStaysReadyUntilItsLastLease(t *testing.T) {
	runtime, manager := newProbedRuntime(t), readinessManager(t)
	first, old := acquireReady(t, manager, attachedAt(runtime.url, 1000))
	second, current := acquireReady(t, manager, attachedAt(runtime.url, 1000))
	if old != current {
		t.Fatal("an unchanged configuration started a second group")
	}
	_ = first.Close()
	wantGauges(t, "first lease closed", current, 1)
	_ = second.Close()
	wantGauges(t, "last lease closed", current, 0)
}

func TestShutdownClearsOverlappingReadiness(t *testing.T) {
	runtime, manager := newProbedRuntime(t), readinessManager(t)
	acquireReady(t, manager, attachedAt(runtime.url, 1000))
	_, current := acquireReady(t, manager, attachedAt(runtime.url, 2000))
	if err := manager.Shutdown(t.Context()); err != nil {
		t.Fatal(err)
	}
	wantGauges(t, "shutdown", current, 0)
}
