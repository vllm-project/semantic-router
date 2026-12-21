package upstream

import (
	"context"
	"errors"
	"io"
	"net/http"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func errorsAs[T error](err error, target *T) bool { return errors.As(err, target) }

// endpointSeries are the endpoint-labelled metrics that traffic and health
// checks write.
var endpointSeries = map[string]prometheus.Collector{
	"attempts":      metrics.UpstreamAttemptsTotal,
	"duration":      metrics.UpstreamAttemptDuration,
	"active":        metrics.UpstreamActiveRequests,
	"streams":       metrics.UpstreamStreamsTotal,
	"healthy":       metrics.UpstreamEndpointHealthy,
	"health_checks": metrics.UpstreamHealthChecksTotal,
}

// hasSeries reports whether vec holds a series carrying every label in want.
// Unlike WithLabelValues, it does not create the series it looks for.
func hasSeries(t *testing.T, vec prometheus.Collector, want prometheus.Labels) bool {
	t.Helper()
	ch := make(chan prometheus.Metric)
	go func() { vec.Collect(ch); close(ch) }()
	found := false
	for m := range ch {
		var series dto.Metric
		if err := m.Write(&series); err != nil {
			t.Error(err)
			continue
		}
		matched := 0
		for _, pair := range series.GetLabel() {
			if value, ok := want[pair.GetName()]; ok && value == pair.GetValue() {
				matched++
			}
		}
		found = found || matched == len(want)
	}
	return found
}

func TestRebuildDropsTheSeriesOfARemovedEndpoint(t *testing.T) {
	server := newSwitchable(http.StatusOK)
	kept := endpointOf(t, "kept", backend(t, server.handler))
	removed := endpointOf(t, "removed", backend(t, server.handler))
	clock := newManualClock()
	old := newSet(t, Options{Clock: clock}, healthChecked("shrunk", kept, removed))
	clock.Advance(0)
	served := map[string]bool{}
	for range 4 {
		resp, err := old.Do(t.Context(), post("shrunk"))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := readAll(t, resp); err != nil {
			t.Fatal(err)
		}
		served[resp.Endpoint.Name] = true
	}
	if !served["kept"] || !served["removed"] {
		t.Fatalf("served %v, want both endpoints", served)
	}
	keptLabels := prometheus.Labels{"cluster": "shrunk", "endpoint": "kept"}
	removedLabels := prometheus.Labels{"cluster": "shrunk", "endpoint": "removed"}

	next := newSet(t, Options{Previous: old, Clock: clock}, healthChecked("shrunk", kept))
	clock.Advance(0)
	// The old Set still serves the removed endpoint until it closes.
	if !hasSeries(t, metrics.UpstreamEndpointHealthy, removedLabels) {
		t.Fatal("the removed endpoint's series went away while the old Set still served it")
	}
	if err := old.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	for name, vec := range endpointSeries {
		if hasSeries(t, vec, removedLabels) {
			t.Errorf("%s still has a series for the removed endpoint", name)
		}
		if !hasSeries(t, vec, keptLabels) {
			t.Errorf("%s lost the series of the kept endpoint", name)
		}
	}
	if got := testutil.ToFloat64(metrics.UpstreamEndpointHealthy.With(keptLabels)); got != 1 {
		t.Fatalf("kept endpoint healthy = %v, want 1", got)
	}

	// Removing the cluster itself drops the kept endpoint's series too.
	newSet(t, Options{Previous: next, Clock: clock})
	if err := next.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	for name, vec := range endpointSeries {
		if hasSeries(t, vec, prometheus.Labels{"cluster": "shrunk"}) {
			t.Errorf("%s still has a series for the removed cluster", name)
		}
	}
}

func TestRebuildKeepsTheSeriesOfAnEndpointANewerSetStillHas(t *testing.T) {
	specs := endpointSpecs("a", "b")
	first := newSet(t, Options{}, clusterOf("recreated", specs...))
	second := newSet(t, Options{Previous: first}, clusterOf("recreated", specs[0]))
	newSet(t, Options{Previous: second}, clusterOf("recreated", specs...))

	recreated := prometheus.Labels{"cluster": "recreated", "endpoint": "b"}
	for _, set := range []*Set{first, second} {
		if err := set.Close(t.Context()); err != nil {
			t.Fatal(err)
		}
		if !hasSeries(t, metrics.UpstreamEndpointHealthy, recreated) {
			t.Fatal("an endpoint the newest Set serves lost its series when an older Set closed")
		}
	}
}

// streamingEndpoint answers with one event, then holds the stream open until
// the client goes away.
func streamingEndpoint(t *testing.T) EndpointSpec {
	return endpointOf(t, "streaming", backend(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "data: 1\n\n")
		w.(http.Flusher).Flush()
		awaitDisconnect(r)
	}))
}

// closeAtDeadline closes s with a deadline that has already passed while a
// stream is in flight, so the Close cuts the stream off at once.
func closeAtDeadline(t *testing.T, s *Set) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 0)
	defer cancel()
	if err := s.Close(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Close = %v, want the drain deadline", err)
	}
}

// A Close that reaches its deadline cuts off a stream the old Set still
// serves, and the attempt ends only when the caller finishes reading. That
// late end must not bring back series the Close dropped, and must still
// settle series a newer Set keeps.
func TestAForcedCloseLeavesDroppedSeriesDroppedAndSettlesKeptOnes(t *testing.T) {
	for _, tc := range []struct {
		name string
		// next is the cluster the newer Set serves in place of the old one.
		next    func(name string, streaming, other EndpointSpec) ClusterSpec
		dropped bool
	}{
		{"removed endpoint", func(name string, _, other EndpointSpec) ClusterSpec {
			return clusterOf(name, other)
		}, true},
		{"kept endpoint", func(name string, streaming, other EndpointSpec) ClusterSpec {
			return clusterOf(name, streaming, other)
		}, false},
		{"removed model", func(name string, _, other EndpointSpec) ClusterSpec {
			return clusterOf(name+"-renamed", other)
		}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := t.Name()
			// No request reaches other, so it needs no server.
			streaming, other := streamingEndpoint(t), endpointSpecs("other")[0]
			old := newSet(t, Options{}, clusterOf(name, streaming))
			resp, err := old.Do(t.Context(), post(name))
			if err != nil {
				t.Fatal(err)
			}
			newSet(t, Options{Previous: old}, tc.next(name, streaming, other))
			closeAtDeadline(t, old)
			_, _ = readAll(t, resp)

			labels := prometheus.Labels{"cluster": name, "endpoint": "streaming"}
			if tc.dropped {
				for metric, vec := range endpointSeries {
					if hasSeries(t, vec, labels) {
						t.Errorf("%s came back after the forced Close dropped it", metric)
					}
				}
				return
			}
			if got := testutil.ToFloat64(metrics.UpstreamActiveRequests.With(labels)); got != 0 {
				t.Errorf("active requests = %v after the stream ended, want 0", got)
			}
		})
	}
}

// The cut-off stream can outlive the next Set as well: here a third Set drops
// the endpoint, or the whole model, while the first Set's stream still runs.
// The stream's late writes must come before that drop, not after it.
func TestALateStreamWritesBeforeALaterSetDropsItsSeries(t *testing.T) {
	for _, tc := range []struct {
		name  string
		third func(name string, other EndpointSpec) ClusterSpec
	}{
		{"endpoint", func(name string, other EndpointSpec) ClusterSpec { return clusterOf(name, other) }},
		{"model", func(name string, other EndpointSpec) ClusterSpec { return clusterOf(name+"-renamed", other) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			name := t.Name()
			// No request reaches other, so it needs no server.
			streaming, other := streamingEndpoint(t), endpointSpecs("other")[0]
			first := newSet(t, Options{}, clusterOf(name, streaming))
			resp, err := first.Do(t.Context(), post(name))
			if err != nil {
				t.Fatal(err)
			}
			second := newSet(t, Options{Previous: first}, clusterOf(name, streaming, other))
			closeAtDeadline(t, first)
			newSet(t, Options{Previous: second}, tc.third(name, other))
			if err := second.Close(t.Context()); err != nil {
				t.Fatal(err)
			}
			_, _ = readAll(t, resp)

			labels := prometheus.Labels{"cluster": name, "endpoint": "streaming"}
			for metric, vec := range endpointSeries {
				if hasSeries(t, vec, labels) {
					t.Errorf("%s came back after the third Set dropped it", metric)
				}
			}
		})
	}
}

// A fourth Set adds the endpoint back while the first Set's stream still
// runs. That stream's late end must leave the new stream's gauge alone.
func TestALateStreamLeavesAReAddedEndpointsGaugeAlone(t *testing.T) {
	name := t.Name()
	// No request reaches other, so it needs no server.
	streaming, other := streamingEndpoint(t), endpointSpecs("other")[0]
	first := newSet(t, Options{}, clusterOf(name, streaming))
	old, err := first.Do(t.Context(), post(name))
	if err != nil {
		t.Fatal(err)
	}
	second := newSet(t, Options{Previous: first}, clusterOf(name, streaming, other))
	closeAtDeadline(t, first)
	third := newSet(t, Options{Previous: second}, clusterOf(name, other))
	if err = second.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	fourth := newSet(t, Options{Previous: third}, clusterOf(name, streaming))
	if err = third.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	current, err := fourth.Do(t.Context(), post(name))
	if err != nil {
		t.Fatal(err)
	}

	labels := prometheus.Labels{"cluster": name, "endpoint": "streaming"}
	_, _ = readAll(t, old)
	if got := testutil.ToFloat64(metrics.UpstreamActiveRequests.With(labels)); got != 1 {
		t.Errorf("active requests = %v with the fourth Set's stream in flight, want 1", got)
	}
	_ = current.Body.Close()
	if got := testutil.ToFloat64(metrics.UpstreamActiveRequests.With(labels)); got != 0 {
		t.Errorf("active requests = %v after every stream ended, want 0", got)
	}
}

func TestNewReusesUnchangedClustersAndSharesPools(t *testing.T) {
	server := backend(t, func(w http.ResponseWriter, r *http.Request) { _, _ = io.WriteString(w, "ok") })
	ep := endpointOf(t, "e", server)
	old := newSet(t, Options{}, clusterOf("kept", ep), clusterOf("changed", ep), clusterOf("removed", ep))

	changed := clusterOf("changed", ep)
	changed.Endpoints[0].Weight = 5
	next := newSet(t, Options{Previous: old}, clusterOf("kept", ep), changed, clusterOf("added", ep))

	if next.clusters["kept"] != old.clusters["kept"] {
		t.Fatal("an unchanged cluster was rebuilt")
	}
	if next.clusters["changed"] == old.clusters["changed"] {
		t.Fatal("a changed cluster was reused")
	}
	if next.clusters["added"].pool != old.clusters["kept"].pool {
		t.Fatal("a cluster in the same security domain did not share the connection pool")
	}
	if err := old.Close(t.Context()); err != nil {
		t.Fatal(err)
	}
	// The adopted cluster keeps serving after the old Set is gone.
	resp, err := next.Do(t.Context(), post("kept"))
	if err != nil {
		t.Fatal(err)
	}
	if body, _ := readAll(t, resp); body != "ok" {
		t.Fatalf("body = %q", body)
	}
	if _, err := old.Do(t.Context(), post("kept")); KindOf(err) != KindClosed {
		t.Fatalf("closed set answered: %v", err)
	}
}

func TestCloseDrainsInFlightStreams(t *testing.T) {
	release := make(chan struct{})
	server := backend(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "data: 1\n\n")
		w.(http.Flusher).Flush()
		<-release
		_, _ = io.WriteString(w, "data: 2\n\n")
	})
	set := newSet(t, Options{}, clusterOf("drain", endpointOf(t, "e", server)))
	resp, err := set.Do(t.Context(), post("drain"))
	if err != nil {
		t.Fatal(err)
	}
	closed := make(chan error, 1)
	go func() { closed <- set.Close(context.Background()) }()
	select {
	case err := <-closed:
		t.Fatalf("Close returned %v with a stream in flight", err)
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	if body, err := readAll(t, resp); err != nil || body != "data: 1\n\ndata: 2\n\n" {
		t.Fatalf("drained stream = %q, err = %v", body, err)
	}
	if err := <-closed; err != nil {
		t.Fatalf("Close: %v", err)
	}
}

func TestCloseAbortsStreamsLeftAfterItsDeadline(t *testing.T) {
	server := backend(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "data: 1\n\n")
		w.(http.Flusher).Flush()
		awaitDisconnect(r)
	})
	set := newSet(t, Options{}, clusterOf("abort", endpointOf(t, "e", server)))
	resp, err := set.Do(t.Context(), post("abort"))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	if closeErr := set.Close(ctx); !errors.Is(closeErr, context.DeadlineExceeded) {
		t.Fatalf("Close = %v, want the drain deadline", closeErr)
	}
	_, err = readAll(t, resp)
	if KindOf(err) != KindClosed {
		t.Fatalf("read after a forced close = %v, want %s", err, KindClosed)
	}
}
