package upstream

import (
	"io"
	"math/rand/v2"
	"net/http"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// detachedCluster builds a cluster on a manual clock without any network.
func detachedCluster(t *testing.T, spec ClusterSpec, clock Clock) *cluster {
	t.Helper()
	c := newCluster(spec, newShared(newPoolRegistry(nil, nil)), globalRand{}, clock)
	c.retain()
	c.start()
	t.Cleanup(c.release)
	return c
}

func endpointSpecs(names ...string) []EndpointSpec {
	specs := make([]EndpointSpec, len(names))
	for i, name := range names {
		specs[i] = EndpointSpec{Name: name, Scheme: "http", Host: "10.0.0.1", Port: 8000 + i, Weight: 1}
	}
	return specs
}

func inRotation(c *cluster) string {
	var names string
	for _, ep := range c.hosts.Load().hosts {
		names += ep.spec.Name
	}
	return names
}

func observeN(c *cluster, name string, code, n int) {
	for _, ep := range c.endpoints {
		if ep.spec.Name == name {
			for range n {
				c.observe(ep, code)
			}
		}
	}
}

func TestOutlierEjectsAfterConsecutiveFailuresUpToTheCap(t *testing.T) {
	spec := ClusterSpec{
		Name: "outlier-consecutive", Endpoints: endpointSpecs("a", "b", "c", "d"), LBPolicy: LBRoundRobin,
		Outlier: &OutlierSpec{Consecutive5xx: 3, MaxEjectionPercent: 50},
	}
	c := detachedCluster(t, spec, newManualClock())

	observeN(c, "a", 500, 2)
	observeN(c, "a", 200, 1)
	observeN(c, "a", 503, 2)
	if inRotation(c) != "abcd" {
		t.Fatalf("a success between failures must reset the count; rotation = %s", inRotation(c))
	}
	observeN(c, "a", 503, 1)
	if inRotation(c) != "bcd" {
		t.Fatalf("three failures in a row must eject a; rotation = %s", inRotation(c))
	}
	// Local failures count as Envoy records them: 503 for a broken
	// connection, 504 for a timeout.
	connect, _ := outlierCode(&Error{Kind: KindConnectFailure})
	timeout, _ := outlierCode(&Error{Kind: KindTimeout, Stage: StagePerTry})
	observeN(c, "b", connect, 2)
	observeN(c, "b", timeout, 1)
	if inRotation(c) != "cd" {
		t.Fatalf("local failures must eject b; rotation = %s", inRotation(c))
	}
	observeN(c, "c", 500, 3)
	if inRotation(c) != "cd" {
		t.Fatalf("a third ejection would exceed 50%%; rotation = %s", inRotation(c))
	}
	got := testutil.ToFloat64(metrics.UpstreamEjectionsTotal.WithLabelValues("outlier-consecutive", "a", "consecutive_5xx"))
	if got != 1 {
		t.Fatalf("ejection metric = %v, want 1", got)
	}
}

func TestOutlierFailuresThatSayNothingAboutTheEndpointAreNotCharged(t *testing.T) {
	for _, failure := range []*Error{
		nil,
		{Kind: KindTimeout, Stage: StageIdle},
		{Kind: KindCanceled},
		{Kind: KindOverflow},
		{Kind: KindClosed},
	} {
		if _, charged := outlierCode(failure); charged {
			t.Fatalf("%v was charged to the endpoint", failure)
		}
	}
}

func TestOutlierEjectionTimeBacksOffAndRecovers(t *testing.T) {
	clock := newManualClock()
	spec := ClusterSpec{
		Name: "outlier-backoff", Endpoints: endpointSpecs("a", "b"), LBPolicy: LBRoundRobin,
		Outlier: &OutlierSpec{Consecutive5xx: 3, BaseEjectionTime: 30 * time.Second},
	}
	c := detachedCluster(t, spec, clock)
	a := c.endpoints[0]

	observeN(c, "a", 500, 3)
	clock.Advance(20 * time.Second)
	if inRotation(c) != "b" {
		t.Fatalf("a returned before its base ejection time; rotation = %s", inRotation(c))
	}
	clock.Advance(10 * time.Second)
	if inRotation(c) != "ab" {
		t.Fatalf("a did not return at the sweep after 30s; rotation = %s", inRotation(c))
	}
	// Ejected again at once: twice the base time, so the sweep at +60s.
	observeN(c, "a", 500, 3)
	clock.Advance(50 * time.Second)
	if inRotation(c) != "b" {
		t.Fatalf("a returned before 60s; rotation = %s", inRotation(c))
	}
	clock.Advance(10 * time.Second)
	if inRotation(c) != "ab" || a.outlier.backoff != 2 {
		t.Fatalf("rotation = %s backoff = %d, want ab and 2", inRotation(c), a.outlier.backoff)
	}
	// Each interval in rotation takes one step off the back-off.
	clock.Advance(20 * time.Second)
	if a.outlier.backoff != 0 {
		t.Fatalf("backoff = %d after two healthy intervals, want 0", a.outlier.backoff)
	}
}

func TestOutlierSuccessRateEjectsTheStatisticalOutlier(t *testing.T) {
	clock := newManualClock()
	spec := ClusterSpec{
		Name: "outlier-success-rate", Endpoints: endpointSpecs("a", "b", "c", "d", "e", "f"), LBPolicy: LBRoundRobin,
		Outlier: &OutlierSpec{Consecutive5xx: 1000},
	}
	c := detachedCluster(t, spec, clock)
	// Envoy's own example: rates {50, 100, 100, 100, 100} give mean 90, stdev
	// 20 and a threshold of 52. f saw too few requests to be judged.
	for _, name := range []string{"b", "c", "d", "e"} {
		observeN(c, name, 200, 100)
	}
	observeN(c, "a", 200, 50)
	observeN(c, "a", 500, 50)
	observeN(c, "f", 500, 99)
	clock.Advance(10 * time.Second)
	if inRotation(c) != "bcdef" {
		t.Fatalf("rotation = %s, want a ejected for its success rate", inRotation(c))
	}
}

func TestPanicThresholdBalancesOverEveryEndpoint(t *testing.T) {
	c := detachedCluster(t, ClusterSpec{Name: "panic", Endpoints: endpointSpecs("a", "b", "c", "d"), LBPolicy: LBRoundRobin},
		newManualClock())
	setFailed := func(names ...string) {
		c.mu.Lock()
		defer c.mu.Unlock()
		for _, ep := range c.endpoints {
			ep.health.failed = false
			for _, name := range names {
				ep.health.failed = ep.health.failed || ep.spec.Name == name
			}
		}
		c.refreshHostsLocked()
	}
	setFailed("a", "b")
	if inRotation(c) != "cd" {
		t.Fatalf("half healthy is not below the threshold; rotation = %s", inRotation(c))
	}
	setFailed("a", "b", "c")
	if inRotation(c) != "abcd" {
		t.Fatalf("below half healthy the cluster must balance over all; rotation = %s", inRotation(c))
	}
	if testutil.ToFloat64(metrics.UpstreamClusterPanic.WithLabelValues("panic")) != 1 {
		t.Fatal("panic gauge not set")
	}
}

func TestDoEjectsAFailingEndpointAndRoutesAround(t *testing.T) {
	failing := endpointOf(t, "failing", backend(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	healthy := endpointOf(t, "healthy", backend(t, func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, "ok")
	}))
	spec := clusterOf("eject-e2e", failing, healthy)
	spec.Outlier = &OutlierSpec{Consecutive5xx: 2}
	clock := newManualClock()
	set := newSet(t, Options{Clock: clock, Rand: rand.New(rand.NewPCG(5, 6))}, spec)

	served := map[string]int{}
	for range 8 {
		resp, err := set.Do(t.Context(), post("eject-e2e"))
		if err != nil {
			t.Fatal(err)
		}
		_, _ = readAll(t, resp)
		served[resp.Endpoint.Name]++
	}
	// Round robin alternates until the second 503 ejects the failing one.
	if served["failing"] != 2 || served["healthy"] != 6 {
		t.Fatalf("served = %v, want the failing endpoint ejected after two 503s", served)
	}
	clock.Advance(30 * time.Second)
	if inRotation(set.clusters["eject-e2e"]) != "failinghealthy" {
		t.Fatal("the ejected endpoint did not return after the base ejection time")
	}
}

func TestFallbackDeadlineCountsFailedCandidateOnceForOutlierDetection(t *testing.T) {
	failing := endpointOf(t, "failing", backend(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = io.WriteString(w, "failed")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
	}))
	spec := clusterOf("fallback-eject", failing)
	spec.Outlier = &OutlierSpec{Consecutive5xx: 3}
	set := newSet(t, Options{Clock: newManualClock()}, spec)
	req := post(spec.Name)
	req.ResponseStartDeadline = time.Now().Add(500 * time.Millisecond)
	resp, err := set.do(t.Context(), req, true)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable || resp.Local != nil {
		t.Fatalf("status = %d, local = %v, want the upstream 503", resp.StatusCode, resp.Local)
	}
	c := set.clusters[spec.Name]
	c.mu.Lock()
	got := c.endpoints[0].outlier.consecutive5xx
	c.mu.Unlock()
	if got != 1 {
		t.Fatalf("consecutive 5xx = %d, want one observation for the 503", got)
	}
}

// TestOutlierEjectsAtLeastOneEndpointBelowThePercentageCap covers the standalone
// gateway's rule that the first ejection is allowed below the percentage cap.
// Envoy 1.35 only does this when always_eject_one_host is enabled (default
// false), so do not "fix" this back to Envoy parity.
func TestOutlierEjectsAtLeastOneEndpointBelowThePercentageCap(t *testing.T) {
	spec := ClusterSpec{
		Name: "outlier-at-least-one", Endpoints: endpointSpecs("a", "b"), LBPolicy: LBRoundRobin,
		Outlier: &OutlierSpec{Consecutive5xx: 1, MaxEjectionPercent: 10},
	}
	c := detachedCluster(t, spec, newManualClock())

	// One failure on a: 1/2 = 50% exceeds the 10% cap, but the first ejection
	// is always allowed.
	observeN(c, "a", 500, 1)
	if inRotation(c) != "b" {
		t.Fatalf("the first ejection must be allowed below the cap; rotation = %s", inRotation(c))
	}

	// The cap still keeps the second endpoint in rotation: 2/2 = 100% > 10%.
	observeN(c, "b", 500, 1)
	if inRotation(c) != "b" {
		t.Fatalf("the cap must keep the second endpoint in rotation; rotation = %s", inRotation(c))
	}
}

// The success-rate path shares ejectLocked's first-ejection carve-out: with
// the default minimum of five judged endpoints and a cap below 1/5 = 20%, the
// statistical outlier is still ejected instead of leaving every endpoint in
// rotation.
func TestOutlierSuccessRateEjectsTheFirstEndpointBelowThePercentageCap(t *testing.T) {
	clock := newManualClock()
	spec := ClusterSpec{
		Name: "outlier-success-rate-first", Endpoints: endpointSpecs("a", "b", "c", "d", "e"), LBPolicy: LBRoundRobin,
		Outlier: &OutlierSpec{Consecutive5xx: 1000, MaxEjectionPercent: 10},
	}
	c := detachedCluster(t, spec, clock)
	// a..d are healthy and e fails every request: rates {100,100,100,100,0}
	// give mean 80, stdev 40 and threshold 4, so e is the statistical outlier.
	// Ejecting it is 1/5 = 20% > 10%, but the first ejection is always allowed.
	for _, name := range []string{"a", "b", "c", "d"} {
		observeN(c, name, 200, 100)
	}
	observeN(c, "e", 500, 100)
	clock.Advance(10 * time.Second)
	if inRotation(c) != "abcd" {
		t.Fatalf("the first success-rate ejection must be allowed below the cap; rotation = %s", inRotation(c))
	}
}

func TestDoCountsOneOutlierSamplePerFailedAttempt(t *testing.T) {
	for _, tc := range []struct {
		name, length string
	}{
		{"complete 503", "3"},
		{"truncated 503", "10"},
		{"reset before headers", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			failing := backend(t, func(w http.ResponseWriter, _ *http.Request) {
				if tc.length == "" {
					hijackAndClose(w)
					return
				}
				w.Header().Set("Content-Length", tc.length)
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = io.WriteString(w, "bad")
			})
			healthy := backend(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })
			spec := clusterOf("samples", endpointOf(t, "a", failing), endpointOf(t, "b", healthy))
			spec.Outlier = &OutlierSpec{Consecutive5xx: 2, MaxEjectionPercent: 50}
			set := newSet(t, Options{Clock: newManualClock()}, spec)
			c := set.clusters[spec.Name]

			// Round robin reaches the failing endpoint twice in four calls.
			failures := 0
			for range 4 {
				resp, err := set.Do(t.Context(), withTimeouts(post(spec.Name), Timeouts{}))
				if err != nil {
					t.Fatal(err)
				}
				body, readErr := readAll(t, resp)
				if resp.StatusCode == http.StatusOK {
					continue
				}
				failures++
				switch tc.length {
				case "":
					if resp.Local == nil || resp.Local.Kind != KindReset {
						t.Fatalf("local reply = %v, want reset", resp.Local)
					}
				case "10":
					if body != "bad" || KindOf(readErr) != KindReset {
						t.Fatalf("truncated body = %q, err = %v", body, readErr)
					}
				default:
					if body != "bad" || readErr != nil {
						t.Fatalf("complete body = %q, err = %v", body, readErr)
					}
				}
				if got := c.endpoints[0].outlier.current.total; got != failures {
					t.Fatalf("%d failure(s) produced %d samples", failures, got)
				}
				if failures == 1 && inRotation(c) != "ab" {
					t.Fatal("first failure ejected the endpoint")
				}
			}
			if failures != 2 || inRotation(c) != "b" {
				t.Fatalf("failures = %d, rotation = %q, want two failures and only b", failures, inRotation(c))
			}
		})
	}
}

func TestDoCountsResetsAfterSuccessfulHeaders(t *testing.T) {
	server := backend(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", "10")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, "part")
	})
	spec := clusterOf("broken-streams", endpointOf(t, "a", server))
	spec.Outlier = &OutlierSpec{Consecutive5xx: 2}
	set := newSet(t, Options{Clock: newManualClock()}, spec)

	// Both 200s arrive before either read fails, as when a backend dies
	// with several streams in flight.
	var streams [2]*Response
	for i := range streams {
		resp, err := set.Do(t.Context(), withTimeouts(post(spec.Name), Timeouts{}))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resp.Body.Close() })
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		streams[i] = resp
	}
	for _, resp := range streams {
		if body, err := io.ReadAll(resp.Body); string(body) != "part" || KindOf(err) != KindReset {
			t.Fatalf("body = %q, err = %v, want a partial body and reset", body, err)
		}
	}
	state := set.clusters[spec.Name].endpoints[0].outlier
	if state.current != (requestTally{total: 4, success: 2}) || !state.ejected {
		t.Fatalf("tally = %+v, ejected = %v, want two 200s and two resets with ejection", state.current, state.ejected)
	}
}
