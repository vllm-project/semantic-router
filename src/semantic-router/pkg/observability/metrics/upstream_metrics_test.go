package metrics

import (
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
)

// countSeries counts the series of vec that carry every label in want,
// without creating any as WithLabelValues would.
func countSeries(t *testing.T, vec prometheus.Collector, want prometheus.Labels) int {
	t.Helper()
	ch := make(chan prometheus.Metric)
	go func() { vec.Collect(ch); close(ch) }()
	count := 0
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
		if matched == len(want) {
			count++
		}
	}
	return count
}

func TestDeleteUpstreamEndpointDropsOnlyThatEndpoint(t *testing.T) {
	cluster, other := t.Name(), t.Name()+"-other"
	for _, target := range []struct{ cluster, endpoint string }{
		{cluster, "gone"}, {cluster, "stays"}, {other, "gone"},
	} {
		RecordUpstreamAttempt(target.cluster, target.endpoint, "2xx", 0.1)
		AddUpstreamActiveRequests(target.cluster, target.endpoint, 1)
		RecordUpstreamStream(target.cluster, target.endpoint, "complete")
		SetUpstreamEndpointHealthy(target.cluster, target.endpoint, true)
		RecordUpstreamEjection(target.cluster, target.endpoint, "consecutive_5xx")
		RecordUpstreamHealthCheck(target.cluster, target.endpoint, "success")
	}
	RecordUpstreamRequest(cluster, "2xx")
	SetUpstreamClusterPanic(cluster, false)
	DeleteUpstreamEndpoint(cluster, "gone")
	for name, vec := range map[string]prometheus.Collector{
		"attempts": UpstreamAttemptsTotal, "duration": UpstreamAttemptDuration,
		"active": UpstreamActiveRequests, "streams": UpstreamStreamsTotal,
		"healthy": UpstreamEndpointHealthy, "ejections": UpstreamEjectionsTotal,
		"health_checks": UpstreamHealthChecksTotal,
	} {
		if got := countSeries(t, vec, prometheus.Labels{"cluster": cluster, "endpoint": "gone"}); got != 0 {
			t.Errorf("%s kept %d series of the deleted endpoint", name, got)
		}
		if got := countSeries(t, vec, prometheus.Labels{"cluster": cluster, "endpoint": "stays"}); got != 1 {
			t.Errorf("%s has %d series of the other endpoint, want 1", name, got)
		}
		if got := countSeries(t, vec, prometheus.Labels{"cluster": other, "endpoint": "gone"}); got != 1 {
			t.Errorf("%s has %d series of the same endpoint name in another cluster, want 1", name, got)
		}
	}
	for name, vec := range map[string]prometheus.Collector{
		"requests": UpstreamRequestsTotal, "panic": UpstreamClusterPanic,
	} {
		if got := countSeries(t, vec, prometheus.Labels{"cluster": cluster}); got != 1 {
			t.Errorf("%s has %d series of the cluster, want 1", name, got)
		}
	}
	DeleteUpstreamCluster(cluster)
	DeleteUpstreamCluster(other)
}
