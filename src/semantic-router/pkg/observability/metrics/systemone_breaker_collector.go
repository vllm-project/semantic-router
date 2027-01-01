package metrics

import "github.com/prometheus/client_golang/prometheus"

// systemOneBreakerStates are the phases every observed deployment publishes,
// so a scrape always reports exactly one active state per deployment.
var systemOneBreakerStates = [...]string{"closed", "open", "half_open"}

type systemOneBreakerCollector struct {
	snapshot func() map[string]string
	desc     *prometheus.Desc
}

// NewSystemOneBreakerCollector exposes the circuit phase of each remote System
// One deployment used by custom-signal failover. It samples the serving router
// generation on every scrape, so reloads and new deployments need no update
// call, and a deployment that has never reached admission is absent rather
// than a guessed "closed".
func NewSystemOneBreakerCollector(snapshot func() map[string]string) prometheus.Collector {
	return &systemOneBreakerCollector{
		snapshot: snapshot,
		desc: prometheus.NewDesc(
			"sr_systemone_signal_breaker_state",
			"Current custom System One signal circuit breaker phase in the serving router generation; one active state is 1 and the others are 0.",
			[]string{"deployment", "state"}, nil,
		),
	}
}

func (c *systemOneBreakerCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.desc
}

func (c *systemOneBreakerCollector) Collect(ch chan<- prometheus.Metric) {
	for deployment, current := range c.snapshot() {
		for _, state := range systemOneBreakerStates {
			value := 0.0
			if state == current {
				value = 1
			}
			ch <- prometheus.MustNewConstMetric(c.desc, prometheus.GaugeValue, value, deployment, state)
		}
	}
}
