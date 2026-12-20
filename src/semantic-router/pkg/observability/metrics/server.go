package metrics

import (
	"net/http"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

// NewServeMux returns a mux serving only the Prometheus scrape endpoint.
//
// The metrics listener deliberately avoids http.DefaultServeMux: packages such
// as net/http/pprof register handlers there from their init functions, which
// would otherwise expose debug endpoints on the metrics port.
//
// Optional collectors are sampled alongside the process registry on every
// scrape. They live in a private registry so a caller can supply a fresh
// snapshot collector for each server without colliding with the default one.
func NewServeMux(collectors ...prometheus.Collector) *http.ServeMux {
	mux := http.NewServeMux()
	mux.Handle("/metrics", scrapeHandler(collectors))
	return mux
}

func scrapeHandler(collectors []prometheus.Collector) http.Handler {
	if len(collectors) == 0 {
		return promhttp.Handler()
	}
	registry := prometheus.NewRegistry()
	registry.MustRegister(collectors...)
	gatherer := prometheus.Gatherers{prometheus.DefaultGatherer, registry}
	return promhttp.InstrumentMetricHandler(prometheus.DefaultRegisterer, promhttp.HandlerFor(gatherer, promhttp.HandlerOpts{}))
}
