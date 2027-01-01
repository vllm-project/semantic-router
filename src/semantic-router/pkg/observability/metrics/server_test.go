package metrics

import (
	"net/http"
	"net/http/httptest"
	// Imported for its side effect: net/http/pprof registers the debug
	// endpoints on http.DefaultServeMux, which is exactly the leak the metrics
	// mux must not inherit.
	_ "net/http/pprof"
	"strings"
	"testing"
)

func TestMetricsServeMuxDoesNotExposeProfiling(t *testing.T) {
	// Guards against the assertion below passing vacuously: it is only a
	// regression test while the default mux really does carry pprof.
	defaultRecorder := httptest.NewRecorder()
	http.DefaultServeMux.ServeHTTP(defaultRecorder, httptest.NewRequest(http.MethodGet, "/debug/pprof/", nil))
	if defaultRecorder.Code == http.StatusNotFound {
		t.Fatal("net/http/pprof did not register on http.DefaultServeMux; the leak this test guards can no longer occur")
	}

	for _, path := range []string{"/debug/pprof/", "/debug/pprof/heap", "/debug/pprof/profile"} {
		recorder := httptest.NewRecorder()
		NewServeMux().ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, path, nil))

		if recorder.Code != http.StatusNotFound {
			t.Fatalf("GET %s on the metrics mux returned %d, want %d", path, recorder.Code, http.StatusNotFound)
		}
	}
}

func TestMetricsServeMuxSamplesCurrentBreakerStates(t *testing.T) {
	states := map[string]string{"primary": "open"}
	mux := NewServeMux(NewSystemOneBreakerCollector(func() map[string]string { return states }))
	scrape := func() string {
		recorder := httptest.NewRecorder()
		mux.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/metrics", nil))
		if recorder.Code != http.StatusOK {
			t.Fatalf("metrics status = %d", recorder.Code)
		}
		return recorder.Body.String()
	}

	body := scrape()
	for _, want := range []string{
		`sr_systemone_signal_breaker_state{deployment="primary",state="open"} 1`,
		`sr_systemone_signal_breaker_state{deployment="primary",state="closed"} 0`,
		`sr_systemone_signal_breaker_state{deployment="primary",state="half_open"} 0`,
	} {
		if !strings.Contains(body, want) {
			t.Fatalf("scrape did not report %q:\n%s", want, body)
		}
	}

	// A later scrape reflects the serving generation, not a stale cache: a
	// deployment that disappears must not keep reporting.
	states = map[string]string{"replacement": "half_open"}
	body = scrape()
	if strings.Contains(body, `sr_systemone_signal_breaker_state{deployment="primary"`) {
		t.Fatalf("scrape kept the previous deployment series:\n%s", body)
	}
	if !strings.Contains(body, `sr_systemone_signal_breaker_state{deployment="replacement",state="half_open"} 1`) {
		t.Fatalf("scrape did not report the replacement deployment:\n%s", body)
	}
}

func TestMetricsServeMuxReportsNoBreakerSeriesBeforeAdmission(t *testing.T) {
	mux := NewServeMux(NewSystemOneBreakerCollector(func() map[string]string { return nil }))
	recorder := httptest.NewRecorder()
	mux.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if recorder.Code != http.StatusOK {
		t.Fatalf("metrics status = %d", recorder.Code)
	}
	if strings.Contains(recorder.Body.String(), "sr_systemone_signal_breaker_state") {
		t.Fatal("an unobserved deployment must not publish a breaker state")
	}
}
