package vllmrouter

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

func TestVLLMRouterHealthyReplicaAggregation(t *testing.T) {
	fixture := `{"workers":[
	{"url":"a1","model_id":"a","worker_type":"regular","is_healthy":true,"load":4,"cost":100},
	{"url":"a2","model_id":"a","worker_type":"regular","is_healthy":true,"load":2},
	{"url":"a3","model_id":"a","worker_type":"regular","is_healthy":false,"load":500},
	{"url":"b1","model_id":"b","worker_type":"regular","is_healthy":false,"load":1},
	{"url":"d1","model_id":"pd","worker_type":"decode","is_healthy":true,"load":9}
	],"stats":{"ignored":"forward compatible"}}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/prefix/workers" || r.Header.Get("Authorization") != "Bearer private" {
			t.Error("wrong transport contract")
		}
		fmt.Fprint(w, fixture)
	}))
	defer server.Close()
	t.Setenv("TEST_METRICS_TOKEN", "private")
	source := &VLLMRouter{URL: server.URL + "/prefix/", TokenEnv: "TEST_METRICS_TOKEN", Client: server.Client()}
	got, err := source.Snapshot(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if got.Models["a"] != (runtimemetrics.Model{HealthyReplicas: 2, Inflight: 506, Load: 3}) {
		t.Fatalf("wrong aggregate: %+v", got.Models)
	}
	if got.Models["b"].HealthyReplicas != 0 || got.Models["pd"].HealthyPool || len(got.Models) != 3 {
		t.Fatalf("wrong health/PD handling: %+v", got.Models)
	}
}

func TestVLLMRouterMarksCompleteHealthyPDPoolWithoutRegularLoad(t *testing.T) {
	got, err := decodeWorkers([]byte(`{"workers":[
		{"url":"p","model_id":"m","worker_type":"prefill","is_healthy":true,"load":12},
		{"url":"d","model_id":"m","worker_type":"decode","is_healthy":true,"load":7}
	]}`), time.Now())
	if err != nil {
		t.Fatal(err)
	}
	if got.Models["m"] != (runtimemetrics.Model{HealthyPool: true}) {
		t.Fatalf("PD pool was not represented without regular load: %+v", got.Models)
	}
}

func TestVLLMRouterDoesNotMarkIncompletePDPoolHealthy(t *testing.T) {
	for name, fixture := range map[string]string{
		"prefill only": `{"workers":[{"url":"p","model_id":"m","worker_type":"prefill","is_healthy":true}]}`,
		"unhealthy decode": `{"workers":[
			{"url":"p","model_id":"m","worker_type":"prefill","is_healthy":true},
			{"url":"d","model_id":"m","worker_type":"decode","is_healthy":false}
		]}`,
	} {
		t.Run(name, func(t *testing.T) {
			got, err := decodeWorkers([]byte(fixture), time.Now())
			if err != nil {
				t.Fatal(err)
			}
			if got.Models["m"].HealthyPool {
				t.Fatalf("incomplete PD pool was marked healthy: %+v", got.Models["m"])
			}
		})
	}
}

func TestVLLMRouterRejectsUnknownAndInvalidLoad(t *testing.T) {
	for _, fixture := range []string{
		`{}`, `{"workers":null}`, `{"workers":{}}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true}]}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","load":0}]}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":-1}]}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":1},{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":1}]}`,
	} {
		if _, err := decodeWorkers([]byte(fixture), time.Now()); err == nil {
			t.Errorf("accepted %s", fixture)
		}
	}
	got, err := decodeWorkers([]byte(`{"workers":[]}`), time.Now())
	if err != nil || len(got.Models) != 0 {
		t.Fatalf("empty fleet is valid: %v", err)
	}
}

func TestVLLMRouterFailureBoundaries(t *testing.T) {
	for _, status := range []int{401, 503, 302} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(status)
				fmt.Fprint(w, "secret-upstream-body")
			}))
			defer server.Close()
			_, err := (&VLLMRouter{URL: server.URL}).Snapshot(t.Context())
			if err == nil || strings.Contains(err.Error(), "secret") {
				t.Fatalf("unsafe error: %v", err)
			}
		})
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-r.Context().Done() }))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	if _, err := (&VLLMRouter{URL: server.URL}).Snapshot(ctx); err == nil {
		t.Fatal("deadline ignored")
	}
}

func TestRegistryBuildsRegisteredAdapterAndSharesDefaultOptions(t *testing.T) {
	var registry runtimemetrics.Registry
	a := registry.Source(runtimemetrics.Options{Type: Type, Endpoint: "http://example.test"})
	b := registry.Source(runtimemetrics.Options{Type: Type, Endpoint: "http://example.test", Timeout: 250 * time.Millisecond, Refresh: time.Second})
	if a != b {
		t.Fatal("selectors did not share normalized source identity")
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[{"url":"u","model_id":"m","worker_type":"regular","is_healthy":true,"load":2}]}`)
	}))
	defer server.Close()
	got, err := registry.Source(runtimemetrics.Options{Type: Type, Endpoint: server.URL}).Snapshot(t.Context())
	if err != nil || got.Models["m"].Inflight != 2 {
		t.Fatalf("registered adapter did not observe the fleet: %+v %v", got, err)
	}
}

func TestMetricsBaseKeepsEscapedSegment(t *testing.T) {
	var got string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.RequestURI
		http.NotFound(w, r)
	}))
	defer server.Close()
	router := &VLLMRouter{URL: server.URL + "/gateway/tenant%2Fblue", Client: server.Client()}
	_, _ = router.Snapshot(context.Background())
	if got != "/gateway/tenant%2Fblue/workers" {
		t.Fatalf("request target = %q", got)
	}
}
