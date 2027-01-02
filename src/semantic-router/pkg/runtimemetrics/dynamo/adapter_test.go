package dynamo

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

func TestDynamoHealthyReplicaAggregation(t *testing.T) {
	const fixture = `# TYPE dynamo_frontend_model_ready gauge
dynamo_frontend_model_ready{model="a"} 1
dynamo_frontend_router_workers{model="a",state="available",worker_type="aggregated",target_component="backend",target_endpoint="generate"} 2
dynamo_frontend_router_workers{model="a",state="available",worker_type="aggregated",target_component="backend",target_endpoint="chat"} 1
dynamo_frontend_router_workers{model="a",state="available",worker_type="aggregated",target_component="second",target_endpoint="generate"} 1
dynamo_frontend_active_requests{model="a"} 5
dynamo_frontend_model_ready{model="down"} 1
dynamo_frontend_router_workers{model="down",state="excluded",worker_type="aggregated"} 2
dynamo_frontend_active_requests{model="down"} 2
dynamo_frontend_model_ready{model="aux"} 1
dynamo_frontend_router_workers{model="aux",state="available",worker_type="prefill"} 1
dynamo_frontend_model_ready{model="withdrawn"} 0
dynamo_frontend_active_requests{model="withdrawn"} 42
`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.RequestURI != "/gateway/tenant%2Fblue/metrics" || r.Header.Get("Authorization") != "Bearer private" {
			t.Error("wrong metrics request")
		}
		fmt.Fprint(w, fixture)
	}))
	defer server.Close()
	t.Setenv("TEST_METRICS_TOKEN", "private")
	source := &Dynamo{URL: server.URL + "/gateway/tenant%2Fblue/", TokenEnv: "TEST_METRICS_TOKEN"}
	got, err := source.Snapshot(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Models) != 2 || got.Models["down"] != (runtimemetrics.Model{Inflight: 2}) ||
		got.Models["a"] != (runtimemetrics.Model{HealthyReplicas: 4, Inflight: 5, Load: 1.25}) {
		t.Fatalf("wrong model pools: %+v", got.Models)
	}
}

func TestDynamoFailureBoundaries(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{"redirect", 302, "secret-upstream-body", "status 302"},
		{"malformed", 200, "dynamo_frontend_model_ready secret", errInvalidMetrics.Error()},
		{"oversized", 200, "dynamo_frontend_metrics_start_time_seconds 1\n#" + strings.Repeat("x", maxResponseBytes), "too large"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/metrics" {
					t.Error("followed redirect")
					return
				}
				if tc.status == http.StatusFound {
					w.Header().Set("Location", "/secret")
				}
				w.WriteHeader(tc.status)
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()
			_, err := (&Dynamo{URL: server.URL}).Snapshot(t.Context())
			if err == nil || !strings.Contains(err.Error(), tc.want) || strings.Contains(err.Error(), "secret") {
				t.Fatalf("expected sanitized %q error, got %v", tc.want, err)
			}
		})
	}
}

type metricsTransport func(*http.Request) (*http.Response, error)

func (f metricsTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

type cancelOnRead func()

func (cancel cancelOnRead) Read([]byte) (int, error) {
	cancel()
	return 0, io.ErrUnexpectedEOF
}

func TestDynamoCancellationDuringBodyReadDoesNotCacheFailure(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	// Cancel only after Do has returned and the client has read part of the body.
	calls := 0
	client := &http.Client{Transport: metricsTransport(func(*http.Request) (*http.Response, error) {
		calls++
		var body io.Reader = strings.NewReader(readyPool + `dynamo_frontend_active_requests{model="m"} 0`)
		if calls == 1 {
			body = io.MultiReader(strings.NewReader(readyPool), cancelOnRead(cancel))
		}
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(body)}, nil
	})}
	cache := &runtimemetrics.Cache{Source: &Dynamo{URL: "http://frontend", Client: client}, TTL: time.Minute}
	if _, err := cache.Snapshot(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("lost caller cancellation: %v", err)
	}
	got, err := cache.Snapshot(t.Context())
	if err != nil || got.Models["m"].HealthyReplicas != 1 || calls != 2 {
		t.Fatalf("next caller did not refresh: calls=%d models=%+v err=%v", calls, got.Models, err)
	}
}

const readyPool = `dynamo_frontend_model_ready{model="m"} 1
dynamo_frontend_router_workers{model="m",state="available",worker_type="aggregated"} 1
`

func snapshotFrom(t *testing.T, source *Dynamo, body string) runtimemetrics.Snapshot {
	t.Helper()
	data, err := decodeWorkers([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	got, err := source.snapshot(data, time.Now())
	if err != nil {
		t.Fatal(err)
	}
	return got
}

func TestDynamoEmptyFleetAndColdStart(t *testing.T) {
	got := snapshotFrom(t, &Dynamo{}, "dynamo_frontend_metrics_start_time_seconds 123.5\n")
	if len(got.Models) != 0 {
		t.Fatalf("expected empty fleet: %+v", got.Models)
	}
	got = snapshotFrom(t, &Dynamo{}, readyPool+`dynamo_frontend_input_tokens_total{model="m"} 0
dynamo_frontend_awaiting_first_token_requests{model="m"} 0
`)
	if got.Models["m"] != (runtimemetrics.Model{HealthyReplicas: 1}) {
		t.Fatalf("wrong cold start: %+v", got.Models)
	}
}

func TestDynamoRejectsMalformedMetrics(t *testing.T) {
	const member = `dynamo_frontend_router_worker_state{model="m",router_worker_id="w",state="available",worker_type="aggregated"} 1
`
	for _, body := range []string{
		"unrelated 1",
		readyPool + `dynamo_frontend_router_workers{model="m",state="available",worker_type="aggregated"} 0`,
		readyPool + `dynamo_frontend_active_requests{model="m"} NaN`,
		readyPool + `dynamo_frontend_active_requests{model="m"} -1`,
		readyPool + `dynamo_frontend_active_requests{model="m"} 1.5`,
		readyPool + member + `dynamo_frontend_router_worker_state{model="b",router_worker_id="w",state="available",worker_type="aggregated"} 1`,
	} {
		if _, err := decodeWorkers([]byte(body)); err == nil {
			t.Errorf("accepted invalid metrics: %s", body)
		}
	}
	for _, body := range []string{
		// Totals match, but both worker IDs belong to the first group.
		readyPool + member + `dynamo_frontend_active_requests{model="m"} 0
dynamo_frontend_router_workers{model="m",state="available",worker_type="aggregated",target_namespace="green"} 1
dynamo_frontend_router_worker_state{model="m",router_worker_id="x",state="available",worker_type="aggregated"} 1`,
		`dynamo_frontend_model_ready{model="m"} 1`,
		readyPool + `dynamo_frontend_input_tokens_total{model="m"} 10
dynamo_frontend_awaiting_first_token_requests{model="m"} 0`,
	} {
		data, err := decodeWorkers([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := (&Dynamo{}).snapshot(data, time.Now()); err == nil {
			t.Errorf("accepted incomplete inventory or load: %s", body)
		}
	}
}
