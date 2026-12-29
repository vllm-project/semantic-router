package dynamo

import (
	"context"
	"errors"
	"fmt"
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
dynamo_frontend_router_workers{model="a",state="available",worker_type="aggregated"} 2
dynamo_frontend_router_workers{model="a",state="excluded",worker_type="aggregated"} 1
dynamo_frontend_active_requests{model="a"} 5
dynamo_frontend_model_ready{model="b"} 1
dynamo_frontend_router_workers{model="b",state="available",worker_type="aggregated"} 1
dynamo_frontend_active_requests{model="b"} 1
dynamo_frontend_model_ready{model="down"} 1
dynamo_frontend_router_workers{model="down",state="available",worker_type="aggregated"} 0
dynamo_frontend_active_requests{model="down"} 2
dynamo_frontend_router_workers{model="b",state="available",worker_type="prefill"} 3
dynamo_frontend_model_ready{model="aux"} 1
dynamo_frontend_router_workers{model="aux",state="available",worker_type="prefill"} 1
dynamo_frontend_model_ready{model="withdrawn"} 0
dynamo_frontend_active_requests{model="withdrawn"} 42
dynamo_frontend_input_tokens_total{model="unknown_model"} 0
`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.RequestURI != "/gateway/tenant%2Fblue/metrics" || r.Header.Get("Authorization") != "Bearer private" {
			t.Error("wrong metrics request")
		}
		fmt.Fprint(w, fixture)
	}))
	defer server.Close()
	t.Setenv("TEST_METRICS_TOKEN", "private")
	var registry runtimemetrics.Registry
	opts := runtimemetrics.Options{Type: "dynamo", Endpoint: server.URL + "/gateway/tenant%2Fblue/", TokenEnv: "TEST_METRICS_TOKEN"}
	source := registry.Source(opts)
	opts.Timeout, opts.Refresh = 250*time.Millisecond, time.Second
	if registry.Source(opts) != source {
		t.Fatal("selectors did not share normalized source identity")
	}
	got, err := source.Snapshot(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Models) != 3 || got.Models["down"] != (runtimemetrics.Model{Inflight: 2}) ||
		got.Models["a"] != (runtimemetrics.Model{HealthyReplicas: 2, Inflight: 5, Load: 2.5}) ||
		got.Models["b"] != (runtimemetrics.Model{HealthyReplicas: 1, Inflight: 1, Load: 1}) {
		t.Fatalf("wrong model pools: %+v", got.Models)
	}
	if len(got.Scheduling) != 0 {
		t.Fatal("frontend counts alone produced rank diagnostics")
	}
}

func TestDynamoFailureBoundaries(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		body   string
		want   string
	}{
		{"unauthorized", 401, "secret-upstream-body", "status 401"},
		{"unavailable", 503, "secret-upstream-body", "status 503"},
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
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-r.Context().Done() }))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	if _, err := (&Dynamo{URL: server.URL}).Snapshot(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("deadline ignored: %v", err)
	}
}

func TestDynamoRejectsInvalidEndpointAndMissingToken(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("sent request with invalid configuration")
	}))
	defer server.Close()
	t.Setenv("TEST_METRICS_TOKEN", "")
	for _, source := range []*Dynamo{
		{URL: server.URL + "?token=secret"},
		{URL: strings.Replace(server.URL, "://", "://user:secret@", 1)},
		{URL: server.URL, TokenEnv: "TEST_METRICS_TOKEN"},
	} {
		if _, err := source.Snapshot(t.Context()); err == nil || strings.Contains(err.Error(), "secret") {
			t.Fatalf("unsafe or missing error: %v", err)
		}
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
dynamo_frontend_input_sequence_tokens_bucket{model="m",le="+Inf"} 0
`)
	if got.Models["m"] != (runtimemetrics.Model{HealthyReplicas: 1}) {
		t.Fatalf("wrong cold start: %+v", got.Models)
	}
}

func TestDynamoRejectsMalformedMetrics(t *testing.T) {
	const member = `dynamo_frontend_router_worker_state{model="m",router_worker_id="w",state="available",worker_type="aggregated"} 1
`
	for _, body := range []string{
		"", "unrelated 1", "dynamo_frontend_model_ready",
		`dynamo_frontend_model_ready{model="m"} 2`,
		`dynamo_frontend_model_ready{model=""} 1`,
		readyPool + `dynamo_frontend_active_requests{model="m"} bad`,
		readyPool + `dynamo_frontend_active_requests{model="m"} NaN`,
		readyPool + `dynamo_frontend_active_requests{model="m"} +Inf`,
		readyPool + `dynamo_frontend_active_requests{model="m"} -1`,
		readyPool + `dynamo_frontend_active_requests{model="m"} 1.5`,
		readyPool + `dynamo_frontend_model_ready{model="m"} 1`,
		readyPool + `dynamo_frontend_worker_active_decode_blocks{worker_id="w",worker_type="aggregated"} 1`,
		readyPool + `dynamo_frontend_worker_active_requests{worker_id="w",worker_type="aggregated",dp_rank="0",request_phase="other"} 1`,
		readyPool + member + `dynamo_frontend_router_worker_state{model="b",router_worker_id="w",state="available",worker_type="aggregated"} 1`,
	} {
		if _, err := decodeWorkers([]byte(body)); err == nil {
			t.Errorf("accepted invalid metrics: %s", body)
		}
	}
}

func TestDynamoRejectsIncompleteInventoryOrLoad(t *testing.T) {
	for _, body := range []string{
		`dynamo_frontend_model_ready{model="m"} 1`,
		readyPool,
		readyPool + `dynamo_frontend_input_tokens_total{model="m"} 10
dynamo_frontend_awaiting_first_token_requests{model="m"} 0`,
		readyPool + `dynamo_frontend_active_requests{model="m"} 1
dynamo_frontend_router_worker_state{model="m",router_worker_id="a",state="available",worker_type="aggregated"} 1
dynamo_frontend_router_worker_state{model="m",router_worker_id="b",state="available",worker_type="aggregated"} 1`,
	} {
		data, err := decodeWorkers([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := (&Dynamo{}).snapshot(data, time.Now()); err == nil {
			t.Errorf("accepted incomplete metrics: %s", body)
		}
	}
}

func TestDynamoMultipleTargetGroups(t *testing.T) {
	const body = readyPool + `dynamo_frontend_active_requests{model="m"} 1
dynamo_frontend_model_ready{model="other"} 1
dynamo_frontend_active_requests{model="other"} 6
`
	const group = `dynamo_frontend_router_workers{model="other",worker_type="decode",state="available",target_namespace="%s",target_component="%s",target_endpoint="%s"} 1
`
	groups := fmt.Sprintf(group, "blue", "backend", "generate") + fmt.Sprintf(group, "green", "backend", "generate") +
		fmt.Sprintf(group, "blue", "second", "generate") + fmt.Sprintf(group, "blue", "backend", "chat")
	got := snapshotFrom(t, &Dynamo{}, body+groups)
	if got.Models["m"].HealthyReplicas != 1 || got.Models["other"].HealthyReplicas != 4 || got.Models["other"].Load != 1.5 {
		t.Fatalf("wrong group aggregation: %+v", got.Models)
	}
	if _, err := decodeWorkers([]byte(body + groups + groups)); err == nil {
		t.Fatal("accepted duplicate inventory for the same target")
	}
}

func TestDynamoMembershipMustMatchEachTarget(t *testing.T) {
	const body = `dynamo_frontend_model_ready{model="m"} 1
dynamo_frontend_active_requests{model="m"} 4
dynamo_frontend_router_workers{model="m",state="available",worker_type="decode",target_namespace="blue"} 1
dynamo_frontend_router_workers{model="m",state="available",worker_type="decode",target_namespace="green"} 1
dynamo_frontend_router_worker_state{model="m",state="available",worker_type="decode",target_namespace="blue",router_worker_id="a"} 1
dynamo_frontend_router_worker_state{model="m",state="available",worker_type="decode",target_namespace="%s",router_worker_id="b"} 1
`
	if got := snapshotFrom(t, &Dynamo{}, fmt.Sprintf(body, "green")).Models["m"]; got.HealthyReplicas != 2 || got.Load != 2 {
		t.Fatalf("wrong membership: %+v", got)
	}
	data, err := decodeWorkers([]byte(fmt.Sprintf(body, "blue")))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := (&Dynamo{}).snapshot(data, time.Now()); err == nil {
		t.Fatal("mismatched groups passed with matching total count")
	}
}
