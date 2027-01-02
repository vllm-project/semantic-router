package extproc

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func TestDecisionMultiFactorWiresRuntimeMetrics(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[{"url":"a","model_id":"a","worker_type":"regular","is_healthy":false,"load":0},{"url":"b","model_id":"b","worker_type":"regular","is_healthy":true,"load":3}]}`)
	}))
	defer server.Close()
	router := &OpenAIRouter{}
	cfg := &config.MultiFactorSelectionConfig{RuntimeMetrics: &config.RuntimeMetricsConfig{Type: "vllm_router", Endpoint: server.URL}}
	selector := router.newDecisionMultiFactorSelector(cfg)
	result, err := selector.Select(t.Context(), &selection.SelectionContext{CandidateModels: []config.ModelRef{{Model: "a"}, {Model: "b"}}})
	if err != nil || result.SelectedModel != "b" || !strings.Contains(result.Reasoning, "runtime_metrics=external") {
		t.Fatalf("runtime wiring: %+v %v", result, err)
	}
	if router.runtimeMetricsSource(*cfg.RuntimeMetrics) != router.runtimeMetricsSource(*cfg.RuntimeMetrics) {
		t.Fatal("per-request selectors do not share cache")
	}
}

func TestDecisionMultiFactorKeepsHealthyPDPool(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[
			{"url":"prefill","model_id":"m","worker_type":"prefill","is_healthy":true,"load":0},
			{"url":"decode","model_id":"m","worker_type":"decode","is_healthy":true,"load":0}
		]}`)
	}))
	defer server.Close()
	router := &OpenAIRouter{}
	cfg := &config.MultiFactorSelectionConfig{RuntimeMetrics: &config.RuntimeMetricsConfig{Type: "vllm_router", Endpoint: server.URL}}
	selector := router.newDecisionMultiFactorSelector(cfg)
	result, err := selector.Select(t.Context(), &selection.SelectionContext{CandidateModels: []config.ModelRef{{Model: "m"}}})
	if err != nil || result.SelectedModel != "m" || !strings.Contains(result.Reasoning, "load=unknown_pd") {
		t.Fatalf("healthy PD pool was rejected by runtime metrics: %+v %v", result, err)
	}
}

func TestDecisionMultiFactorDynamoRuntimeMetrics(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != "/metrics" {
			t.Errorf("unexpected request: %s %s", r.Method, r.URL.Path)
		}
		fmt.Fprint(w, `dynamo_frontend_model_ready{model="a"} 1
dynamo_frontend_router_workers{model="a",worker_type="decode",state="pending"} 1
dynamo_frontend_model_ready{model="b"} 1
dynamo_frontend_router_workers{model="b",worker_type="decode",state="available"} 1
dynamo_frontend_active_requests{model="b"} 2
`)
	}))
	defer server.Close()
	router := &OpenAIRouter{}
	selector := router.newDecisionMultiFactorSelector(&config.MultiFactorSelectionConfig{
		RuntimeMetrics: &config.RuntimeMetricsConfig{Type: "dynamo", Endpoint: server.URL},
	})
	result, err := selector.Select(t.Context(), &selection.SelectionContext{CandidateModels: []config.ModelRef{{Model: "a"}, {Model: "b"}}})
	if err != nil || result.SelectedModel != "b" || !strings.Contains(result.Reasoning, "runtime_metrics=external") {
		t.Fatalf("Dynamo runtime wiring: %+v %v", result, err)
	}
}
