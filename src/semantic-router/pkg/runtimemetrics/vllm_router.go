package runtimemetrics

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

const maxWorkersBytes = 4 << 20

// VLLMRouter adapts /workers and optional /scheduling/diagnostics contracts. It does
// not contact workers, forward prompts, or select a replica. Latency and
// currency prices are intentionally absent: /workers does not provide them.
type VLLMRouter struct {
	URL                 string
	TokenEnv            string
	Client              *http.Client
	SchedulingEndpoints map[string]string
}

func (s *VLLMRouter) readJSON(ctx context.Context, endpoint, path string) ([]byte, time.Time, error) {
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") ||
		u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, time.Time{}, fmt.Errorf("invalid vllm-router base URL")
	}
	u.Path = strings.TrimRight(u.Path, "/") + path
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, time.Time{}, fmt.Errorf("create vllm-router metrics request")
	}
	if s.TokenEnv != "" {
		token := os.Getenv(s.TokenEnv)
		if token == "" {
			return nil, time.Time{}, fmt.Errorf("vllm-router metrics token environment variable is unset")
		}
		request.Header.Set("Authorization", "Bearer "+token)
	}
	observed := time.Now()
	client := s.Client
	if client == nil {
		client = &http.Client{Timeout: 500 * time.Millisecond,
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	}
	response, err := client.Do(request)
	if err != nil {
		if ctx.Err() != nil {
			return nil, time.Time{}, ctx.Err()
		}
		// Do not expose URLs, credentials, or upstream error bodies.
		return nil, time.Time{}, fmt.Errorf("vllm-router metrics request failed")
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, time.Time{}, endpointStatusError(response.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, maxWorkersBytes+1))
	if err != nil || len(body) > maxWorkersBytes {
		return nil, time.Time{}, fmt.Errorf("vllm-router metrics response unreadable or too large")
	}
	return body, observed, nil
}

func decodeWorkers(body []byte, observed time.Time) (Snapshot, error) {
	var wire struct {
		Workers *[]struct {
			URL     string `json:"url"`
			Model   string `json:"model_id"`
			Type    string `json:"worker_type"`
			Healthy *bool  `json:"is_healthy"`
			Load    *int   `json:"load"`
		} `json:"workers"`
	}
	if err := json.Unmarshal(body, &wire); err != nil || wire.Workers == nil {
		return Snapshot{}, fmt.Errorf("invalid vllm-router workers response")
	}
	result := Snapshot{ObservedAt: observed, Models: make(map[string]Model)}
	seen := make(map[string]bool)
	for _, worker := range *wire.Workers {
		if worker.Type != "regular" {
			continue // PD ranks are not independent regular replicas.
		}
		if worker.URL == "" || seen[worker.URL] || strings.TrimSpace(worker.Model) == "" ||
			worker.Healthy == nil || worker.Load == nil || *worker.Load < 0 {
			return Snapshot{}, fmt.Errorf("invalid or duplicate vllm-router worker")
		}
		seen[worker.URL] = true
		model := result.Models[worker.Model]
		// Inflight includes draining/unhealthy workers; availability and the
		// soft load signal describe only replicas that can receive new work.
		if *worker.Load > int(^uint(0)>>1)-model.Inflight {
			return Snapshot{}, fmt.Errorf("vllm-router load overflow")
		}
		model.Inflight += *worker.Load
		if *worker.Healthy {
			model.HealthyReplicas++
			model.Load += float64(*worker.Load)
		}
		result.Models[worker.Model] = model
	}
	for name, model := range result.Models {
		if model.HealthyReplicas > 0 {
			model.Load /= float64(model.HealthyReplicas)
		}
		result.Models[name] = model
	}
	return result, nil
}
