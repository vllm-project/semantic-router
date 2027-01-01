package vllmrouter

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

func decodeWorkers(body []byte, observed time.Time) (runtimemetrics.Snapshot, error) {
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
		return runtimemetrics.Snapshot{}, fmt.Errorf("invalid vllm-router workers response")
	}
	result := runtimemetrics.Snapshot{ObservedAt: observed, Models: make(map[string]runtimemetrics.Model)}
	seen := make(map[string]bool)
	pdRoles := make(map[string]struct{ prefill, decode bool })
	for _, worker := range *wire.Workers {
		switch worker.Type {
		case "prefill", "decode":
			if worker.URL == "" || strings.TrimSpace(worker.Model) == "" || worker.Healthy == nil {
				return runtimemetrics.Snapshot{}, fmt.Errorf("invalid vllm-router PD worker")
			}
			if *worker.Healthy {
				roles := pdRoles[worker.Model]
				if worker.Type == "prefill" {
					roles.prefill = true
				} else {
					roles.decode = true
				}
				pdRoles[worker.Model] = roles
			}
			// PD ranks are not independent regular replicas. Keep their health
			// roles for availability, but never add their load to regular load.
			if _, ok := result.Models[worker.Model]; !ok {
				result.Models[worker.Model] = runtimemetrics.Model{}
			}
			continue
		case "regular":
			if worker.URL == "" || seen[worker.URL] || strings.TrimSpace(worker.Model) == "" ||
				worker.Healthy == nil || worker.Load == nil || *worker.Load < 0 {
				return runtimemetrics.Snapshot{}, fmt.Errorf("invalid or duplicate vllm-router worker")
			}
			seen[worker.URL] = true
		default:
			continue
		}
		model := result.Models[worker.Model]
		// Inflight includes draining/unhealthy workers; availability and the
		// soft load signal describe only replicas that can receive new work.
		if *worker.Load > int(^uint(0)>>1)-model.Inflight {
			return runtimemetrics.Snapshot{}, fmt.Errorf("vllm-router load overflow")
		}
		model.Inflight += *worker.Load
		if *worker.Healthy {
			model.HealthyReplicas++
			model.Load += float64(*worker.Load)
		}
		result.Models[worker.Model] = model
	}
	for name, roles := range pdRoles {
		if roles.prefill && roles.decode {
			model := result.Models[name]
			model.HealthyPool = true
			result.Models[name] = model
		}
	}
	for name, model := range result.Models {
		if model.HealthyReplicas > 0 {
			model.Load /= float64(model.HealthyReplicas)
		}
		result.Models[name] = model
	}
	return result, nil
}
