package vllmrouter

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// wireWorkerLoad represents one worker load entry from vLLM Router's
// GET /get_loads response. It stays private to this package.
type wireWorkerLoad struct {
	WorkerURL           string   `json:"worker_url"`
	URL                 string   `json:"url"`
	ModelID             string   `json:"model_id"`
	WorkerType          string   `json:"worker_type"`
	Healthy             *bool    `json:"is_healthy"`
	Load                *int     `json:"load"`
	ActiveRequests      *int     `json:"active_requests"`
	RunningRequests     *uint64  `json:"running_requests"`
	WaitingRequests     *uint64  `json:"waiting_requests"`
	SwappedRequests     *uint64  `json:"swapped_requests"`
	KVCacheUsage        *float64 `json:"kv_cache_usage"`
	KVCacheUsagePerc    *float64 `json:"kv_cache_usage_perc"`
	PrefixCacheHitRate  *float64 `json:"prefix_cache_hit_rate"`
	PrefixCacheHitRatio *float64 `json:"prefix_cache_hit_ratio"`
	CircuitState        string   `json:"circuit_state"`
	Draining            *bool    `json:"draining"`
	Priority            *int     `json:"priority"`
	Cost                *float64 `json:"cost"`
}

// decodedLoadEntry is the normalized internal representation of one worker's
// load report from GET /get_loads.
type decodedLoadEntry struct {
	URL                 string
	ModelID             string
	WorkerType          runtimemetrics.WorkerType
	Healthy             *bool
	Draining            bool
	CircuitState        runtimemetrics.CircuitState
	ActiveLoad          *int
	RunningRequests     *uint64
	WaitingRequests     *uint64
	SwappedRequests     *uint64
	KVCacheUsageRatio   *float64
	PrefixCacheHitRatio *float64
	Priority            *int
	CostFactor          *float64
	ObservedAt          time.Time
}

// decodeLoads parses GET /get_loads responses from unmodified vLLM Router.
// It supports both {"loads": [...]} and {"workers": [...]} or top-level array
// shapes used across vLLM Router versions.
func decodeLoads(body []byte, observed time.Time) ([]decodedLoadEntry, error) {
	trimmed := strings.TrimSpace(string(body))
	if trimmed == "" {
		return nil, fmt.Errorf("empty vllm-router get_loads response")
	}

	var rawItems []wireWorkerLoad
	if strings.HasPrefix(trimmed, "[") {
		if err := json.Unmarshal(body, &rawItems); err != nil {
			return nil, fmt.Errorf("invalid vllm-router get_loads array response")
		}
	} else {
		var envelope struct {
			Loads   *[]wireWorkerLoad `json:"loads"`
			Workers *[]wireWorkerLoad `json:"workers"`
		}
		if err := json.Unmarshal(body, &envelope); err != nil {
			return nil, fmt.Errorf("invalid vllm-router get_loads response")
		}
		switch {
		case envelope.Loads != nil:
			rawItems = *envelope.Loads
		case envelope.Workers != nil:
			rawItems = *envelope.Workers
		default:
			return nil, fmt.Errorf("missing loads array in vllm-router get_loads response")
		}
	}

	entries := make([]decodedLoadEntry, 0, len(rawItems))
	seen := make(map[string]bool, len(rawItems))
	for _, item := range rawItems {
		workerURL := strings.TrimSpace(item.WorkerURL)
		if workerURL == "" {
			workerURL = strings.TrimSpace(item.URL)
		}
		if workerURL == "" {
			return nil, fmt.Errorf("missing worker URL in vllm-router get_loads")
		}
		if seen[workerURL] {
			return nil, fmt.Errorf("duplicate worker URL in vllm-router get_loads")
		}
		seen[workerURL] = true

		load := item.Load
		if load == nil {
			load = item.ActiveRequests
		}
		if load != nil && *load < 0 {
			return nil, fmt.Errorf("negative load in vllm-router get_loads")
		}

		kvRatio, err := normalizeRatioOrPercent(item.KVCacheUsage, item.KVCacheUsagePerc)
		if err != nil {
			return nil, fmt.Errorf("invalid kv_cache_usage in vllm-router get_loads: %w", err)
		}
		cacheHitRatio, err := normalizeRatioOrPercent(item.PrefixCacheHitRatio, item.PrefixCacheHitRate)
		if err != nil {
			return nil, fmt.Errorf("invalid prefix_cache_hit_rate in vllm-router get_loads: %w", err)
		}
		if item.Cost != nil && (math.IsNaN(*item.Cost) || math.IsInf(*item.Cost, 0) || *item.Cost < 0) {
			return nil, fmt.Errorf("invalid worker cost in vllm-router get_loads")
		}

		draining := item.Draining != nil && *item.Draining
		entries = append(entries, decodedLoadEntry{
			URL:                 workerURL,
			ModelID:             strings.TrimSpace(item.ModelID),
			WorkerType:          parseWorkerType(item.WorkerType),
			Healthy:             item.Healthy,
			Draining:            draining,
			CircuitState:        parseCircuitState(item.CircuitState),
			ActiveLoad:          load,
			RunningRequests:     item.RunningRequests,
			WaitingRequests:     item.WaitingRequests,
			SwappedRequests:     item.SwappedRequests,
			KVCacheUsageRatio:   kvRatio,
			PrefixCacheHitRatio: cacheHitRatio,
			Priority:            item.Priority,
			CostFactor:          item.Cost,
			ObservedAt:          observed,
		})
	}
	return entries, nil
}

func normalizeRatioOrPercent(ratioPtr, percPtr *float64) (*float64, error) {
	if ratioPtr != nil {
		v := *ratioPtr
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
			return nil, fmt.Errorf("negative or non-finite value")
		}
		if v > 1.0 && v <= 100.0 {
			v /= 100.0
		} else if v > 1.0 {
			return nil, fmt.Errorf("ratio exceeds 1.0")
		}
		return &v, nil
	}
	if percPtr != nil {
		v := *percPtr
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 100.0 {
			return nil, fmt.Errorf("percentage out of [0, 100] range")
		}
		if v > 1.0 {
			v /= 100.0
		}
		return &v, nil
	}
	return nil, nil
}

func parseWorkerType(raw string) runtimemetrics.WorkerType {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "regular", "":
		return runtimemetrics.WorkerTypeRegular
	case "prefill":
		return runtimemetrics.WorkerTypePrefill
	case "decode":
		return runtimemetrics.WorkerTypeDecode
	default:
		return runtimemetrics.WorkerTypeUnknown
	}
}

func parseCircuitState(raw string) runtimemetrics.CircuitState {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "closed", "ok", "healthy":
		return runtimemetrics.CircuitStateClosed
	case "half_open", "half-open", "probing":
		return runtimemetrics.CircuitStateHalfOpen
	case "open", "tripped", "broken":
		return runtimemetrics.CircuitStateOpen
	default:
		return runtimemetrics.CircuitStateUnknown
	}
}

func parseConnectionMode(raw string) runtimemetrics.ConnectionMode {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "http", "https", "rest":
		return runtimemetrics.ConnectionModeHTTP
	case "grpc", "h2c":
		return runtimemetrics.ConnectionModeGRPC
	default:
		return runtimemetrics.ConnectionModeUnknown
	}
}
