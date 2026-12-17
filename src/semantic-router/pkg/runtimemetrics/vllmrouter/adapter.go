// Package vllmrouter adapts a vllm-router fleet to runtimemetrics. It reads
// GET /workers and, for operator-declared model pools, the optional
// /scheduling/diagnostics contract. It never contacts workers, forwards
// prompts, or selects a replica. Wire formats stay in this package; callers see
// only runtimemetrics.Model, Pressure and Scheduling.
package vllmrouter

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// Type is the configuration name of this adapter.
const Type = "vllm_router"

const (
	maxResponseBytes   = 4 << 20
	maxSchedulingPools = 16
)

func init() {
	runtimemetrics.RegisterAdapter(Type, func(options runtimemetrics.Options) runtimemetrics.Source {
		return &VLLMRouter{
			URL:                 options.Endpoint,
			TokenEnv:            options.TokenEnv,
			SchedulingEndpoints: options.SchedulingEndpoints,
			Client: &http.Client{
				Timeout: options.Timeout,
				CheckRedirect: func(*http.Request, []*http.Request) error {
					return http.ErrUseLastResponse
				},
			},
		}
	})
}

// VLLMRouter is a runtimemetrics.Source. Latency and currency prices are
// intentionally absent: /workers does not provide them.
type VLLMRouter struct {
	URL                 string
	TokenEnv            string
	Client              *http.Client
	SchedulingEndpoints map[string]string
}

type endpointStatusError int

func (e endpointStatusError) Error() string {
	return fmt.Sprintf("vllm-router metrics status %d", int(e))
}

func (s *VLLMRouter) readJSON(ctx context.Context, endpoint, path string) ([]byte, time.Time, error) {
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") ||
		u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, time.Time{}, fmt.Errorf("invalid vllm-router base URL")
	}
	u.RawPath = strings.TrimRight(u.EscapedPath(), "/") + path
	u.Path, _ = url.PathUnescape(u.RawPath)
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
		client = &http.Client{
			Timeout: 500 * time.Millisecond,
			CheckRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
		}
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
	body, err := io.ReadAll(io.LimitReader(response.Body, maxResponseBytes+1))
	if err != nil || len(body) > maxResponseBytes {
		return nil, time.Time{}, fmt.Errorf("vllm-router metrics response unreadable or too large")
	}
	return body, observed, nil
}

// Snapshot collects independent endpoints concurrently. Optional scheduler
// failures are explicit capabilities, not zero pressure and not a reason to
// discard healthy /workers facts. The registry's cache still bounds age.
func (s *VLLMRouter) Snapshot(ctx context.Context) (runtimemetrics.Snapshot, error) {
	if len(s.SchedulingEndpoints) == 0 {
		body, observed, err := s.readJSON(ctx, s.URL, "/workers")
		if err != nil {
			return runtimemetrics.Snapshot{}, err
		}
		return decodeWorkers(body, observed)
	}
	if len(s.SchedulingEndpoints) > maxSchedulingPools {
		return runtimemetrics.Snapshot{}, fmt.Errorf("too many scheduling sources")
	}
	for model := range s.SchedulingEndpoints {
		if model == "" || model != strings.TrimSpace(model) {
			return runtimemetrics.Snapshot{}, fmt.Errorf("invalid scheduling model identity")
		}
	}
	type result struct {
		model   string
		value   runtimemetrics.Scheduling
		workers runtimemetrics.Snapshot
		err     error
	}
	replies := make(chan result, 1+len(s.SchedulingEndpoints))
	go func() {
		body, observed, err := s.readJSON(ctx, s.URL, "/workers")
		var workers runtimemetrics.Snapshot
		if err == nil {
			workers, err = decodeWorkers(body, observed)
		}
		replies <- result{workers: workers, err: err}
	}()
	for model, endpoint := range s.SchedulingEndpoints {
		go func(model, endpoint string) {
			value := runtimemetrics.Scheduling{Status: "unavailable", Scope: schedulingScope}
			body, observed, err := s.readJSON(ctx, endpoint, "/scheduling/diagnostics")
			if err == nil {
				parsed, parseErr := decodeScheduling(body)
				if parseErr == nil {
					value = parsed
					value.ObservedAt = &observed
				} else {
					value.Status = "invalid"
				}
			} else {
				var code endpointStatusError
				if errors.As(err, &code) && code == http.StatusNotFound {
					value.Status = "unsupported"
				}
			}
			replies <- result{model: model, value: value}
		}(model, endpoint)
	}
	var snapshot runtimemetrics.Snapshot
	var workerError error
	diagnostics := map[string]runtimemetrics.Scheduling{}
	for i := 0; i < 1+len(s.SchedulingEndpoints); i++ {
		select {
		case <-ctx.Done():
			return runtimemetrics.Snapshot{}, ctx.Err()
		case item := <-replies:
			if item.model == "" {
				snapshot, workerError = item.workers, item.err
			} else {
				diagnostics[item.model] = item.value
			}
		}
	}
	if workerError != nil {
		return runtimemetrics.Snapshot{}, workerError
	}
	snapshot.Scheduling = diagnostics
	for name, scheduling := range diagnostics {
		// Pressure is attached only to models /workers also reports.
		if model, ok := snapshot.Models[name]; ok {
			model.Pressure = pressureOf(scheduling)
			snapshot.Models[name] = model
		}
	}
	return snapshot, nil
}
