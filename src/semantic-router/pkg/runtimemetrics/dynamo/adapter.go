// Package dynamo observes one Dynamo HTTP Frontend. It has no access to prompts
// or worker endpoints and never chooses a worker.
package dynamo

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

const (
	Type             = "dynamo"
	maxResponseBytes = 4 << 20
)

func init() {
	runtimemetrics.RegisterAdapter(Type, func(options runtimemetrics.Options) runtimemetrics.Source {
		return &Dynamo{
			URL:      options.Endpoint,
			TokenEnv: options.TokenEnv,
			Client:   newClient(options.Timeout),
		}
	})
}

type Dynamo struct {
	URL      string
	TokenEnv string
	Client   *http.Client

	mu        sync.Mutex
	previous  map[string]cacheSample
	ambiguous map[string]capacityGauge
}

func newClient(timeout time.Duration) *http.Client {
	return &http.Client{
		Timeout:       timeout,
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
}

func (f *Dynamo) readMetrics(ctx context.Context) ([]byte, time.Time, error) {
	u, err := url.Parse(f.URL)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") ||
		u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, time.Time{}, fmt.Errorf("invalid dynamo metrics base URL")
	}
	u.RawPath = strings.TrimRight(u.EscapedPath(), "/") + "/metrics"
	u.Path, _ = url.PathUnescape(u.RawPath)
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return nil, time.Time{}, fmt.Errorf("create dynamo metrics request")
	}
	if f.TokenEnv != "" {
		token := os.Getenv(f.TokenEnv)
		if token == "" {
			return nil, time.Time{}, fmt.Errorf("dynamo metrics token environment variable is unset")
		}
		request.Header.Set("Authorization", "Bearer "+token)
	}
	observed := time.Now()

	client := f.Client
	if client == nil {
		client = newClient(500 * time.Millisecond)
	}
	response, err := client.Do(request)
	if err != nil {
		if ctx.Err() != nil {
			return nil, time.Time{}, ctx.Err()
		}
		// Do not expose URLs, credentials, or upstream error bodies.
		return nil, time.Time{}, fmt.Errorf("dynamo metrics request failed")
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return nil, time.Time{}, fmt.Errorf("dynamo metrics status %d", response.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, maxResponseBytes+1))
	if err != nil {
		// Cache must let other callers retry a canceled refresh immediately.
		if ctx.Err() != nil {
			return nil, time.Time{}, ctx.Err()
		}
		return nil, time.Time{}, fmt.Errorf("dynamo metrics response unreadable")
	}
	if len(body) > maxResponseBytes {
		return nil, time.Time{}, fmt.Errorf("dynamo metrics response too large")
	}
	return body, observed, nil
}

func (f *Dynamo) Snapshot(ctx context.Context) (runtimemetrics.Snapshot, error) {
	body, observed, err := f.readMetrics(ctx)
	if err != nil {
		return runtimemetrics.Snapshot{}, err
	}
	data, err := decodeWorkers(body)
	if err != nil {
		return runtimemetrics.Snapshot{}, err
	}
	return f.snapshot(data, observed)
}

func (f *Dynamo) snapshot(data *scrape, observed time.Time) (runtimemetrics.Snapshot, error) {
	result := runtimemetrics.Snapshot{
		ObservedAt: observed,
		Models:     make(map[string]runtimemetrics.Model),
		Scheduling: make(map[string]runtimemetrics.Scheduling),
	}
	next := make(map[string]cacheSample)
	ambiguous := make(map[string]capacityGauge)
	f.mu.Lock()
	defer f.mu.Unlock()
	for name, p := range data.pools {
		gauge := capacityGauge{start: data.start, blocks: p.values[totalBlocks]}
		prev, seen := f.ambiguous[name]
		uncertain := len(p.groups) > 1 || p.otherRoles || (seen && prev == gauge)
		if uncertain {
			ambiguous[name] = gauge
		}
		// Membership disappears on withdrawal. Traffic counters may survive it.
		if len(p.groups) == 0 {
			if p.values[ready] == 1 && !p.otherRoles {
				return runtimemetrics.Snapshot{}, fmt.Errorf("dynamo missing worker inventory")
			}
			continue
		}
		// Counts alone are usable. Once worker identities are reported,
		// validate each group before joining bookings to the model.
		for _, group := range p.groups {
			if len(p.ids) > 0 && group.members != group.available {
				return runtimemetrics.Snapshot{}, fmt.Errorf("dynamo inconsistent worker inventory")
			}
		}
		if p.values[ready] != 1 || p.available == 0 {
			result.Models[name] = runtimemetrics.Model{Inflight: p.values[active]}
			continue
		}
		ranks, err := p.diagnostics(data.workers, !uncertain)
		if err != nil {
			return runtimemetrics.Snapshot{}, err
		}
		m, err := p.model(ranks)
		if err != nil {
			return runtimemetrics.Snapshot{}, err
		}
		if sample, ok := p.cacheSample(data.start); ok {
			if prev, exists := f.previous[name]; exists {
				m.Pressure.CachedPromptRatio = sample.ratioSince(prev)
			}
			next[name] = sample
		}
		result.Models[name] = m
		if len(ranks.rows) > 0 {
			result.Scheduling[name] = runtimemetrics.Scheduling{
				Status: "available", Scope: "frontend_model/rank", Ranks: ranks.rows, ObservedAt: &observed,
			}
		}
	}
	f.previous = next
	f.ambiguous = ambiguous
	return result, nil
}
