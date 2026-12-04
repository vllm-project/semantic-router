package runtimemetrics

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"sync"
	"time"
)

// Options is a transport identity, separate from selector policy. Registry is
// owned by a router instance; selectors share observations without process
// globals or a polling goroutine that survives configuration replacement.
type Options struct {
	Type, Endpoint, TokenEnv string
	Timeout, Refresh         time.Duration
	SchedulingEndpoints      map[string]string
}

type Registry struct {
	mu      sync.Mutex
	sources map[string]Source
}

func (r *Registry) Source(options Options) Source {
	if options.Timeout == 0 {
		options.Timeout = 250 * time.Millisecond
	}
	if options.Refresh == 0 {
		options.Refresh = time.Second
	}
	if len(options.SchedulingEndpoints) == 0 {
		options.SchedulingEndpoints = nil
	} else {
		options.SchedulingEndpoints = maps.Clone(options.SchedulingEndpoints)
	}
	identity, _ := json.Marshal(options)
	key := string(identity)
	r.mu.Lock()
	defer r.mu.Unlock()
	if source := r.sources[key]; source != nil {
		return source
	}
	if r.sources == nil {
		r.sources = make(map[string]Source)
	}
	var source Source
	switch options.Type {
	case "vllm_router":
		source = &Cache{TTL: options.Refresh, Source: &VLLMRouter{
			URL: options.Endpoint, TokenEnv: options.TokenEnv, SchedulingEndpoints: options.SchedulingEndpoints,
			Client: &http.Client{Timeout: options.Timeout,
				CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
		}}
	default:
		source = unavailableSource{}
	}
	r.sources[key] = source
	return source
}

type unavailableSource struct{}

func (unavailableSource) Snapshot(context.Context) (Snapshot, error) {
	return Snapshot{}, fmt.Errorf("unsupported runtime metrics adapter")
}
