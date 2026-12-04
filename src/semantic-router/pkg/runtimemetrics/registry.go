package runtimemetrics

import (
	"context"
	"fmt"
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
}

type Registry struct {
	mu      sync.Mutex
	sources map[Options]Source
}

func (r *Registry) Source(options Options) Source {
	if options.Timeout == 0 {
		options.Timeout = 250 * time.Millisecond
	}
	if options.Refresh == 0 {
		options.Refresh = time.Second
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if source := r.sources[options]; source != nil {
		return source
	}
	if r.sources == nil {
		r.sources = make(map[Options]Source)
	}
	var source Source
	switch options.Type {
	case "vllm_router":
		source = &Cache{TTL: options.Refresh, Source: &VLLMRouter{
			URL: options.Endpoint, TokenEnv: options.TokenEnv,
			Client: &http.Client{Timeout: options.Timeout,
				CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }},
		}}
	default:
		source = unavailableSource{}
	}
	r.sources[options] = source
	return source
}

type unavailableSource struct{}

func (unavailableSource) Snapshot(context.Context) (Snapshot, error) {
	return Snapshot{}, fmt.Errorf("unsupported runtime metrics adapter")
}
