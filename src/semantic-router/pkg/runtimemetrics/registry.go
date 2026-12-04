package runtimemetrics

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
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

// Factory builds an uncached source for one adapter type. The registry wraps
// the result in a Cache; a factory never owns refresh policy.
type Factory func(Options) Source

var (
	factoryMu sync.RWMutex
	factories = map[string]Factory{}
)

// RegisterAdapter makes a backend adapter available under its configuration
// type name. Adapter packages call it from init; importing the package for
// side effects enables the adapter.
func RegisterAdapter(name string, factory Factory) {
	factoryMu.Lock()
	defer factoryMu.Unlock()
	if name == "" || factory == nil || factories[name] != nil {
		panic("runtimemetrics: invalid or duplicate adapter " + name)
	}
	factories[name] = factory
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
	var source Source = unavailableSource{}
	factoryMu.RLock()
	factory := factories[options.Type]
	factoryMu.RUnlock()
	if factory != nil {
		source = &Cache{TTL: options.Refresh, Source: factory(options)}
	}
	r.sources[key] = source
	return source
}

type unavailableSource struct{}

func (unavailableSource) Snapshot(context.Context) (Snapshot, error) {
	return Snapshot{}, fmt.Errorf("unsupported runtime metrics adapter")
}
