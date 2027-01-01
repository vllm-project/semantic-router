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
	AdditionalEndpoints      []string
	PrometheusEndpoints      []string
	WorkerPrometheusURLs     map[string][]string
	SchedulingEndpoints      map[string]string
	RouterPolicy             string
	ScrapeLoads              *bool
	ScrapePrometheus         *bool
	ScrapeWorkerMetrics      bool
	FeedbackEnabled          *bool
	Timeout, Refresh         time.Duration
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
	mu        sync.Mutex
	sources   map[string]Source
	feedbacks map[string]*FeedbackObserver
	estimator *Estimator
}

func (r *Registry) Source(options Options) Source {
	options = normalizeOptions(options)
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

// Feedback returns the shared FeedbackObserver for a runtime metrics transport
// identity so request selection and response feedback share calibrated state.
func (r *Registry) Feedback(options Options) *FeedbackObserver {
	options = normalizeOptions(options)
	identity, _ := json.Marshal(options)
	key := string(identity)
	r.mu.Lock()
	defer r.mu.Unlock()
	if obs := r.feedbacks[key]; obs != nil {
		return obs
	}
	if r.feedbacks == nil {
		r.feedbacks = make(map[string]*FeedbackObserver)
	}
	cfg := DefaultFeedbackConfig()
	if options.FeedbackEnabled != nil {
		cfg.Enabled = *options.FeedbackEnabled
	}
	obs := NewFeedbackObserver(cfg)
	r.feedbacks[key] = obs
	return obs
}

// Estimator returns the shared SR-local execution Estimator.
func (r *Registry) Estimator() *Estimator {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.estimator == nil {
		r.estimator = NewEstimator(DefaultEstimatorConfig())
	}
	return r.estimator
}

func normalizeOptions(options Options) Options {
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
	if len(options.WorkerPrometheusURLs) == 0 {
		options.WorkerPrometheusURLs = nil
	} else {
		cloned := make(map[string][]string, len(options.WorkerPrometheusURLs))
		for k, v := range options.WorkerPrometheusURLs {
			if len(v) > 0 {
				cloned[k] = append([]string(nil), v...)
			}
		}
		options.WorkerPrometheusURLs = cloned
	}
	if len(options.AdditionalEndpoints) == 0 {
		options.AdditionalEndpoints = nil
	} else {
		options.AdditionalEndpoints = append([]string(nil), options.AdditionalEndpoints...)
	}
	if len(options.PrometheusEndpoints) == 0 {
		options.PrometheusEndpoints = nil
	} else {
		options.PrometheusEndpoints = append([]string(nil), options.PrometheusEndpoints...)
	}
	return options
}

type unavailableSource struct{}

func (unavailableSource) Snapshot(context.Context) (Snapshot, error) {
	return Snapshot{}, fmt.Errorf("unsupported runtime metrics adapter")
}
