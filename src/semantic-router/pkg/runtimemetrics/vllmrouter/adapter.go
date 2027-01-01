// Package vllmrouter adapts a vllm-router fleet to runtimemetrics. It reads
// GET /workers, GET /get_loads, Prometheus /metrics, and, for operator-declared
// model pools, the optional /scheduling/diagnostics contract. It never contacts
// workers on the request path, forwards prompts, or selects a replica URL. Wire
// formats stay in this package; callers see only runtimemetrics.Model, Pressure,
// Scheduling, and ExecutionEvidence.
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
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

// Type is the configuration name of this adapter.
const Type = "vllm_router"

const (
	maxResponseBytes   = 4 << 20
	maxSchedulingPools = 16
	maxRouterInstances = 16
	maxWorkerScrapes   = 64
)

func init() {
	runtimemetrics.RegisterAdapter(Type, func(options runtimemetrics.Options) runtimemetrics.Source {
		return &VLLMRouter{
			URL:                  options.Endpoint,
			AdditionalURLs:       options.AdditionalEndpoints,
			PrometheusURLs:       options.PrometheusEndpoints,
			WorkerPrometheusURLs: options.WorkerPrometheusURLs,
			TokenEnv:             options.TokenEnv,
			SchedulingEndpoints:  options.SchedulingEndpoints,
			RouterPolicy:         options.RouterPolicy,
			ScrapeLoads:          options.ScrapeLoads,
			ScrapePrometheus:     options.ScrapePrometheus,
			ScrapeWorkerMetrics:  options.ScrapeWorkerMetrics,
			FeedbackEnabled:      options.FeedbackEnabled,
			promTracker:          newPrometheusStateTracker(),
			Client: &http.Client{
				Timeout: options.Timeout,
				CheckRedirect: func(*http.Request, []*http.Request) error {
					return http.ErrUseLastResponse
				},
			},
		}
	})
}

// VLLMRouter is a runtimemetrics.Source for unmodified vLLM Router deployments.
type VLLMRouter struct {
	URL                  string
	AdditionalURLs       []string
	PrometheusURLs       []string
	WorkerPrometheusURLs map[string][]string
	TokenEnv             string
	Client               *http.Client
	SchedulingEndpoints  map[string]string
	RouterPolicy         string
	ScrapeLoads          *bool
	ScrapePrometheus     *bool
	ScrapeWorkerMetrics  bool
	FeedbackEnabled      *bool

	trackerOnce sync.Once
	promTracker *prometheusStateTracker
}

type endpointStatusError int

func (e endpointStatusError) Error() string {
	return fmt.Sprintf("vllm-router metrics status %d", int(e))
}

func (s *VLLMRouter) ensureTracker() *prometheusStateTracker {
	if s.promTracker != nil {
		return s.promTracker
	}
	s.trackerOnce.Do(func() {
		if s.promTracker == nil {
			s.promTracker = newPrometheusStateTracker()
		}
	})
	return s.promTracker
}

func (s *VLLMRouter) readJSON(ctx context.Context, endpoint, path string) ([]byte, time.Time, error) {
	u, err := url.Parse(endpoint)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") ||
		u.User != nil || u.RawQuery != "" || u.Fragment != "" {
		return nil, time.Time{}, fmt.Errorf("invalid vllm-router base URL")
	}
	if path != "" {
		u.RawPath = strings.TrimRight(u.EscapedPath(), "/") + path
		u.Path, _ = url.PathUnescape(u.RawPath)
	}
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
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		return nil, time.Time{}, endpointStatusError(response.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(response.Body, maxResponseBytes+1))
	if err != nil || len(body) > maxResponseBytes {
		return nil, time.Time{}, fmt.Errorf("vllm-router metrics response unreadable or too large")
	}
	return body, observed, nil
}

func (s *VLLMRouter) routerEndpoints() ([]string, error) {
	primary := strings.TrimSpace(s.URL)
	if primary == "" {
		return nil, fmt.Errorf("invalid vllm-router base URL")
	}
	list := append([]string{primary}, s.AdditionalURLs...)
	deduped := dedupeStrings(list)
	if len(deduped) > maxRouterInstances {
		return nil, fmt.Errorf("too many vllm-router instances")
	}
	return deduped, nil
}

func (s *VLLMRouter) loadsEnabled() bool {
	return s.ScrapeLoads != nil && *s.ScrapeLoads
}

func (s *VLLMRouter) prometheusEnabled() bool {
	if s.ScrapePrometheus != nil {
		return *s.ScrapePrometheus
	}
	return len(s.PrometheusURLs) > 0
}

func (s *VLLMRouter) hasExtendedSurfaces() bool {
	return len(s.AdditionalURLs) > 0 ||
		s.loadsEnabled() ||
		s.prometheusEnabled() ||
		s.ScrapeWorkerMetrics ||
		len(s.WorkerPrometheusURLs) > 0
}

// Snapshot collects independent endpoints concurrently. Optional scheduler,
// /get_loads, and Prometheus failures are explicit capabilities, not zero
// pressure and not a reason to discard healthy /workers facts. The registry's
// cache still bounds age.
func (s *VLLMRouter) Snapshot(ctx context.Context) (runtimemetrics.Snapshot, error) {
	if len(s.SchedulingEndpoints) == 0 && !s.hasExtendedSurfaces() {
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

	routerURLs, err := s.routerEndpoints()
	if err != nil {
		return runtimemetrics.Snapshot{}, err
	}

	if !s.hasExtendedSurfaces() {
		return s.snapshotWithSchedulingOnly(ctx)
	}
	return s.snapshotExtended(ctx, routerURLs)
}

func (s *VLLMRouter) snapshotWithSchedulingOnly(ctx context.Context) (runtimemetrics.Snapshot, error) {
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
			value := s.scrapeSchedulingEndpoint(ctx, endpoint)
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

func (s *VLLMRouter) scrapeSchedulingEndpoint(ctx context.Context, endpoint string) runtimemetrics.Scheduling {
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
	return value
}

func (s *VLLMRouter) snapshotExtended(ctx context.Context, routerURLs []string) (runtimemetrics.Snapshot, error) {
	startedAt := time.Now()
	tracker := s.ensureTracker()

	type workersTaskResult struct {
		endpoint string
		decoded  decodedWorkersResult
		observed time.Time
		latency  float64
		err      error
	}
	type loadsTaskResult struct {
		endpoint string
		entries  []decodedLoadEntry
		observed time.Time
		latency  float64
		state    runtimemetrics.SupportState
		reason   string
	}
	type promTaskResult struct {
		endpoint string
		scrape   decodedPrometheusScrape
		observed time.Time
		latency  float64
		state    runtimemetrics.SupportState
		reason   string
	}
	type schedTaskResult struct {
		model string
		value runtimemetrics.Scheduling
	}

	workersCh := make(chan workersTaskResult, len(routerURLs))
	for _, rURL := range routerURLs {
		go func(endpoint string) {
			t0 := time.Now()
			body, obs, err := s.readJSON(ctx, endpoint, "/workers")
			var decoded decodedWorkersResult
			if err == nil {
				decoded, err = decodeWorkersRich(body, obs)
			}
			workersCh <- workersTaskResult{
				endpoint: endpoint,
				decoded:  decoded,
				observed: obs,
				latency:  time.Since(t0).Seconds() * 1000.0,
				err:      err,
			}
		}(rURL)
	}

	scrapeLoads := s.loadsEnabled()
	var loadsCh chan loadsTaskResult
	if scrapeLoads {
		loadsCh = make(chan loadsTaskResult, len(routerURLs))
		for _, rURL := range routerURLs {
			go func(endpoint string) {
				t0 := time.Now()
				body, obs, err := s.readJSON(ctx, endpoint, "/get_loads")
				lat := time.Since(t0).Seconds() * 1000.0
				if err != nil {
					st := runtimemetrics.SupportUnavailable
					reason := "request_failed"
					var code endpointStatusError
					if errors.As(err, &code) && code == http.StatusNotFound {
						st = runtimemetrics.SupportUnsupported
						reason = "endpoint_not_found"
					}
					loadsCh <- loadsTaskResult{endpoint: endpoint, latency: lat, state: st, reason: reason}
					return
				}
				entries, parseErr := decodeLoads(body, obs)
				if parseErr != nil {
					loadsCh <- loadsTaskResult{endpoint: endpoint, observed: obs, latency: lat, state: runtimemetrics.SupportInvalid, reason: "invalid_payload"}
					return
				}
				loadsCh <- loadsTaskResult{endpoint: endpoint, entries: entries, observed: obs, latency: lat, state: runtimemetrics.SupportAvailable}
			}(rURL)
		}
	}

	scrapeProm := s.prometheusEnabled()
	promTargets := dedupeStrings(s.PrometheusURLs)
	if scrapeProm && len(promTargets) == 0 {
		promTargets = routerURLs
	}
	var promCh chan promTaskResult
	if scrapeProm && len(promTargets) > 0 {
		promCh = make(chan promTaskResult, len(promTargets))
		for _, pURL := range promTargets {
			go func(endpoint string) {
				t0 := time.Now()
				path := "/metrics"
				if strings.HasSuffix(strings.TrimRight(endpoint, "/"), "/metrics") {
					path = ""
				}
				body, obs, err := s.readJSON(ctx, endpoint, path)
				lat := time.Since(t0).Seconds() * 1000.0
				if err != nil {
					st := runtimemetrics.SupportUnavailable
					reason := "request_failed"
					var code endpointStatusError
					if errors.As(err, &code) && code == http.StatusNotFound {
						st = runtimemetrics.SupportUnsupported
						reason = "endpoint_not_found"
					}
					promCh <- promTaskResult{endpoint: endpoint, latency: lat, state: st, reason: reason}
					return
				}
				samples, parseErr := parsePrometheusText(body)
				if parseErr != nil {
					promCh <- promTaskResult{endpoint: endpoint, observed: obs, latency: lat, state: runtimemetrics.SupportInvalid, reason: "invalid_prometheus_text"}
					return
				}
				evaluated := tracker.evaluateRouterScrape(endpoint, samples, obs)
				promCh <- promTaskResult{endpoint: endpoint, scrape: evaluated, observed: obs, latency: lat, state: runtimemetrics.SupportAvailable}
			}(pURL)
		}
	}

	var schedCh chan schedTaskResult
	if len(s.SchedulingEndpoints) > 0 {
		schedCh = make(chan schedTaskResult, len(s.SchedulingEndpoints))
		for model, endpoint := range s.SchedulingEndpoints {
			go func(model, endpoint string) {
				schedCh <- schedTaskResult{model: model, value: s.scrapeSchedulingEndpoint(ctx, endpoint)}
			}(model, endpoint)
		}
	}

	// Collect /workers results across router instances.
	var baseSnapshot runtimemetrics.Snapshot
	var allWorkers []runtimemetrics.WorkerEvidence
	var firstWorkersErr error
	var earliestObserved time.Time
	var workersLatencyMax float64
	healthyRouters := 0

	for i := 0; i < len(routerURLs); i++ {
		select {
		case <-ctx.Done():
			return runtimemetrics.Snapshot{}, ctx.Err()
		case res := <-workersCh:
			if res.latency > workersLatencyMax {
				workersLatencyMax = res.latency
			}
			if res.err != nil {
				if firstWorkersErr == nil {
					firstWorkersErr = res.err
				}
				continue
			}
			healthyRouters++
			if earliestObserved.IsZero() || (!res.observed.IsZero() && res.observed.Before(earliestObserved)) {
				earliestObserved = res.observed
			}
			if baseSnapshot.Models == nil {
				baseSnapshot = res.decoded.Snapshot
			} else {
				baseSnapshot = mergeSnapshots(baseSnapshot, res.decoded.Snapshot)
			}
			allWorkers = append(allWorkers, res.decoded.Workers...)
		}
	}
	if healthyRouters == 0 {
		if firstWorkersErr != nil {
			return runtimemetrics.Snapshot{}, firstWorkersErr
		}
		return runtimemetrics.Snapshot{}, fmt.Errorf("no healthy vllm-router instances responded")
	}
	baseSnapshot.ObservedAt = earliestObserved

	// Collect /get_loads results.
	var allLoads []decodedLoadEntry
	loadsSurface := runtimemetrics.SurfaceStatus{
		Surface:   runtimemetrics.ProvenanceGetLoads,
		State:     runtimemetrics.SupportDisabledByConfig,
		Instances: len(routerURLs),
	}
	if scrapeLoads {
		loadsSurface.State = runtimemetrics.SupportUnavailable
		for i := 0; i < len(routerURLs); i++ {
			select {
			case <-ctx.Done():
				return runtimemetrics.Snapshot{}, ctx.Err()
			case res := <-loadsCh:
				if res.latency > loadsSurface.LatencyMillis {
					loadsSurface.LatencyMillis = res.latency
				}
				if res.state == runtimemetrics.SupportAvailable {
					loadsSurface.HealthyCount++
					loadsSurface.State = runtimemetrics.SupportAvailable
					obs := res.observed
					loadsSurface.ObservedAt = &obs
					allLoads = append(allLoads, res.entries...)
				} else if loadsSurface.State != runtimemetrics.SupportAvailable {
					if loadsSurface.State != runtimemetrics.SupportUnsupported || res.state == runtimemetrics.SupportUnsupported {
						loadsSurface.State = res.state
						loadsSurface.Reason = res.reason
					}
				}
			}
		}
	}

	// Collect router Prometheus results.
	var promScrapes []decodedPrometheusScrape
	promSurface := runtimemetrics.SurfaceStatus{
		Surface:   runtimemetrics.ProvenanceRouterPrometheus,
		State:     runtimemetrics.SupportDisabledByConfig,
		Instances: len(promTargets),
	}
	if scrapeProm && len(promTargets) > 0 {
		promSurface.State = runtimemetrics.SupportUnavailable
		for i := 0; i < len(promTargets); i++ {
			select {
			case <-ctx.Done():
				return runtimemetrics.Snapshot{}, ctx.Err()
			case res := <-promCh:
				if res.latency > promSurface.LatencyMillis {
					promSurface.LatencyMillis = res.latency
				}
				promSurface.CounterResets += res.scrape.Resets
				if res.state == runtimemetrics.SupportAvailable {
					promSurface.HealthyCount++
					promSurface.State = runtimemetrics.SupportAvailable
					obs := res.observed
					promSurface.ObservedAt = &obs
					promScrapes = append(promScrapes, res.scrape)
				} else if promSurface.State != runtimemetrics.SupportAvailable {
					promSurface.State = res.state
					promSurface.Reason = res.reason
				}
			}
		}
	}

	// Collect optional direct worker Prometheus scrapes.
	workerPromScrapes := make(map[string]decodedPrometheusScrape)
	workerSurface := runtimemetrics.SurfaceStatus{
		Surface: runtimemetrics.ProvenanceWorkerPrometheus,
		State:   runtimemetrics.SupportDisabledByConfig,
	}
	if s.ScrapeWorkerMetrics || len(s.WorkerPrometheusURLs) > 0 {
		workerTargets := s.resolveWorkerPrometheusTargets(allWorkers)
		workerSurface.Instances = len(workerTargets)
		if len(workerTargets) > 0 {
			workerSurface.State = runtimemetrics.SupportUnavailable
			wCh := make(chan promTaskResult, len(workerTargets))
			for wKey, wEndpoint := range workerTargets {
				go func(workerKey, endpoint string) {
					t0 := time.Now()
					path := "/metrics"
					if strings.HasSuffix(strings.TrimRight(endpoint, "/"), "/metrics") {
						path = ""
					}
					body, obs, err := s.readJSON(ctx, endpoint, path)
					lat := time.Since(t0).Seconds() * 1000.0
					if err != nil {
						wCh <- promTaskResult{endpoint: workerKey, latency: lat, state: runtimemetrics.SupportUnavailable, reason: "worker_scrape_failed"}
						return
					}
					samples, parseErr := parsePrometheusText(body)
					if parseErr != nil {
						wCh <- promTaskResult{endpoint: workerKey, observed: obs, latency: lat, state: runtimemetrics.SupportInvalid, reason: "invalid_worker_prometheus"}
						return
					}
					evaluated := tracker.evaluateRouterScrape("worker:"+workerKey, samples, obs)
					wCh <- promTaskResult{endpoint: workerKey, scrape: evaluated, observed: obs, latency: lat, state: runtimemetrics.SupportAvailable}
				}(wKey, wEndpoint)
			}
			for i := 0; i < len(workerTargets); i++ {
				select {
				case <-ctx.Done():
					return runtimemetrics.Snapshot{}, ctx.Err()
				case res := <-wCh:
					if res.latency > workerSurface.LatencyMillis {
						workerSurface.LatencyMillis = res.latency
					}
					workerSurface.CounterResets += res.scrape.Resets
					if res.state == runtimemetrics.SupportAvailable {
						workerSurface.HealthyCount++
						workerSurface.State = runtimemetrics.SupportAvailable
						obs := res.observed
						workerSurface.ObservedAt = &obs
						workerPromScrapes[res.endpoint] = res.scrape
					} else if workerSurface.State != runtimemetrics.SupportAvailable {
						workerSurface.State = res.state
						workerSurface.Reason = res.reason
					}
				}
			}
		}
	}

	// Collect scheduling diagnostics.
	diagnostics := make(map[string]runtimemetrics.Scheduling, len(s.SchedulingEndpoints))
	schedSurface := runtimemetrics.SurfaceStatus{
		Surface:   runtimemetrics.ProvenanceSchedulingDiagnostics,
		State:     runtimemetrics.SupportDisabledByConfig,
		Instances: len(s.SchedulingEndpoints),
	}
	if len(s.SchedulingEndpoints) > 0 {
		schedSurface.State = runtimemetrics.SupportUnavailable
		for i := 0; i < len(s.SchedulingEndpoints); i++ {
			select {
			case <-ctx.Done():
				return runtimemetrics.Snapshot{}, ctx.Err()
			case item := <-schedCh:
				diagnostics[item.model] = item.value
				if item.value.Status == "available" {
					schedSurface.HealthyCount++
					schedSurface.State = runtimemetrics.SupportAvailable
					schedSurface.ObservedAt = item.value.ObservedAt
				} else if schedSurface.State != runtimemetrics.SupportAvailable {
					schedSurface.Reason = item.value.Status
				}
			}
		}
		baseSnapshot.Scheduling = diagnostics
	}

	workersObs := earliestObserved
	workersSurface := runtimemetrics.SurfaceStatus{
		Surface:       runtimemetrics.ProvenanceWorkers,
		State:         runtimemetrics.SupportAvailable,
		Endpoint:      s.URL,
		ObservedAt:    &workersObs,
		LatencyMillis: workersLatencyMax,
		Instances:     len(routerURLs),
		HealthyCount:  healthyRouters,
	}

	var degraded []string
	if healthyRouters < len(routerURLs) {
		degraded = append(degraded, "partial_router_instance_workers_failure")
	}
	if scrapeLoads && loadsSurface.State != runtimemetrics.SupportAvailable {
		degraded = append(degraded, "get_loads_"+string(loadsSurface.State))
	}
	if scrapeProm && promSurface.State != runtimemetrics.SupportAvailable {
		degraded = append(degraded, "router_prometheus_"+string(promSurface.State))
	}
	if (s.ScrapeWorkerMetrics || len(s.WorkerPrometheusURLs) > 0) && workerSurface.State != runtimemetrics.SupportAvailable {
		degraded = append(degraded, "worker_prometheus_"+string(workerSurface.State))
	}

	feedbackOn := s.FeedbackEnabled == nil || *s.FeedbackEnabled
	manifest := runtimemetrics.CapabilityManifest{
		AdapterType:               Type,
		RouterPolicy:              s.RouterPolicy,
		MultiInstanceRouter:       len(routerURLs) > 1,
		RouterInstancesConfigured: len(routerURLs),
		RouterInstancesHealthy:    healthyRouters,
		WorkerScrapeEnabled:       s.ScrapeWorkerMetrics || len(s.WorkerPrometheusURLs) > 0,
		GetLoadsEnabled:           scrapeLoads,
		RouterPrometheusEnabled:   scrapeProm,
		SchedulingEnabled:         len(s.SchedulingEndpoints) > 0,
		FeedbackLoopEnabled:       feedbackOn,
		Surfaces: map[runtimemetrics.Provenance]runtimemetrics.SurfaceStatus{
			runtimemetrics.ProvenanceWorkers:               workersSurface,
			runtimemetrics.ProvenanceGetLoads:              loadsSurface,
			runtimemetrics.ProvenanceRouterPrometheus:      promSurface,
			runtimemetrics.ProvenanceWorkerPrometheus:      workerSurface,
			runtimemetrics.ProvenanceSchedulingDiagnostics: schedSurface,
		},
		DegradedCapabilities: degraded,
		GeneratedAt:          startedAt,
	}

	return mergeRouterInstanceEvidence(
		baseSnapshot,
		allWorkers,
		allLoads,
		promScrapes,
		workerPromScrapes,
		diagnostics,
		manifest,
		earliestObserved,
	), nil
}

func (s *VLLMRouter) resolveWorkerPrometheusTargets(workers []runtimemetrics.WorkerEvidence) map[string]string {
	targets := make(map[string]string)
	for model, urls := range s.WorkerPrometheusURLs {
		for _, u := range urls {
			trimmed := strings.TrimSpace(u)
			if trimmed == "" {
				continue
			}
			// Match against known worker URLs for that model or key by URL directly.
			matchedKey := trimmed
			for _, w := range workers {
				if w.ModelID == model && strings.HasPrefix(trimmed, strings.TrimRight(w.URL, "/")) {
					matchedKey = w.URL
					break
				}
			}
			targets[matchedKey] = trimmed
			if len(targets) >= maxWorkerScrapes {
				return targets
			}
		}
	}
	if s.ScrapeWorkerMetrics {
		for _, w := range workers {
			if len(targets) >= maxWorkerScrapes {
				break
			}
			if _, exists := targets[w.URL]; exists {
				continue
			}
			if strings.HasPrefix(w.URL, "http://") || strings.HasPrefix(w.URL, "https://") {
				targets[w.URL] = w.URL
			}
		}
	}
	return targets
}

func mergeSnapshots(a, b runtimemetrics.Snapshot) runtimemetrics.Snapshot {
	out := a
	if out.Models == nil {
		out.Models = make(map[string]runtimemetrics.Model)
	}
	for name, bModel := range b.Models {
		aModel, exists := out.Models[name]
		if !exists {
			out.Models[name] = bModel
			continue
		}
		if bModel.HealthyReplicas > aModel.HealthyReplicas {
			aModel.HealthyReplicas = bModel.HealthyReplicas
		}
		aModel.Inflight += bModel.Inflight
		aModel.Load += bModel.Load
		aModel.HealthyPool = aModel.HealthyPool || bModel.HealthyPool
		out.Models[name] = aModel
	}
	return out
}
