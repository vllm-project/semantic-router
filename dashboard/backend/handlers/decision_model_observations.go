package handlers

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
)

const (
	decisionObservationRecords  = 500
	decisionObservationPage     = 100
	decisionObservationWindow   = 24 * time.Hour
	decisionObservationTTL      = time.Minute
	decisionObservationDeadline = 15 * time.Second
	systemOneErrorPrefix        = "systemone_"
	systemOneCallKind           = "systemone"
	decisionModelCallKind       = "decision_model"
	routerReplayListPath        = "/api/v1/observability/replays"
	runtimeRequestsMetric       = "vsr_model_runtime_requests_total"
	runtimeDurationBucketMetric = "vsr_model_runtime_request_duration_seconds_bucket"
	routerMetricsLimit          = 8 << 20
)

// decisionObservations summarize the decision calls the Router's recent replay
// records show: how many requests asked the decision model, how many of
// those had a question fail or time out, by question, and the answers it
// gave. Replay records do not time the calls, so latency comes from the
// Router's metrics when this host reaches them.
type decisionObservations struct {
	Records            int                      `json:"records"`
	Since              *time.Time               `json:"since,omitempty"`
	Until              *time.Time               `json:"until,omitempty"`
	Requests           int                      `json:"requests"`
	Failed             int                      `json:"failed"`
	TimedOut           int                      `json:"timed_out"`
	Models             []decisionModelCalls     `json:"models"`
	Questions          []decisionQuestionErrors `json:"questions"`
	Answers            []decisionAnswerCount    `json:"answers"`
	Latency            []decisionLatency        `json:"latency"`
	LatencyUnavailable string                   `json:"latency_unavailable,omitempty"`
	ReplayUnavailable  string                   `json:"replay_unavailable,omitempty"`
}

// decisionModelCalls are one deployment's calls: the requests that asked it,
// and of those, the ones that had a question fail or time out. A request that
// asked several deployments counts its failure for each.
type decisionModelCalls struct {
	Model    string `json:"model"`
	Calls    int    `json:"calls"`
	Requests int    `json:"requests"`
	Failed   int    `json:"failed"`
	TimedOut int    `json:"timed_out"`
}

type decisionQuestionErrors struct {
	Question string         `json:"question"`
	Errors   int            `json:"errors"`
	Timeouts int            `json:"timeouts"`
	Reasons  map[string]int `json:"reasons"`
}

type decisionAnswerCount struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Count    int    `json:"count"`
}

// decisionLatency is a deployment's calls since the Router started, from its
// metrics.
type decisionLatency struct {
	Deployment string   `json:"deployment"`
	Calls      int64    `json:"calls"`
	Timeouts   int64    `json:"timeouts"`
	Failures   int64    `json:"failures"`
	P50MS      *float64 `json:"p50_ms,omitempty"`
	P95MS      *float64 `json:"p95_ms,omitempty"`
}

type observedReplayRecord struct {
	Timestamp time.Time `json:"timestamp"`
	Signals   struct {
		Domain       []string `json:"domain"`
		FactCheck    []string `json:"fact_check"`
		UserFeedback []string `json:"user_feedback"`
		TurnRelation []string `json:"turn_relation"`
		Complexity   []string `json:"complexity"`
		Modality     []string `json:"modality"`
		Jailbreak    []string `json:"jailbreak"`
		Safety       []string `json:"safety"`
		PII          []string `json:"pii"`
		Decision     []string `json:"decision"`
	} `json:"signals"`
	SignalErrors     map[string]string `json:"signal_errors"`
	RouteDiagnostics *struct {
		SignalErrors           map[string]string `json:"signal_errors"`
		SignalDeployments      map[string]string `json:"signal_deployments"`
		SignalErrorDeployments map[string]string `json:"signal_error_deployments"`
	} `json:"route_diagnostics"`
	CostAccounting *struct {
		RouterCalls []struct {
			Deployment    string `json:"deployment"`
			Model         string `json:"model"`
			Kind          string `json:"kind"`
			Calls         int    `json:"calls"`
			UnpricedCalls int    `json:"unpriced_calls"`
		} `json:"router_calls"`
	} `json:"cost_accounting"`
}

type decisionObservationSource struct {
	transport  decisionModelTransport
	metricsURL string
	configPath string
	now        func() time.Time

	mu      sync.Mutex
	builtAt time.Time
	body    []byte
}

// DecisionModelObservationsHandler serves the decision calls of the Router's
// recent replay records, which Monitoring shows without Prometheus.
func DecisionModelObservationsHandler(upstream, metricsURL string, providers ...routerauth.CredentialProvider) http.HandlerFunc {
	return DecisionModelObservationsHandlerWithConfig(upstream, metricsURL, "", providers...)
}

// DecisionModelObservationsHandlerWithConfig serves decision call observations
// while resolving configured System One deployment aliases to served models.
func DecisionModelObservationsHandlerWithConfig(upstream, metricsURL, configPath string, providers ...routerauth.CredentialProvider) http.HandlerFunc {
	source := &decisionObservationSource{
		transport: decisionModelTransport{upstream: strings.TrimRight(upstream, "/"), client: &http.Client{
			Timeout: 10 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		}},
		metricsURL: strings.TrimSpace(metricsURL), configPath: strings.TrimSpace(configPath), now: time.Now,
	}
	if len(providers) > 0 {
		source.transport.provider = providers[0]
	}
	return source.serveHTTP
}

func (s *decisionObservationSource) serveHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		decisionModelError(w, http.StatusMethodNotAllowed, "method_not_allowed", "Decision observations require GET")
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(s.observations())
}

// observations are rebuilt at most once a minute; concurrent readers share
// one build.
func (s *decisionObservationSource) observations() []byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.body != nil && s.now().Sub(s.builtAt) < decisionObservationTTL {
		return s.body
	}
	ctx, cancel := context.WithTimeout(context.Background(), decisionObservationDeadline)
	defer cancel()
	observed := s.build(ctx)
	body, err := json.Marshal(observed)
	if err != nil {
		body = []byte(`{"records":0,"models":[],"questions":[],"answers":[],"latency":[],"replay_unavailable":"The observations could not be encoded"}`)
	}
	s.body, s.builtAt = body, s.now()
	return body
}

func (s *decisionObservationSource) build(ctx context.Context) decisionObservations {
	records, err := s.recentRecords(ctx)
	observed := summarizeDecisionCallsWithModels(records, catalogSystemOneModels(s.configPath))
	if err != nil && len(records) == 0 {
		observed.ReplayUnavailable = "Router Replay did not answer: " + err.Error()
	}
	observed.Latency, err = s.latency(ctx)
	if err != nil {
		observed.LatencyUnavailable = err.Error()
	}
	return observed
}

func catalogSystemOneModels(configPath string) map[string]string {
	deployments, _, _ := catalogSystemOnes.load(configPath)
	if len(deployments) == 0 {
		return nil
	}
	byDeployment := make(map[string]string, len(deployments))
	for _, deployment := range deployments {
		if deployment.ID != "" && deployment.Model != "" {
			byDeployment[deployment.ID] = deployment.Model
		}
	}
	return byDeployment
}

func (s *decisionObservationSource) recentRecords(ctx context.Context) ([]observedReplayRecord, error) {
	since := s.now().Add(-decisionObservationWindow).UTC().Format(time.RFC3339)
	var records []observedReplayRecord
	for offset := 0; offset < decisionObservationRecords; offset += decisionObservationPage {
		query := url.Values{"limit": {strconv.Itoa(decisionObservationPage)}, "offset": {strconv.Itoa(offset)}, "since": {since}}
		response, body, err := s.transport.request(ctx, http.MethodGet, routerReplayListPath+"?"+query.Encode(), nil)
		if err != nil {
			return records, fmt.Errorf("the replay list is unreachable")
		}
		if response.StatusCode != http.StatusOK {
			return records, fmt.Errorf("the replay list answered HTTP %d", response.StatusCode)
		}
		var page struct {
			HasMore bool                   `json:"has_more"`
			Data    []observedReplayRecord `json:"data"`
		}
		if err := json.Unmarshal(body, &page); err != nil {
			return records, fmt.Errorf("the replay list returned an invalid page")
		}
		records = append(records, page.Data...)
		if !page.HasMore || len(page.Data) == 0 {
			break
		}
	}
	return records, nil
}

func summarizeDecisionCalls(records []observedReplayRecord) decisionObservations {
	return summarizeDecisionCallsWithModels(records, nil)
}

func summarizeDecisionCallsWithModels(records []observedReplayRecord, configuredModels map[string]string) decisionObservations {
	observed := decisionObservations{
		Records: len(records), Models: []decisionModelCalls{}, Questions: []decisionQuestionErrors{},
		Answers: []decisionAnswerCount{}, Latency: []decisionLatency{},
	}
	models := map[string]*decisionModelCalls{}
	questions := map[string]*decisionQuestionErrors{}
	answers := map[[2]string]int{}
	for _, record := range records {
		if !record.Timestamp.IsZero() {
			at := record.Timestamp.UTC()
			if observed.Since == nil || at.Before(*observed.Since) {
				observed.Since = &at
			}
			if observed.Until == nil || at.After(*observed.Until) {
				until := at
				observed.Until = &until
			}
		}
		counted, byDeployment := recordObservedModels(record, models, configuredModels)
		asked := len(counted) > 0
		failed, timedOut := false, false
		failedModels, timedOutModels := map[string]bool{}, map[string]bool{}
		var errorDeployments map[string]string
		if record.RouteDiagnostics != nil {
			errorDeployments = record.RouteDiagnostics.SignalErrorDeployments
		}
		for key, value := range observedSignalErrors(record) {
			if !strings.HasPrefix(value, systemOneErrorPrefix) {
				continue
			}
			asked, failed = true, true
			reason := strings.TrimPrefix(value, systemOneErrorPrefix)
			entry := questions[key]
			if entry == nil {
				entry = &decisionQuestionErrors{Question: key, Reasons: map[string]int{}}
				questions[key] = entry
			}
			entry.Errors++
			entry.Reasons[reason]++
			if deployment := errorDeployments[key]; deployment != "" {
				failedModels[observedModelKey(deployment, byDeployment)] = true
			}
			if reason == "timeout" {
				entry.Timeouts++
				timedOut = true
				if deployment := errorDeployments[key]; deployment != "" {
					timedOutModels[observedModelKey(deployment, byDeployment)] = true
				}
			}
		}
		if asked {
			recordObservedAnswers(record, answers)
			observed.Requests++
		}
		if failed {
			observed.Failed++
		}
		if timedOut {
			observed.TimedOut++
		}
		if len(failedModels) > 0 {
			for model := range failedModels {
				if entry := models[model]; entry != nil {
					entry.Failed++
				}
			}
			for model := range timedOutModels {
				if entry := models[model]; entry != nil {
					entry.TimedOut++
				}
			}
		} else {
			for model := range counted {
				if failed {
					models[model].Failed++
				}
				if timedOut {
					models[model].TimedOut++
				}
			}
		}
	}
	for _, entry := range models {
		observed.Models = append(observed.Models, *entry)
	}
	sort.Slice(observed.Models, func(i, j int) bool { return observed.Models[i].Calls > observed.Models[j].Calls })
	for _, entry := range questions {
		observed.Questions = append(observed.Questions, *entry)
	}
	sort.Slice(observed.Questions, func(i, j int) bool {
		if observed.Questions[i].Errors != observed.Questions[j].Errors {
			return observed.Questions[i].Errors > observed.Questions[j].Errors
		}
		return observed.Questions[i].Question < observed.Questions[j].Question
	})
	for key, count := range answers {
		observed.Answers = append(observed.Answers, decisionAnswerCount{Question: key[0], Answer: key[1], Count: count})
	}
	sort.Slice(observed.Answers, func(i, j int) bool {
		a, b := observed.Answers[i], observed.Answers[j]
		if a.Question != b.Question {
			return a.Question < b.Question
		}
		if a.Count != b.Count {
			return a.Count > b.Count
		}
		return a.Answer < b.Answer
	})
	return observed
}

func recordObservedModels(record observedReplayRecord, models map[string]*decisionModelCalls, configuredModels map[string]string) (map[string]bool, map[string]string) {
	counted := map[string]bool{}
	byDeployment := make(map[string]string, len(configuredModels))
	for deployment, model := range configuredModels {
		if deployment != "" && model != "" {
			byDeployment[deployment] = model
		}
	}
	if record.CostAccounting != nil {
		for _, call := range record.CostAccounting.RouterCalls {
			if call.Kind != systemOneCallKind && call.Kind != decisionModelCallKind {
				continue
			}
			name := call.Model
			if name == "" {
				name = call.Deployment
			}
			if name == "" {
				continue
			}
			if call.Deployment != "" {
				byDeployment[call.Deployment] = name
			}
			entry := models[name]
			if entry == nil {
				entry = &decisionModelCalls{Model: name}
				models[name] = entry
			}
			calls := call.Calls
			if calls == 0 {
				calls = call.UnpricedCalls
			}
			entry.Calls += calls
			if !counted[name] {
				entry.Requests++
				counted[name] = true
			}
		}
	}
	if record.RouteDiagnostics != nil {
		deploymentsList := []map[string]string{record.RouteDiagnostics.SignalErrorDeployments}
		if len(counted) == 0 {
			deploymentsList = append(deploymentsList, record.RouteDiagnostics.SignalDeployments)
		}
		for _, deployments := range deploymentsList {
			for _, deployment := range deployments {
				if deployment == "" {
					continue
				}
				name := observedModelKey(deployment, byDeployment)
				if counted[name] {
					continue
				}
				entry := models[name]
				if entry == nil {
					entry = &decisionModelCalls{Model: name}
					models[name] = entry
				}
				entry.Calls++
				entry.Requests++
				counted[name] = true
			}
		}
	}
	return counted, byDeployment
}

func observedModelKey(deployment string, byDeployment map[string]string) string {
	if model := byDeployment[deployment]; model != "" {
		return model
	}
	return deployment
}

func observedSignalErrors(record observedReplayRecord) map[string]string {
	if record.RouteDiagnostics == nil || len(record.RouteDiagnostics.SignalErrors) == 0 {
		return record.SignalErrors
	}
	if len(record.SignalErrors) == 0 {
		return record.RouteDiagnostics.SignalErrors
	}
	merged := make(map[string]string, len(record.SignalErrors)+len(record.RouteDiagnostics.SignalErrors))
	for key, value := range record.SignalErrors {
		merged[key] = value
	}
	for key, value := range record.RouteDiagnostics.SignalErrors {
		merged[key] = value
	}
	return merged
}

func recordObservedAnswers(record observedReplayRecord, answers map[[2]string]int) {
	for _, group := range []struct {
		question string
		labels   []string
	}{
		{"domain", record.Signals.Domain},
		{"fact_check", record.Signals.FactCheck},
		{"user_feedback", record.Signals.UserFeedback},
		{"turn_relation", record.Signals.TurnRelation},
		{"complexity", record.Signals.Complexity},
		{"modality", record.Signals.Modality},
		{"jailbreak", record.Signals.Jailbreak},
		{"safety", record.Signals.Safety},
		{"pii", record.Signals.PII},
	} {
		for _, label := range group.labels {
			answers[[2]string{group.question, label}]++
		}
	}
	for _, label := range record.Signals.Decision {
		if question, answer, ok := strings.Cut(label, ":"); ok && question != "" && answer != "" {
			answers[[2]string{question, answer}]++
			continue
		}
		answers[[2]string{"decision", label}]++
	}
}

// latency reads the decision calls' latency from the Router's metrics.
func (s *decisionObservationSource) latency(ctx context.Context) ([]decisionLatency, error) {
	if s.metricsURL == "" {
		return []decisionLatency{}, fmt.Errorf("no Router metrics URL is configured (TARGET_ROUTER_METRICS_URL)")
	}
	metricsCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	request, err := http.NewRequestWithContext(metricsCtx, http.MethodGet, s.metricsURL, nil)
	if err != nil {
		return []decisionLatency{}, fmt.Errorf("the Router metrics URL is invalid")
	}
	response, err := s.transport.client.Do(request)
	if err != nil {
		return []decisionLatency{}, fmt.Errorf("the Router's metrics endpoint does not answer at %s", displayEndpoint(s.metricsURL))
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		return []decisionLatency{}, fmt.Errorf("the Router's metrics endpoint answered HTTP %d", response.StatusCode)
	}
	return parseDecisionLatency(io.LimitReader(response.Body, routerMetricsLimit))
}

// parseDecisionLatency reads the runtime call counters and the decision
// latency histogram from the Prometheus text format, summed over surfaces.
func parseDecisionLatency(reader io.Reader) ([]decisionLatency, error) {
	byDeployment := map[string]*decisionLatency{}
	buckets := map[string]map[float64]float64{}
	entry := func(deployment string) *decisionLatency {
		if byDeployment[deployment] == nil {
			byDeployment[deployment] = &decisionLatency{Deployment: deployment}
		}
		return byDeployment[deployment]
	}
	scanner := bufio.NewScanner(reader)
	scanner.Buffer(make([]byte, 64<<10), 1<<20)
	for scanner.Scan() {
		line := scanner.Text()
		name, labels, value, ok := parseMetricLine(line)
		if !ok || labels["deployment"] == "" {
			continue
		}
		switch name {
		case runtimeRequestsMetric:
			item := entry(labels["deployment"])
			item.Calls += int64(value)
			switch labels["outcome"] {
			case "ok":
			case "timeout":
				item.Timeouts += int64(value)
				item.Failures += int64(value)
			default:
				item.Failures += int64(value)
			}
		case runtimeDurationBucketMetric:
			bound, err := strconv.ParseFloat(labels["le"], 64)
			if err != nil {
				continue
			}
			if buckets[labels["deployment"]] == nil {
				buckets[labels["deployment"]] = map[float64]float64{}
			}
			buckets[labels["deployment"]][bound] += value
		}
	}
	if err := scanner.Err(); err != nil {
		return []decisionLatency{}, fmt.Errorf("the Router's metrics could not be read")
	}
	for deployment, histogram := range buckets {
		item := entry(deployment)
		item.P50MS = histogramQuantileMS(histogram, 0.5)
		item.P95MS = histogramQuantileMS(histogram, 0.95)
	}
	out := make([]decisionLatency, 0, len(byDeployment))
	for _, item := range byDeployment {
		out = append(out, *item)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Deployment < out[j].Deployment })
	return out, nil
}

// histogramQuantileMS estimates a quantile from cumulative buckets as
// Prometheus does, interpolating within the bucket it falls in; one in the
// open-ended bucket is the largest finite bound.
func histogramQuantileMS(histogram map[float64]float64, quantile float64) *float64 {
	bounds := make([]float64, 0, len(histogram))
	for bound := range histogram {
		bounds = append(bounds, bound)
	}
	sort.Float64s(bounds)
	if len(bounds) == 0 {
		return nil
	}
	total := histogram[bounds[len(bounds)-1]]
	if total <= 0 {
		return nil
	}
	rank := quantile * total
	lower, below := 0.0, 0.0
	for _, bound := range bounds {
		count := histogram[bound]
		if count >= rank {
			if math.IsInf(bound, 1) {
				ms := lower * 1000
				return &ms
			}
			fraction := 0.0
			if count > below {
				fraction = (rank - below) / (count - below)
			}
			ms := (lower + (bound-lower)*fraction) * 1000
			return &ms
		}
		lower, below = bound, count
	}
	return nil
}

// parseMetricLine reads one sample of the Prometheus text format.
func parseMetricLine(line string) (string, map[string]string, float64, bool) {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return "", nil, 0, false
	}
	labels := map[string]string{}
	name, rest := line, ""
	if open := strings.IndexByte(line, '{'); open >= 0 {
		end := strings.LastIndexByte(line, '}')
		if end < open {
			return "", nil, 0, false
		}
		name, rest = line[:open], strings.TrimSpace(line[end+1:])
		for _, pair := range splitMetricLabels(line[open+1 : end]) {
			key, value, found := strings.Cut(pair, "=")
			if !found {
				continue
			}
			unquoted, err := strconv.Unquote(strings.TrimSpace(value))
			if err != nil {
				continue
			}
			labels[strings.TrimSpace(key)] = unquoted
		}
	} else if space := strings.IndexByte(line, ' '); space >= 0 {
		name, rest = line[:space], strings.TrimSpace(line[space+1:])
	}
	fields := strings.Fields(rest)
	if len(fields) == 0 {
		return "", nil, 0, false
	}
	value, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return "", nil, 0, false
	}
	return name, labels, value, true
}

// splitMetricLabels splits label pairs at the commas outside quoted values.
func splitMetricLabels(text string) []string {
	var pairs []string
	quoted, escaped, start := false, false, 0
	for i, r := range text {
		switch {
		case escaped:
			escaped = false
		case r == '\\':
			escaped = true
		case r == '"':
			quoted = !quoted
		case r == ',' && !quoted:
			pairs = append(pairs, text[start:i])
			start = i + 1
		}
	}
	if start < len(text) {
		pairs = append(pairs, text[start:])
	}
	return pairs
}
