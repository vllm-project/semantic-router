package runtimemetrics

import (
	"context"
	"fmt"
	"strings"
)

type endpointStatusError int

func (e endpointStatusError) Error() string {
	return fmt.Sprintf("vllm-router metrics status %d", int(e))
}

// Snapshot collects independent endpoints concurrently. Optional scheduler
// failures are explicit capabilities, not zero pressure and not a reason to
// discard healthy /workers facts. The configured cache still bounds age.
func (s *VLLMRouter) Snapshot(ctx context.Context) (Snapshot, error) {
	if len(s.SchedulingEndpoints) == 0 {
		body, observed, err := s.readJSON(ctx, s.URL, "/workers")
		if err != nil {
			return Snapshot{}, err
		}
		return decodeWorkers(body, observed)
	}
	if len(s.SchedulingEndpoints) > 16 {
		return Snapshot{}, fmt.Errorf("too many scheduling sources")
	}
	for model := range s.SchedulingEndpoints {
		if model == "" || model != strings.TrimSpace(model) {
			return Snapshot{}, fmt.Errorf("invalid scheduling model identity")
		}
	}
	type result struct {
		model   string
		value   Scheduling
		workers Snapshot
		err     error
	}
	replies := make(chan result, 1+len(s.SchedulingEndpoints))
	go func() {
		body, observed, err := s.readJSON(ctx, s.URL, "/workers")
		var workers Snapshot
		if err == nil {
			workers, err = decodeWorkers(body, observed)
		}
		replies <- result{workers: workers, err: err}
	}()
	for model, endpoint := range s.SchedulingEndpoints {
		go func(model, endpoint string) {
			value := Scheduling{Status: "unavailable", Scope: "operator_declared_model/rank"}
			body, observed, err := s.readJSON(ctx, endpoint, "/scheduling/diagnostics")
			if err == nil {
				parsed, parseErr := decodeScheduling(body)
				if parseErr == nil {
					value = parsed
					value.ObservedAt = &observed
				} else {
					value.Status = "invalid"
				}
			} else if code, ok := err.(endpointStatusError); ok && code == 404 {
				value.Status = "unsupported"
			}
			replies <- result{model: model, value: value}
		}(model, endpoint)
	}
	var snapshot Snapshot
	var workerError error
	diagnostics := map[string]Scheduling{}
	for i := 0; i < 1+len(s.SchedulingEndpoints); i++ {
		select {
		case <-ctx.Done():
			return Snapshot{}, ctx.Err()
		case item := <-replies:
			if item.model == "" {
				snapshot, workerError = item.workers, item.err
			} else {
				diagnostics[item.model] = item.value
			}
		}
	}
	if workerError != nil {
		return Snapshot{}, workerError
	}
	snapshot.Scheduling = diagnostics
	return snapshot, nil
}
