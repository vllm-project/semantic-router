//go:build !windows

package apiserver

import (
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

const (
	apiObservabilityToolEventsPath = apiObservabilityPath + "/tool-events"
	toolEventsRequestLimit         = 64 << 10
	maxToolEventsPerBatch          = 64
	maxToolEventIDBytes            = 256
	maxToolEventHarnessBytes       = 64
	// toolEventClockSkew is how far ahead of the Router's clock a reported
	// time may be.
	toolEventClockSkew = 5 * time.Minute
	// toolEventRateLimit is how many batches one principal may post a
	// minute: a Claude Code session sends at most one a second and Codex one
	// a tool call, so ten busy sessions fit under one token.
	toolEventRateLimit = 600
)

// ToolEventsRequest is a batch of tool calls one harness session ran, as the
// harness's vSR plugin reports them for Router Replay's run view: names, call
// ids, times and outcomes, never a tool's input or output. session_id is the
// session the Router files the run under.
type ToolEventsRequest struct {
	Harness   string            `json:"harness,omitempty"`
	SessionID string            `json:"session_id"`
	Events    []ToolEventReport `json:"events"`
}

// ToolEventReport is one tool call. status is succeeded, failed or denied
// (refused, never run). started_at is when the tool itself began, left out by
// a harness that does not know it, ended_at when it ended or was refused, and
// approval_requested_at when the harness put it to approval.
type ToolEventReport struct {
	ToolCallID          string     `json:"tool_call_id"`
	Tool                string     `json:"tool"`
	Status              string     `json:"status"`
	StartedAt           *time.Time `json:"started_at,omitempty"`
	EndedAt             *time.Time `json:"ended_at,omitempty"`
	ApprovalRequestedAt *time.Time `json:"approval_requested_at,omitempty"`
}

// ToolEventsResponse says how many events the Router kept.
type ToolEventsResponse struct {
	Accepted int `json:"accepted"`
}

// toolEventRecorder is the replay runtime of a generation that keeps tool
// events.
type toolEventRecorder interface {
	RecordToolEvents(events []store.ToolEvent) error
}

// handleRouterToolEvents is authorized and audited like outcomes, and rate
// limited per principal. It needs no Idempotency-Key: the store keeps one
// event per session and call id, so a retried batch replaces itself. Nor does
// a credential name a source, as an outcome's does: a report carries no
// verdict for learning, only the times the run view shows.
func (s *ClassificationAPIServer) handleRouterToolEvents(w http.ResponseWriter, r *http.Request) {
	var req ToolEventsRequest
	if err := s.parseStrictJSONRequest(r, &req); err != nil {
		s.writeJSONRequestError(w, err)
		return
	}
	principal, _ := managementPrincipalFromContext(r.Context())
	if !s.toolEventIngestPolicy().allow(principalKey(principal)) {
		s.writeErrorResponse(w, http.StatusTooManyRequests, "RATE_LIMITED", "tool event ingestion rate limit exceeded")
		return
	}
	events, err := toolEventsOf(req, time.Now())
	if err != nil {
		s.writeErrorResponse(w, http.StatusBadRequest, "INVALID_TOOL_EVENTS", err.Error())
		return
	}
	runtime, release := s.currentReplayRuntime()
	defer release()
	if runtime == nil {
		s.writeReplayUnavailableResponse(w)
		return
	}
	recorder, ok := runtime.(toolEventRecorder)
	if !ok {
		s.writeErrorResponse(w, http.StatusNotFound, "REPLAY_UNAVAILABLE", "router replay is disabled or unavailable")
		return
	}
	if err := recorder.RecordToolEvents(events); err != nil {
		s.writeErrorResponse(w, http.StatusServiceUnavailable, "TOOL_EVENTS_UNAVAILABLE", "tool events could not be kept")
		return
	}
	s.writeJSONResponse(w, http.StatusOK, ToolEventsResponse{Accepted: len(events)})
}

func (s *ClassificationAPIServer) toolEventIngestPolicy() *learningOutcomeIngestPolicy {
	s.toolEventPolicyOnce.Do(func() {
		s.toolEventPolicy = &learningOutcomeIngestPolicy{limit: toolEventRateLimit, window: time.Minute, hits: map[string][]time.Time{}}
	})
	return s.toolEventPolicy
}

// toolEventsOf checks a batch and stamps each event with when the Router took
// it.
func toolEventsOf(req ToolEventsRequest, now time.Time) ([]store.ToolEvent, error) {
	session, harness := strings.TrimSpace(req.SessionID), strings.TrimSpace(req.Harness)
	switch {
	case session == "" || len(session) > maxToolEventIDBytes:
		return nil, fmt.Errorf("session_id is required, at most %d bytes", maxToolEventIDBytes)
	case len(harness) > maxToolEventHarnessBytes:
		return nil, fmt.Errorf("harness is at most %d bytes", maxToolEventHarnessBytes)
	case len(req.Events) == 0 || len(req.Events) > maxToolEventsPerBatch:
		return nil, fmt.Errorf("events holds 1 to %d tool calls", maxToolEventsPerBatch)
	}
	events := make([]store.ToolEvent, 0, len(req.Events))
	for index, report := range req.Events {
		if err := checkToolEventReport(report, now); err != nil {
			return nil, fmt.Errorf("events[%d]: %w", index, err)
		}
		events = append(events, store.ToolEvent{
			SessionID: session, Harness: harness, ToolCallID: report.ToolCallID, Tool: report.Tool,
			Status: report.Status, StartedAt: report.StartedAt, EndedAt: report.EndedAt,
			ApprovalRequestedAt: report.ApprovalRequestedAt, ReceivedAt: now,
		})
	}
	return events, nil
}

func checkToolEventReport(report ToolEventReport, now time.Time) error {
	switch {
	case report.ToolCallID == "" || len(report.ToolCallID) > maxToolEventIDBytes:
		return fmt.Errorf("tool_call_id is required, at most %d bytes", maxToolEventIDBytes)
	case report.Tool == "" || len(report.Tool) > maxToolEventIDBytes:
		return fmt.Errorf("tool is required, at most %d bytes", maxToolEventIDBytes)
	case report.Status != store.ToolEventSucceeded && report.Status != store.ToolEventFailed && report.Status != store.ToolEventDenied:
		return fmt.Errorf("status is succeeded, failed or denied")
	}
	return checkToolEventTimes(report, now)
}

func checkToolEventTimes(report ToolEventReport, now time.Time) error {
	for _, at := range []*time.Time{report.StartedAt, report.EndedAt, report.ApprovalRequestedAt} {
		if at != nil && at.After(now.Add(toolEventClockSkew)) {
			return fmt.Errorf("a time is more than %s ahead of the Router's clock", toolEventClockSkew)
		}
	}
	if report.StartedAt != nil && report.EndedAt != nil && report.EndedAt.Before(*report.StartedAt) {
		return fmt.Errorf("ended_at is before started_at")
	}
	return nil
}
