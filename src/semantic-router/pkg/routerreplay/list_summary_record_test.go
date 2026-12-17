package routerreplay

import (
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/projectiontrace"
)

func TestListSummaryRecordStripsLargeFields(t *testing.T) {
	huge := strings.Repeat("z", 1000)
	rec := RoutingRecord{
		ID:                "r1",
		RequestBody:       huge,
		ResponseBody:      huge,
		Prompt:            huge,
		ToolDefinitions:   huge,
		ProjectionTrace:   &projectiontrace.Trace{SchemaVersion: projectiontrace.SchemaVersion},
		ToolTrace:         &ToolTrace{Flow: "f", Steps: []ToolTraceStep{{ToolName: "t1", RawOutput: huge}}},
		Decision:          "d1",
		OriginalModel:     "m1",
		SelectedModel:     "m2",
		SignalConfidences: map[string]float64{"a": 0.5},
	}
	out := ListSummaryRecord(rec)
	if out.RequestBody != "" || out.ResponseBody != "" || out.Prompt != "" || out.ToolDefinitions != "" {
		t.Fatalf("expected large string fields cleared, got req=%d resp=%d", len(out.RequestBody), len(out.ResponseBody))
	}
	if out.ProjectionTrace != nil {
		t.Fatalf("expected projection trace cleared")
	}
	if out.ToolTrace == nil || len(out.ToolTrace.Steps) != 0 {
		t.Fatalf("expected tool trace steps stripped, got %#v", out.ToolTrace)
	}
	if len(out.ToolTrace.ToolNames) != 1 || out.ToolTrace.ToolNames[0] != "t1" {
		t.Fatalf("expected tool name preserved, got %#v", out.ToolTrace.ToolNames)
	}
	if out.Decision != "d1" || out.OriginalModel != "m1" {
		t.Fatalf("expected metadata preserved")
	}
}

// A list keeps of a trace's steps the tool calls the response asked for, by
// type, source and name, so a call that spawned a subagent reads apart from a
// later call whose history repeats the spawn.
func TestListSummaryRecordKeepsTheToolCallsTheResponseAskedFor(t *testing.T) {
	spawn := ToolTraceStep{Type: ToolTraceStepAssistantToolCall, ToolName: "Agent", ToolCallID: "call-1", Arguments: `{"prompt":"x"}`}
	asked := spawn
	asked.Source = ToolTraceSourceRequest
	result := ToolTraceStep{Type: "client_tool_result", Source: ToolTraceSourceRequest, ToolName: "Agent", ToolCallID: "call-1", Output: "done"}
	read := ToolTraceStep{Type: ToolTraceStepAssistantToolCall, Source: ToolTraceSourceResponse, ToolName: "Read", ToolCallID: "call-2"}
	spawning := spawn
	spawning.Source = ToolTraceSourceResponse

	first := ListSummaryRecord(RoutingRecord{ToolTrace: &ToolTrace{Steps: []ToolTraceStep{spawning}}})
	if want := []ToolTraceStep{{Type: ToolTraceStepAssistantToolCall, Source: ToolTraceSourceResponse, ToolName: "Agent"}}; !reflect.DeepEqual(first.ToolTrace.Steps, want) {
		t.Fatalf("the spawning call's summary steps = %#v, want %#v", first.ToolTrace.Steps, want)
	}
	later := ListSummaryRecord(RoutingRecord{ToolTrace: &ToolTrace{Steps: []ToolTraceStep{asked, result, read}}})
	if want := []ToolTraceStep{{Type: ToolTraceStepAssistantToolCall, Source: ToolTraceSourceResponse, ToolName: "Read"}}; !reflect.DeepEqual(later.ToolTrace.Steps, want) {
		t.Fatalf("a later call's summary steps = %#v, want only its own %#v", later.ToolTrace.Steps, want)
	}
	if strings.Join(later.ToolTrace.ToolNames, ",") != "Agent,Read" {
		t.Fatalf("tool names = %v, want every tool the trace names", later.ToolTrace.ToolNames)
	}
}

// A list keeps a review's summary and verdict but not the action's full
// arguments, and leaves the stored record whole.
func TestListSummaryRecordDropsReviewArguments(t *testing.T) {
	rec := RoutingRecord{ID: "review", Review: &Review{
		Status: "completed", Assessment: &ReviewAssessment{Outcome: "allow"},
		Action: &ReviewAction{Tool: "exec_command", Summary: "ls", Arguments: `{"command":["ls"]}`, ArgumentsTruncated: true},
	}}
	out := ListSummaryRecord(rec)
	if out.Review.Action.Arguments != "" || out.Review.Action.ArgumentsTruncated || out.Review.Action.Summary != "ls" || out.Review.Outcome() != "allow" {
		t.Fatalf("summary review = %+v", out.Review.Action)
	}
	if rec.Review.Action.Arguments == "" {
		t.Fatal("the summary changed the stored record")
	}
}
