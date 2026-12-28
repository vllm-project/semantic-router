package routerreplay

import (
	"sort"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// ListSummaryRecord returns a copy of rec with large captured fields cleared so
// replay list responses are restricted in size.
// Full payloads remain available via GET /api/v1/observability/replays/{id}.
func ListSummaryRecord(rec RoutingRecord) RoutingRecord {
	out := rec
	out.RequestBody = ""
	out.ResponseBody = ""
	out.Prompt = ""
	out.ToolDefinitions = ""
	out.ProjectionTrace = nil
	out.ToolTrace = toolTraceNamesOnly(out.ToolTrace)
	if out.Review != nil && out.Review.Action != nil {
		out.Review = store.CloneReview(out.Review)
		out.Review.Action.Arguments, out.Review.Action.ArgumentsTruncated = "", false
	}
	return out
}

// toolTraceNamesOnly keeps of a trace its flow, stage and tool names, and of
// its steps the tool calls the response asked for, by type, source and name
// alone: what tells a call that started a subagent from a later call whose
// history repeats it.
func toolTraceNamesOnly(tt *ToolTrace) *ToolTrace {
	if tt == nil {
		return nil
	}
	seen := make(map[string]struct{})
	var asked []ToolTraceStep
	for _, step := range tt.Steps {
		if step.Source != ToolTraceSourceRequest && step.Type == ToolTraceStepAssistantToolCall {
			asked = append(asked, ToolTraceStep{Type: step.Type, Source: step.Source, ToolName: step.ToolName})
		}
	}
	for _, n := range tt.ToolNames {
		if n == "" {
			continue
		}
		seen[n] = struct{}{}
	}
	for _, step := range tt.Steps {
		if step.ToolName == "" {
			continue
		}
		seen[step.ToolName] = struct{}{}
	}
	names := make([]string, 0, len(seen))
	for n := range seen {
		names = append(names, n)
	}
	sort.Strings(names)
	return &ToolTrace{
		Flow:      tt.Flow,
		Stage:     tt.Stage,
		ToolNames: names,
		Steps:     asked,
	}
}
