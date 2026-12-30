package looper

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/openai/openai-go"
)

type workflowToolChoiceCall struct {
	model  string
	choice interface{}
}

// newWorkflowToolChoiceServer answers as a backend that honours tool_choice:
// it calls the tool when the request forces one, and answers in text otherwise.
func newWorkflowToolChoiceServer(t *testing.T) (*httptest.Server, *[]workflowToolChoiceCall) {
	t.Helper()
	calls := &[]workflowToolChoiceCall{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model        string      `json:"model"`
			ToolChoice   interface{} `json:"tool_choice"`
			FunctionCall interface{} `json:"function_call"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Errorf("decode request: %v", err)
		}
		choice := payload.ToolChoice
		if choice == nil {
			choice = payload.FunctionCall
		}
		*calls = append(*calls, workflowToolChoiceCall{model: payload.Model, choice: choice})
		w.Header().Set("Content-Type", "application/json")
		_, named := choice.(map[string]interface{})
		if named || choice == "required" {
			_, _ = w.Write(workflowToolCallCompletion(payload.Model, "call_lookup"))
			return
		}
		_, _ = w.Write(workflowChatCompletion(payload.Model, "answer of "+payload.Model))
	}))
	t.Cleanup(server.Close)
	return server, calls
}

func workflowRequestWithField(t *testing.T, req *openai.ChatCompletionNewParams, field, value string) *openai.ChatCompletionNewParams {
	t.Helper()
	body, ok := requestAsMap(req)
	if !ok {
		t.Fatal("request does not marshal")
	}
	delete(body, field)
	if value != "" {
		body[field] = json.RawMessage(value)
	}
	data, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	var out openai.ChatCompletionNewParams
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatalf("parse request: %v", err)
	}
	return &out
}

// A client that forces a tool call on the first turn asks for something else
// once it has the result. The resumed agent, the workers after it and the
// final synthesis follow the turn being served, not the first one.
func TestWorkflowsResumedTurnFollowsItsOwnToolChoice(t *testing.T) {
	named := `{"type":"function","function":{"name":"lookup"}}`
	notOffered := `{"type":"function","function":{"name":"not_offered"}}`
	for _, tc := range []struct {
		name, first, second string
		want                interface{}
	}{
		{"required then auto", `"required"`, `"auto"`, "auto"},
		{"required then none", `"required"`, `"none"`, "none"},
		{"required then omitted", `"required"`, "", nil},
		{"named then auto", named, `"auto"`, "auto"},
		{"required then a tool the first turn did not offer", `"required"`, notOffered, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, calls := newWorkflowToolChoiceServer(t)
			cfg := workflowToolLooperConfig(server.URL, t.TempDir())
			first := workflowRequestWithField(t, workflowToolTestRequest(), "tool_choice", tc.first)
			resp, err := NewWorkflowsLooper(cfg).Execute(context.Background(), workflowParallelToolLooperRequest(first))
			if err != nil {
				t.Fatalf("first turn failed: %v", err)
			}
			assistant, toolCallID := assistantToolMessageFromResponse(t, resp.Body)
			*calls = nil

			second := workflowRequestWithField(t, workflowToolResumeRequest(t, assistant, toolCallID), "tool_choice", tc.second)
			resp, err = NewWorkflowsLooper(cfg).Execute(context.Background(), workflowParallelToolLooperRequest(second))
			if err != nil {
				t.Fatalf("second turn failed: %v", err)
			}
			if finish := workflowChoiceFinishReason(t, resp.Body); finish != "stop" {
				t.Errorf("finish_reason = %v, want stop", finish)
			}
			want := []workflowToolChoiceCall{{"worker-a", tc.want}, {"worker-b", tc.want}, {"verifier-model", tc.want}}
			if len(*calls) != len(want) {
				t.Fatalf("calls = %v, want %v", *calls, want)
			}
			for i, call := range *calls {
				if call != want[i] {
					t.Errorf("call %d = %v, want %v", i, call, want[i])
				}
			}
		})
	}
}

// A client that still forces a tool on the turn with the result gets a call.
func TestWorkflowsResumedTurnMayStillForceATool(t *testing.T) {
	server, calls := newWorkflowToolChoiceServer(t)
	cfg := workflowToolLooperConfig(server.URL, t.TempDir())
	first := workflowRequestWithField(t, workflowToolTestRequest(), "tool_choice", `"required"`)
	resp, err := NewWorkflowsLooper(cfg).Execute(context.Background(), workflowParallelToolLooperRequest(first))
	if err != nil {
		t.Fatalf("first turn failed: %v", err)
	}
	assistant, toolCallID := assistantToolMessageFromResponse(t, resp.Body)
	second := workflowRequestWithField(t, workflowToolResumeRequest(t, assistant, toolCallID), "tool_choice", `"required"`)
	resp, err = NewWorkflowsLooper(cfg).Execute(context.Background(), workflowParallelToolLooperRequest(second))
	if err != nil {
		t.Fatalf("second turn failed: %v", err)
	}
	if finish := workflowChoiceFinishReason(t, resp.Body); finish != "tool_calls" {
		t.Errorf("finish_reason = %v, want tool_calls", finish)
	}
	if len(*calls) != 2 {
		t.Errorf("calls = %v, want 2", *calls)
	}
}

func TestWorkflowsResumedTurnFollowsItsOwnFunctionCall(t *testing.T) {
	for _, tc := range []struct {
		name, second string
		want         interface{}
	}{
		{"named then auto", `"auto"`, "auto"},
		{"named then a function the first turn did not offer", `{"name":"not_offered"}`, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, calls := newWorkflowToolChoiceServer(t)
			cfg := workflowToolLooperConfig(server.URL, t.TempDir())
			first := workflowRequestWithField(t, workflowLegacyFunctionTestRequest(), "function_call", `{"name":"legacy_lookup"}`)
			resp, err := NewWorkflowsLooper(cfg).Execute(context.Background(), workflowToolLooperRequest(first))
			if err != nil {
				t.Fatalf("first turn failed: %v", err)
			}
			assistant, toolCallID := assistantToolMessageFromResponse(t, resp.Body)
			*calls = nil
			second := workflowRequestWithField(t, workflowToolResumeRequest(t, assistant, toolCallID), "tool_choice", "")
			second = workflowRequestWithField(t, second, "function_call", tc.second)
			resp, err = NewWorkflowsLooper(cfg).Execute(context.Background(), workflowToolLooperRequest(second))
			if err != nil {
				t.Fatalf("second turn failed: %v", err)
			}
			if finish := workflowChoiceFinishReason(t, resp.Body); finish != "stop" {
				t.Errorf("finish_reason = %v, want stop", finish)
			}
			want := []workflowToolChoiceCall{{"worker-model", tc.want}, {"verifier-model", tc.want}}
			if !slices.Equal(*calls, want) {
				t.Errorf("calls = %v, want %v", *calls, want)
			}
		})
	}
}

// parallel_tool_calls goes with the choice. An Anthropic client sends both in
// one tool_choice, so a limit on the first turn ends with that turn.
func TestWorkflowsResumedTurnFollowsItsOwnParallelToolCalls(t *testing.T) {
	var sent []interface{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload struct {
			Model             string                   `json:"model"`
			Messages          []map[string]interface{} `json:"messages"`
			ParallelToolCalls interface{}              `json:"parallel_tool_calls"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Errorf("decode request: %v", err)
		}
		sent = append(sent, payload.ParallelToolCalls)
		w.Header().Set("Content-Type", "application/json")
		if payload.Model == "worker-a" && !payloadHasToolMessage(payload.Messages) {
			_, _ = w.Write(workflowToolCallCompletion(payload.Model, "call_lookup"))
			return
		}
		_, _ = w.Write(workflowChatCompletion(payload.Model, "answer of "+payload.Model))
	}))
	defer server.Close()

	cfg := workflowToolLooperConfig(server.URL, t.TempDir())
	first := workflowRequestWithField(t, workflowToolTestRequest(), "parallel_tool_calls", "false")
	resp, err := NewWorkflowsLooper(cfg).Execute(context.Background(), workflowParallelToolLooperRequest(first))
	if err != nil {
		t.Fatalf("first turn failed: %v", err)
	}
	assistant, toolCallID := assistantToolMessageFromResponse(t, resp.Body)
	if _, err = NewWorkflowsLooper(cfg).Execute(context.Background(), workflowParallelToolLooperRequest(workflowToolResumeRequest(t, assistant, toolCallID))); err != nil {
		t.Fatalf("second turn failed: %v", err)
	}
	if want := []interface{}{false, nil, nil, nil}; !slices.Equal(sent, want) {
		t.Errorf("parallel_tool_calls sent = %v, want %v", sent, want)
	}
}
