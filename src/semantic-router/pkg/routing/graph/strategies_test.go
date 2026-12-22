package graph

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// answerChoice is one choice of a graph's answer, as a client reads it.
type answerChoice struct {
	Index        int
	Role         string
	Content      string
	FinishReason string
}

// answerOf is the model, choices and total tokens of a graph's answer.
func answerOf(t *testing.T, outcome *Outcome) (model string, choices []answerChoice, totalTokens int64) {
	t.Helper()
	if outcome == nil || outcome.Response == nil || outcome.Response.Answer == nil {
		t.Fatalf("no answer: %+v", outcome)
	}
	var completion struct {
		Object  string `json:"object"`
		Model   string `json:"model"`
		Choices []struct {
			Index   int `json:"index"`
			Message struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage Usage `json:"usage"`
	}
	if err := json.Unmarshal(outcome.Response.Answer.Body, &completion); err != nil {
		t.Fatalf("answer %q: %v", outcome.Response.Answer.Body, err)
	}
	if completion.Object != "chat.completion" {
		t.Fatalf("object %q", completion.Object)
	}
	for _, choice := range completion.Choices {
		choices = append(choices, answerChoice{
			Index: choice.Index, Role: choice.Message.Role, Content: choice.Message.Content, FinishReason: choice.FinishReason,
		})
	}
	return completion.Model, choices, completion.Usage.TotalTokens
}

// runAggregateGraph builds, from authored configuration, a parallel step with
// one call per answer, the aggregate strategy and a respond step, and runs it
// with a caller that gives branch i's model answers[i].
func runAggregateGraph(t *testing.T, strategy string, onError OnError, answers ...*HopResponse) *Outcome {
	t.Helper()
	branches := make([]string, len(answers))
	byModel := make(map[string]*HopResponse, len(answers))
	for i, answer := range answers {
		model := fmt.Sprintf("branch-%d", i)
		branches[i] = fmt.Sprintf(`[{"type": "call", "configuration": {"model": %q}}]`, model)
		byModel[model] = answer
	}
	program, err := NewBuilder(nil).Program("aggregate-"+strategy, specs(t, fmt.Sprintf(`[
	  {"id": "panel", "type": "parallel", "configuration": {"on_error": %q, "branches": [%s]}},
	  {"id": "aggregate", "type": "aggregate", "configuration": {"strategy": %q}},
	  {"type": "respond"}
	]`, onError, strings.Join(branches, ", "), strategy)), Limits{MaxHops: len(answers)})
	if err != nil {
		t.Fatal(err)
	}
	caller := &fakeCaller{answer: func(_ context.Context, req *HopRequest) (*HopResponse, error) {
		return byModel[req.Model], nil
	}}
	outcome, err := Run(context.Background(), program, Input{Request: chatRequest(t, "Count to ten.")}, Options{Caller: caller})
	if err != nil {
		t.Fatal(err)
	}
	return outcome
}

// rawAnswer is a 200 answer with body as it came from the model.
func rawAnswer(body string) *HopResponse {
	return &HopResponse{Status: 200, Header: routing.Header{{Name: "content-type", Value: "application/json"}}, Body: []byte(body)}
}

// The choices strategy answers with one choice per successful branch, so
// each choice keeps the finish reason its branch's answer reported (#8990).
// A first control keeps the branch's own answer.
func TestChoicesKeepEachBranchFinishReason(t *testing.T) {
	const complete, truncated = "All done.", "One two"
	text := map[string]string{"stop": complete, "length": truncated}
	for _, tc := range []struct {
		strategy string
		reasons  []string
		model    string
		want     []answerChoice
	}{
		{"choices", []string{"stop", "stop"}, "branch-1", []answerChoice{
			{0, "assistant", complete, "stop"}, {1, "assistant", complete, "stop"},
		}},
		{"choices", []string{"length", "stop"}, "branch-1", []answerChoice{
			{0, "assistant", truncated, "length"}, {1, "assistant", complete, "stop"},
		}},
		{"choices", []string{"stop", "length"}, "branch-1", []answerChoice{
			{0, "assistant", complete, "stop"}, {1, "assistant", truncated, "length"},
		}},
		{"choices", []string{"length", "length"}, "branch-1", []answerChoice{
			{0, "assistant", truncated, "length"}, {1, "assistant", truncated, "length"},
		}},
		{"first", []string{"length", "stop"}, "branch-0", []answerChoice{
			{0, "assistant", truncated, "length"},
		}},
	} {
		t.Run(tc.strategy+"/"+strings.Join(tc.reasons, ","), func(t *testing.T) {
			answers := make([]*HopResponse, len(tc.reasons))
			for i, reason := range tc.reasons {
				answers[i] = finishedCompletion(fmt.Sprintf("branch-%d", i), text[reason], reason, 1)
			}
			model, choices, tokens := answerOf(t, runAggregateGraph(t, tc.strategy, OnErrorFail, answers...))
			if !slices.Equal(choices, tc.want) {
				t.Fatalf("choices\n got %+v\nwant %+v", choices, tc.want)
			}
			if wantTokens := int64(len(tc.want)); model != tc.model || tokens != wantTokens {
				t.Fatalf("model %q tokens %d, want %q %d", model, tokens, tc.model, wantTokens)
			}
		})
	}
}

// Each choice's finish reason comes from the choice its text does: choice
// index 0 of a branch's answer or of its event stream.
func TestChoicesFinishReasonEdgeCases(t *testing.T) {
	failed := &HopResponse{Status: 502, Body: []byte("bad gateway")}
	for _, tc := range []struct {
		name    string
		onError OnError
		answers []*HopResponse
		want    []answerChoice
	}{
		{
			name:    "a skipped branch leaves no choice",
			onError: OnErrorSkip,
			answers: []*HopResponse{
				finishedCompletion("branch-0", "One two", "length", 1),
				failed,
				finishedCompletion("branch-2", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "One two", "length"}, {1, "assistant", "All done.", "stop"}},
		},
		{
			name: "a missing or null reason is stop",
			answers: []*HopResponse{
				rawAnswer(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"A"}}]}`),
				rawAnswer(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"B"},"finish_reason":null}]}`),
			},
			want: []answerChoice{{0, "assistant", "A", "stop"}, {1, "assistant", "B", "stop"}},
		},
		{
			name: "other reasons pass through",
			answers: []*HopResponse{
				finishedCompletion("branch-0", "Partial", "content_filter", 1),
				finishedCompletion("branch-1", "Partial", "abort", 1),
			},
			want: []answerChoice{{0, "assistant", "Partial", "content_filter"}, {1, "assistant", "Partial", "abort"}},
		},
		{
			// A composed message carries text only, so a reason that tells the
			// client to run tool calls would name calls it does not have.
			name: "a tool call reason without the calls is stop",
			answers: []*HopResponse{
				finishedCompletion("branch-0", "Let me check.", "tool_calls", 1),
				finishedCompletion("branch-1", "Let me check.", "function_call", 1),
			},
			want: []answerChoice{{0, "assistant", "Let me check.", "stop"}, {1, "assistant", "Let me check.", "stop"}},
		},
		{
			name: "a malformed reason on another choice",
			answers: []*HopResponse{
				rawAnswer(`{"object":"chat.completion","choices":[` +
					`{"index":0,"message":{"role":"assistant","content":"One two"},"finish_reason":"length"},` +
					`{"index":1,"message":{"role":"assistant","content":"x"},"finish_reason":7}]}`),
				finishedCompletion("branch-1", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "One two", "length"}, {1, "assistant", "All done.", "stop"}},
		},
		{
			name: "a malformed reason on another choice of a stream chunk",
			answers: []*HopResponse{
				rawAnswer("data: " + `{"choices":[{"index":0,"delta":{"content":"One two"},"finish_reason":"length"},{"index":1,"finish_reason":7}]}` + "\n\n" +
					"data: [DONE]\n\n"),
				finishedCompletion("branch-1", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "One two", "length"}, {1, "assistant", "All done.", "stop"}},
		},
		{
			name: "an empty truncated answer keeps its choice",
			answers: []*HopResponse{
				rawAnswer(`{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"length"}]}`),
				finishedCompletion("branch-1", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "", "length"}, {1, "assistant", "All done.", "stop"}},
		},
		{
			name: "the first of several choices",
			answers: []*HopResponse{
				rawAnswer(`{"object":"chat.completion","choices":[` +
					`{"index":0,"message":{"role":"assistant","content":"One two"},"finish_reason":"length"},` +
					`{"index":1,"message":{"role":"assistant","content":"All done."},"finish_reason":"stop"}]}`),
				finishedCompletion("branch-1", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "One two", "length"}, {1, "assistant", "All done.", "stop"}},
		},
		{
			name: "choice index 0 of an answer in reverse order",
			answers: []*HopResponse{
				rawAnswer(`{"object":"chat.completion","choices":[` +
					`{"index":1,"message":{"role":"assistant","content":"All done."},"finish_reason":"stop"},` +
					`{"index":0,"message":{"role":"assistant","content":"One two"},"finish_reason":"length"}]}`),
				finishedCompletion("branch-1", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "One two", "length"}, {1, "assistant", "All done.", "stop"}},
		},
		{
			name: "choice 0 of an event stream",
			answers: []*HopResponse{
				rawAnswer("data: " + `{"choices":[{"index":0,"delta":{"content":"One"}}]}` + "\n\n" +
					"data: " + `{"choices":[{"index":0,"delta":{"content":" two"},"finish_reason":"length"}]}` + "\n\n" +
					"data: " + `{"choices":[{"index":1,"delta":{"content":"All done."},"finish_reason":"stop"}]}` + "\n\n" +
					"data: [DONE]\n\n"),
				finishedCompletion("branch-1", "All done.", "stop", 1),
			},
			want: []answerChoice{{0, "assistant", "One two", "length"}, {1, "assistant", "All done.", "stop"}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			onError := tc.onError
			if onError == "" {
				onError = OnErrorFail
			}
			_, choices, _ := answerOf(t, runAggregateGraph(t, "choices", onError, tc.answers...))
			if !slices.Equal(choices, tc.want) {
				t.Fatalf("choices\n got %+v\nwant %+v", choices, tc.want)
			}
		})
	}
}

// Concat composes one new answer from every branch's text. How its finish
// reason should reflect a truncated part is outside #8990; it stays stop.
func TestConcatComposesOneStopChoice(t *testing.T) {
	outcome := runAggregateGraph(t, "concat", OnErrorFail,
		finishedCompletion("branch-0", "One two", "length", 1),
		finishedCompletion("branch-1", "All done.", "stop", 1),
	)
	model, choices, tokens := answerOf(t, outcome)
	want := []answerChoice{{0, "assistant", "One two\n\nAll done.", "stop"}}
	if !slices.Equal(choices, want) || model != "branch-1" || tokens != 2 {
		t.Fatalf("model %q tokens %d choices %+v", model, tokens, choices)
	}
}
