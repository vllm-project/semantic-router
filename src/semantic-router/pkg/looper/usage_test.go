/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package looper

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func resp(prompt, completion, total int64) *ModelResponse {
	return &ModelResponse{Usage: TokenUsage{PromptTokens: prompt, CompletionTokens: completion, TotalTokens: total}}
}

func TestSumUsage(t *testing.T) {
	tests := []struct {
		name  string
		resps []*ModelResponse
		want  TokenUsage
	}{
		{
			name:  "no responses",
			resps: nil,
			want:  TokenUsage{},
		},
		{
			name:  "single response",
			resps: []*ModelResponse{resp(10, 5, 15)},
			want:  TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
		{
			name:  "multiple responses summed",
			resps: []*ModelResponse{resp(10, 5, 15), resp(20, 8, 28), resp(1, 1, 2)},
			want:  TokenUsage{PromptTokens: 31, CompletionTokens: 14, TotalTokens: 45},
		},
		{
			name:  "nil entries skipped",
			resps: []*ModelResponse{nil, resp(10, 5, 15), nil},
			want:  TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := SumUsage(tt.resps...); got != tt.want {
				t.Errorf("SumUsage() = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestTokenUsageAdd_Accumulates(t *testing.T) {
	// Simulates a multi-round looper accumulating across rounds.
	var total TokenUsage
	total = total.Add(resp(10, 5, 15), resp(20, 5, 25))
	total = total.Add(resp(4, 1, 5))

	want := TokenUsage{PromptTokens: 34, CompletionTokens: 11, TotalTokens: 45}
	if total != want {
		t.Errorf("accumulated usage = %+v, want %+v", total, want)
	}
}

func TestTokenUsageAdd_DoesNotMutateReceiver(t *testing.T) {
	base := TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3}
	_ = base.Add(resp(10, 10, 20))
	if (base != TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3}) {
		t.Errorf("Add mutated the receiver: %+v", base)
	}
}

func TestTokenUsageMap(t *testing.T) {
	for _, u := range []TokenUsage{
		{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10},
		{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10, CacheWriteTokens: 2},
		{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10, CachedInputTokens: 3, CacheWriteTokens: 2},
	} {
		// Round-trip through JSON to confirm every cache bucket survives.
		body, err := json.Marshal(u.Map())
		if err != nil {
			t.Fatalf("marshal usage map: %v", err)
		}
		var decoded TokenUsage
		if err := json.Unmarshal(body, &decoded); err != nil {
			t.Fatalf("unmarshal usage map: %v", err)
		}
		if decoded = SumUsage(&ModelResponse{Usage: decoded}); decoded != u {
			t.Errorf("usage map round-trip = %+v, want %+v", decoded, u)
		}
	}
}

// TestParseNonStreamingResponse_PopulatesUsage verifies that usage is lifted
// from the backend completion into ModelResponse.Usage, which every looper then
// aggregates instead of emitting the legacy {0,0,0} block.
func TestParseNonStreamingResponse_PopulatesUsage(t *testing.T) {
	c := &Client{}
	body := []byte(`{
		"id": "chatcmpl-1",
		"object": "chat.completion",
		"model": "backend-model",
		"choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
		"usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50}
	}`)

	resp, err := c.parseNonStreamingResponse(body, "logical-model")
	if err != nil {
		t.Fatalf("parseNonStreamingResponse failed: %v", err)
	}

	want := TokenUsage{PromptTokens: 42, CompletionTokens: 8, TotalTokens: 50}
	if resp.Usage != want {
		t.Errorf("ModelResponse.Usage = %+v, want %+v", resp.Usage, want)
	}
}

// TestBaseLooper_FormatJSONResponse_AggregatesUsage verifies the wired path:
// per-call usages are summed and reported in both the response body and the
// Response.Usage field (no more hardcoded zeros).
func TestBaseLooper_FormatJSONResponse_AggregatesUsage(t *testing.T) {
	l := NewBaseLooper(&config.LooperConfig{Endpoint: "http://localhost:8000"})

	agg := &AggregatedResponse{
		Models:          []string{"a", "b"},
		Responses:       []*ModelResponse{resp(100, 20, 120), resp(50, 10, 60)},
		CombinedContent: "combined",
		FinalModel:      "b",
	}

	out, err := l.formatJSONResponse(agg, agg.Models, 2)
	if err != nil {
		t.Fatalf("formatJSONResponse failed: %v", err)
	}

	wantUsage := TokenUsage{PromptTokens: 150, CompletionTokens: 30, TotalTokens: 180}
	if out.Usage != wantUsage {
		t.Errorf("Response.Usage = %+v, want %+v", out.Usage, wantUsage)
	}

	var parsed struct {
		Usage TokenUsage `json:"usage"`
	}
	if err := json.Unmarshal(out.Body, &parsed); err != nil {
		t.Fatalf("unmarshal body: %v", err)
	}
	if parsed.Usage != wantUsage {
		t.Errorf("body usage = %+v, want %+v", parsed.Usage, wantUsage)
	}
}

func TestOneCallsUsageTellsAReportedZeroFromAnOmittedCacheCount(t *testing.T) {
	for _, tt := range []struct {
		name, details string
		read, write   bool
	}{
		{"no cache counts", ``, false, false},
		{"reads only", `,"prompt_tokens_details":{"cached_tokens":0}`, true, false},
		{"reads and writes", `,"prompt_tokens_details":{"cached_tokens":4,"cache_write_tokens":0}`, true, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			usage := parseResponseUsage([]byte(`{"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12` + tt.details + `}}`))
			if usage.CacheReadReported() != tt.read || usage.CacheWriteReported() != tt.write {
				t.Fatalf("read reported %v, write reported %v", usage.CacheReadReported(), usage.CacheWriteReported())
			}
			sum := usage.Add(&ModelResponse{Usage: usage})
			if sum.CacheReadReported() || sum.CacheWriteReported() {
				t.Fatal("a sum of calls must not say which cache counts were reported")
			}
		})
	}
}

func TestEveryLooperResponseCarriesItsFinalCallsUsage(t *testing.T) {
	call := func(model string, prompt int64) *ModelResponse {
		return &ModelResponse{
			Model: model, Content: "answer from " + model,
			Usage: TokenUsage{PromptTokens: prompt, CompletionTokens: 2, TotalTokens: prompt + 2, CachedInputTokens: prompt / 2, cacheReadReported: true},
		}
	}
	first, final := call("panel", 10), call("final", 30)
	sum, models := SumUsage(first, final), []string{"panel", "final"}
	agg := &AggregatedResponse{Models: models, Responses: []*ModelResponse{first, final}, CombinedContent: "answer", FinalModel: "final"}
	round := []RoundResponse{{Round: 1, Breadth: 1}}
	last := IntermediateResp{Model: final.Model, Content: final.Content, Usage: final.Usage}
	base, ratings, fusion, remom, escalate := &BaseLooper{}, &RatingsLooper{}, &FusionLooper{}, &ReMoMLooper{}, &EscalateLooper{BaseLooper: &BaseLooper{}}

	for name, format := range map[string]func() (*Response, error){
		"base":        func() (*Response, error) { return base.formatJSONResponse(agg, models, 2) },
		"base stream": func() (*Response, error) { return base.formatStreamingResponse(agg, models, 2) },
		"escalate":    func() (*Response, error) { return escalate.formatEscalateJSONResponse(agg, models, 2) },
		"escalate stream": func() (*Response, error) {
			return escalate.formatEscalateStreamingResponse(agg, models, 2, true)
		},
		"ratings":        func() (*Response, error) { return ratings.formatRatingsJSONResponse(agg.Responses, models, 2) },
		"ratings stream": func() (*Response, error) { return ratings.formatRatingsStreamingResponse(agg.Responses, models, 2) },
		"fusion": func() (*Response, error) {
			return fusion.formatFusionJSONResponse(final, models, 2, fusionExecutionConfig{}, nil, sum)
		},
		"fusion stream": func() (*Response, error) {
			return fusion.formatFusionStreamingResponse(final, models, 2, fusionExecutionConfig{}, nil, sum)
		},
		"workflows": func() (*Response, error) {
			return formatWorkflowJSONResponse(final, models, 2, nil, sum, workflowsExecutionConfig{})
		},
		"workflows stream": func() (*Response, error) {
			return formatWorkflowStreamingResponse(final, models, 2, nil, sum, workflowsExecutionConfig{})
		},
		"remom": func() (*Response, error) {
			return remom.formatReMoMJSONResponse(last, round, models, 2, sum, &config.ReMoMAlgorithmConfig{})
		},
		"remom stream": func() (*Response, error) {
			return remom.formatReMoMStreamingResponse(last, round, models, 2, sum, &config.ReMoMAlgorithmConfig{})
		},
	} {
		t.Run(name, func(t *testing.T) {
			response, err := format()
			if err != nil {
				t.Fatal(err)
			}
			if response.FinalCallUsage != final.Usage {
				t.Errorf("final call usage = %+v, want %+v", response.FinalCallUsage, final.Usage)
			}
			if response.Usage != sum {
				t.Errorf("usage = %+v, want the sum %+v", response.Usage, sum)
			}
		})
	}
}
