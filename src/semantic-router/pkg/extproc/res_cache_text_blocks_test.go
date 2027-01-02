package extproc

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A Messages backend's answer in two text blocks reaches a Chat client as one
// content string. The response cache keeps that body, so the same request sent
// again is served from the cache. Through both gateway modes.
func TestTheResponseCacheServesAnAnswerInSeveralTextBlocks(t *testing.T) {
	document := strings.NewReplacer(
		"api_format: openai", "api_format: anthropic", "provider: vllm", "provider: anthropic",
	).Replace(guardCacheConfig)
	if !strings.Contains(document, "api_format: anthropic") || !strings.Contains(document, "provider: anthropic") {
		t.Fatal("guardCacheConfig no longer has the OpenAI backend this test turns into a Messages backend")
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	const (
		answer = `{"id":"msg_1","type":"message","role":"assistant","model":"guarded-model-instruct","content":[{"type":"text","text":"The capital is "},{"type":"text","text":"Paris."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":5}}`
		want   = `"content":"The capital is Paris."`
	)
	for mode, engineFor := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			engine := engineFor(newParityRouter(t, cfg))
			request := guardCacheRequest(llmprotocol.OpenAIChatV1, "__guarded__ capital of France? "+mode, false)
			plan, planErr := engine.Plan(t.Context(), request())
			if planErr != nil {
				t.Fatalf("plan: %v", planErr)
			}
			t.Cleanup(func() { plan.Finish(nil) })
			if plan.Immediate != nil {
				t.Fatalf("the Router answered the first request itself: %d %s", plan.Immediate.Status, plan.Immediate.Body)
			}
			out, respondErr := engine.Respond(t.Context(), plan, &routing.UpstreamResponse{
				Status: 200, Header: routing.Header{{Name: "content-type", Value: "application/json"}}, Body: strings.NewReader(answer),
			})
			if respondErr != nil {
				t.Fatalf("respond: %v", respondErr)
			}
			if body := drainResponse(t, out); out.Status != 200 || !strings.Contains(body, want) {
				t.Fatalf("first answer = %d %s, want %s", out.Status, body, want)
			}

			again, planErr := engine.Plan(t.Context(), request())
			if planErr != nil {
				t.Fatalf("plan the repeated request: %v", planErr)
			}
			t.Cleanup(func() { again.Finish(nil) })
			hit := again.Immediate
			if hit == nil || hit.Status != 200 || hit.Header.Get(headers.VSRResponsePath) != headers.ResponsePathCache || !strings.Contains(string(hit.Body), want) {
				t.Fatalf("the repeated request was not served from the cache: %+v", hit)
			}
		})
	}
}
