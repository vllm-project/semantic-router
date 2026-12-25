package extproc

import (
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestSelectOnlyEntrypointRewritesOnlyModel(t *testing.T) {
	t.Setenv("VLLM_SR_SELECT_ONLY", "true")
	raw := []byte(`{"model":"vllm-sr/auto","max_tokens":64000,"stream":true,"metadata":{"user_id":"u1"},"messages":[{"role":"user","content":[{"type":"text","text":"读代码","cache_control":{"type":"ephemeral"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"fail"}]}],"tools":[{"name":"Read","input_schema":{"type":"object"}}]}`)
	ctx := &RequestContext{
		rawRequestBody: raw,
		SourceFormat:   llmprotocol.AnthropicMessagesV1,
		TargetFormat:   llmprotocol.AnthropicMessagesV1,
	}
	r := &OpenAIRouter{}
	resp, err := r.handleSelectOnlyEntrypoint("DeepSeek-V4-Flash-0731", "vllm-sr/auto", "coding-route", ctx)
	if err != nil {
		t.Fatalf("handleSelectOnlyEntrypoint err: %v", err)
	}
	common := resp.GetRequestBody().GetResponse()
	if common == nil || common.GetBodyMutation().GetBody() == nil {
		t.Fatalf("expected body mutation, got %+v", common)
	}
	got := common.GetBodyMutation().GetBody()
	if gjson.GetBytes(got, "model").String() != "DeepSeek-V4-Flash-0731" {
		t.Fatalf("model not rewritten: %s", got)
	}
	for _, path := range []string{"max_tokens", "stream", "metadata.user_id", "messages.1.content.0.is_error", "messages.0.content.0.cache_control.type"} {
		if gjson.GetBytes(got, path).String() != gjson.GetBytes(raw, path).String() {
			t.Fatalf("field %s changed unexpectedly: got %s want %s", path, gjson.GetBytes(got, path).String(), gjson.GetBytes(raw, path).String())
		}
	}
	for _, opt := range common.GetHeaderMutation().GetSetHeaders() {
		key := strings.ToLower(opt.GetHeader().GetKey())
		if key == ":path" || key == "authorization" || strings.HasPrefix(key, "x-vsr-route") {
			t.Fatalf("forbidden header set in select-only mode: %s", key)
		}
	}
	if ctx.VSRSelectedModel != "DeepSeek-V4-Flash-0731" || ctx.VSRSelectedDecisionName != "coding-route" {
		t.Fatalf("ctx selection fields not updated: model=%q decision=%q", ctx.VSRSelectedModel, ctx.VSRSelectedDecisionName)
	}
}

func TestSelectOnlyResponseNeverOverridesBodyMode(t *testing.T) {
	t.Setenv("VLLM_SR_SELECT_ONLY", "1")
	r := &OpenAIRouter{}
	for _, contentType := range []string{"text/event-stream", "application/json"} {
		for _, skip := range []bool{false, true} {
			ctx := &RequestContext{
				SkipProcessing:        skip,
				VSRSelectedModel:      "DeepSeek-V4-Flash-0731",
				VSRSelectedDecisionName: "coding-route",
				SourceFormat:          llmprotocol.AnthropicMessagesV1,
			}
			v := &ext_proc.ProcessingRequest_ResponseHeaders{
				ResponseHeaders: &ext_proc.HttpHeaders{
					Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
						{Key: ":status", RawValue: []byte("200")},
						{Key: "content-type", RawValue: []byte(contentType)},
					}},
				},
			}
			resp, err := r.handleResponseHeaders(v, ctx)
			if err != nil {
				t.Fatalf("handleResponseHeaders err: %v", err)
			}
			if resp.ModeOverride != nil {
				t.Fatalf("select-only must never override body mode (ct=%s skip=%v): %+v", contentType, skip, resp.ModeOverride)
			}
			if skip {
				continue
			}
			foundModel := false
			for _, h := range resp.GetResponseHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
				if strings.EqualFold(h.GetHeader().GetKey(), "x-vsr-selected-model") && string(h.GetHeader().GetRawValue()) == "DeepSeek-V4-Flash-0731" {
					foundModel = true
				}
			}
			if !foundModel {
				t.Fatalf("expected x-vsr-selected-model response header, got %+v", resp.GetResponseHeaders().GetResponse().GetHeaderMutation())
			}
		}
	}
	// Response body handler passes through unchanged if ever called.
	resp, err := r.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: []byte(`{"keep":"me"}`), EndOfStream: true},
	}, &RequestContext{})
	if err != nil || resp.GetResponseBody().GetResponse().GetBodyMutation() != nil {
		t.Fatalf("select-only response body must pass through unchanged: resp=%+v err=%v", resp, err)
	}
}
