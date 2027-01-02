package extproc

import (
	"fmt"
	"testing"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A Chat backend that answers "content": null under a stop that explains it has
// answered. The client gets that empty answer, not a 502, whatever its format.
func TestBufferedChatReplyWithNullContentReachesTheClient(t *testing.T) {
	for _, client := range extProcMatrixFormats {
		for finish, want := range map[string]llmprotocol.StopReason{
			"stop":           llmprotocol.StopEndTurn,
			"length":         llmprotocol.StopMaxTokens,
			"content_filter": llmprotocol.StopContentFilter,
			"tool_calls":     "", // names no call, so it is still refused
		} {
			t.Run(string(client)+"/"+finish, func(t *testing.T) {
				body := []byte(fmt.Sprintf(
					`{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"m",`+
						`"choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":%q}],`+
						`"usage":{"prompt_tokens":12,"completion_tokens":1,"total_tokens":13}}`,
					finish,
				))
				ctx := &RequestContext{SourceFormat: client, TargetFormat: llmprotocol.OpenAIChatV1, TraceContext: t.Context()}
				response := (&OpenAIRouter{}).handleNonStreamingResponseBody(body, ctx, 0, false)
				immediate := response.GetImmediateResponse()
				if want == "" {
					if immediate.GetStatus().GetCode() != typev3.StatusCode_BadGateway {
						t.Fatalf("response = %+v, want a 502", response)
					}
					return
				}
				if immediate != nil {
					t.Fatalf("the empty answer became an error: %+v", immediate)
				}
				if ctx.SemanticResponse == nil || ctx.SemanticResponse.StopReason != want {
					t.Fatalf("semantic response = %+v, want stop %q", ctx.SemanticResponse, want)
				}
			})
		}
	}
}
