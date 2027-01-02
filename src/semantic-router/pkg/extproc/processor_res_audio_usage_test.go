package extproc

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestChatAudioUsageSurvivesPassedAndNotedReplies(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	require.NoError(t, err)
	const usageBody = `{"id":"chatcmpl-audio","object":"chat.completion","created":1,"model":"guarded-model-instruct","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50,"completion_tokens_details":{"reasoning_tokens":4,"audio_tokens":30}}}`
	for mode, engineFor := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			engine := engineFor(newParityRouter(t, cfg))
			for _, test := range []struct {
				name, prompt string
				note         bool
			}{
				{name: "passed", prompt: "__guarded__ audio usage"},
				{name: "noted", prompt: "__guarded__ __note__ audio usage", note: true},
			} {
				t.Run(test.name, func(t *testing.T) {
					status, body, answer := serveCited(t, engine, guardCacheRequest(llmprotocol.OpenAIChatV1, test.prompt, false)(), "application/json", usageBody)
					require.Equal(t, 200, status)
					require.EqualValues(t, 30, gjson.Get(body, "usage.completion_tokens_details.audio_tokens").Int())
					require.NotContains(t, answer.warnings, "completion_tokens_details.audio_tokens")
					if test.note {
						require.Contains(t, gjson.Get(body, "choices.0.message.content").String(), responseGuardNote)
						require.NotEqual(t, usageBody, body)
					} else {
						// A passed reply must preserve its original JSON bytes, not only its decoded value.
						if got := strings.TrimSpace(body); got != usageBody {
							t.Fatalf("passed response was rewritten: got %q, want %q", got, usageBody)
						}
					}
				})
			}
		})
	}
}

// A target without an output-audio usage bucket should warn for an actual
// positive quantity, not for an explicitly reported zero or omitted detail.
func TestChatAudioUsageWarningsAcrossTargets(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	require.NoError(t, err)
	for mode, engineFor := range looperAdapters {
		t.Run(mode, func(t *testing.T) {
			engine := engineFor(newParityRouter(t, cfg))
			for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
				for _, test := range []struct {
					name, detail string
					want         *int64
				}{
					{name: "positive", detail: `,"audio_tokens":30`, want: llmprotocol.Int64(30)},
					{name: "zero", detail: `,"audio_tokens":0`, want: llmprotocol.Int64(0)},
					{name: "omitted"},
				} {
					t.Run(string(target)+"/"+test.name, func(t *testing.T) {
						upstream := `{"id":"chatcmpl-audio","object":"chat.completion","created":1,"model":"guarded-model-instruct","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":40,"total_tokens":50,"completion_tokens_details":{"reasoning_tokens":4` + test.detail + `}}}`
						prompt := fmt.Sprintf("__guarded__ __note__ audio usage %s %s", target, test.name)
						status, body, answer := serveCited(t, engine, guardCacheRequest(target, prompt, false)(), "application/json", upstream)
						require.Equal(t, 200, status, body)
						if target == llmprotocol.OpenAIChatV1 {
							count := gjson.Get(body, "usage.completion_tokens_details.audio_tokens")
							require.Equal(t, test.want != nil, count.Exists())
							if test.want != nil {
								require.Equal(t, *test.want, count.Int())
							}
						} else {
							require.NotContains(t, body, `"audio_tokens"`)
						}
						if target != llmprotocol.OpenAIChatV1 && test.want != nil && *test.want > 0 {
							require.Contains(t, answer.warnings, "completion_tokens_details.audio_tokens")
						} else {
							require.NotContains(t, answer.warnings, "completion_tokens_details.audio_tokens")
						}
					})
				}
			}
		})
	}
}
