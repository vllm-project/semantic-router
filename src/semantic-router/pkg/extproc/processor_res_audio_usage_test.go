package extproc

import (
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
						require.Equal(t, usageBody, strings.TrimSpace(body))
					}
				})
			}
		})
	}
}
