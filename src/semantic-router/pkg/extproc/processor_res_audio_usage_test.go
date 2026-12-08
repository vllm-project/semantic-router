package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// An answer that reports audio output tokens carries tokens the pricing block
// has no rate for. Its tokens are counted, and its cost is left unpriced
// rather than billed at the text rate.
func TestAudioOutputTokensLeaveTheCostUnpriced(t *testing.T) {
	body := []byte(`{"id":"chatcmpl-1","object":"chat.completion","created":1760000000,"model":"gpt-4o-audio-preview",
	  "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],
	  "usage":{"prompt_tokens":100,"completion_tokens":40,"total_tokens":140,
	    "completion_tokens_details":{"audio_tokens":30,"reasoning_tokens":0}}}`)
	response, _, _, err := protocolcodec.NewBuiltinEngine().DecodeResponse(llmprotocol.OpenAIChatV1, body)
	require.NoError(t, err)

	usage := responseUsageFromSemanticUsage(response.Usage)
	require.False(t, usage.invalid)
	require.Equal(t, 40, usage.completionTokens)
	require.Equal(t, 30, usage.completionAudioTokens)
	require.False(t, responseUsagePricable(usage))
	require.True(t, responseUsageHasPricableBreakdown(usage), "the tokens are still counted")

	text := []byte(`{"id":"chatcmpl-2","object":"chat.completion","created":1760000000,"model":"gpt-4o",
	  "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"hi"}}],
	  "usage":{"prompt_tokens":100,"completion_tokens":40,"total_tokens":140}}`)
	decoded, _, _, err := protocolcodec.NewBuiltinEngine().DecodeResponse(llmprotocol.OpenAIChatV1, text)
	require.NoError(t, err)

	plain := responseUsageFromSemanticUsage(decoded.Usage)
	require.Equal(t, 0, plain.completionAudioTokens)
	require.True(t, responseUsagePricable(plain))

	// A backend that returns the artifact without an audio token count still
	// has audio tokens inside the completion total.
	withArtifact := withAudioArtifact(plain, &llmprotocol.Response{Output: []llmprotocol.OutputItem{{
		Role: llmprotocol.RoleAssistant,
		Content: []llmprotocol.Content{{
			Kind:           llmprotocol.ContentAudio,
			GeneratedAudio: &llmprotocol.GeneratedAudio{ID: "audio_1", Data: "UklGRg=="},
		}},
	}}})
	require.False(t, responseUsagePricable(withArtifact))
	require.True(t, responseUsageHasPricableBreakdown(withArtifact), "the tokens are still counted")
}
