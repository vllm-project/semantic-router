package protocolcodec

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"

// Output audio token detail is part of Chat accounting. Diagnose its loss
// at the target encoder (not the decoder): a same-format replay or rewrite
// can carry it, whereas Responses and Messages have no such usage bucket.
func appendOutputAudioOmission(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source, target llmprotocol.WireFormat, usage llmprotocol.Usage, prefix string) {
	if usage.OutputAudio.Value != nil {
		appendAccountingOmission(diagnostics, policy, source, target, prefix+"completion_tokens_details.audio_tokens",
			"target format has no output audio token detail")
	}
}
