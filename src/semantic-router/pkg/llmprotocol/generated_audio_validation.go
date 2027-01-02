package llmprotocol

import (
	"encoding/base64"
	"io"
	"strings"
)

// The neutral artifact is bounded and accepts an ID-only history reference.
// No current wire codec advertises this content contract.
func validateGeneratedAudioContent(content Content, limits Limits) error {
	audio := content.GeneratedAudio
	if audio == nil || strings.TrimSpace(audio.ID) == "" || hasNonTextFields(content) ||
		content.Text != "" || len(content.Citations) != 0 || content.Cache != nil || content.ToolReference != "" {
		return NewError(ErrorInvalidRequest, "invalid_generated_audio", "generated audio requires an ID and cannot contain other content fields", nil)
	}
	if audio.ExpiresAt == nil && (audio.Data != "" || audio.Transcript != "") {
		return NewError(ErrorInvalidRequest, "invalid_generated_audio", "audio history references may only contain the ID", nil)
	}
	if exceeds(audio.ID, limits.IdentifierBytes) || exceeds(audio.Data, limits.MediaDataBytes) || exceeds(audio.Transcript, limits.TextBytes) {
		return NewError(ErrorInvalidRequest, "generated_audio_limit", "generated audio exceeds the configured limit", nil)
	}
	decoder := base64.NewDecoder(base64.StdEncoding.Strict(), strings.NewReader(audio.Data))
	if _, err := io.Copy(io.Discard, decoder); err != nil {
		return NewError(ErrorInvalidRequest, "invalid_generated_audio", "generated audio must be valid base64", err)
	}
	return nil
}
