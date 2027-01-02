package llmprotocol

// GeneratedAudio distinguishes a provider-generated audio artifact from
// ordinary audio input. A history reference has only an ID; a complete
// artifact also has its expiry, original encoded data and transcript.
// Codecs own wire member presence and must never invent missing metadata.
type GeneratedAudio struct {
	ID         string
	Data       string
	Transcript string
	ExpiresAt  *int64
}
