package llmprotocol

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestGeneratedAudioNeutralContract(t *testing.T) {
	limits := DefaultPolicy().Limits
	limits.IdentifierBytes, limits.MediaDataBytes, limits.TextBytes = 128, 32, 128
	request := validSemanticRequest()
	reference := Content{Kind: ContentGeneratedAudio, GeneratedAudio: &GeneratedAudio{ID: "audio_1"}}
	request.Messages = append(request.Messages, Message{Role: RoleAssistant, Content: []Content{reference}})
	if err := ValidateRequest(request, limits); err != nil {
		t.Fatal(err)
	}
	required := RequiredCapabilities(request)
	if !required.Supports(CapabilityAudioOutput) || required.Supports(CapabilityAudioInput) {
		t.Fatalf("history requires %v", required.Names())
	}
	partial := reference
	partial.GeneratedAudio = &GeneratedAudio{ID: "audio_1", Data: "YQ=="}
	request.Messages[1].Content[0] = partial
	requireLLMProtocolErrorCode(t, ValidateRequest(request, limits), "invalid_generated_audio")
	request.Messages[1].Content[0] = reference
	request.Messages[1].Role = RoleUser
	requireLLMProtocolErrorCode(t, ValidateRequest(request, limits), "invalid_role_content")
	request.Messages[1].Role = RoleAssistant
	request.Instructions = []InstructionBlock{{Role: RoleSystem, Content: []Content{reference}}}
	requireLLMProtocolErrorCode(t, ValidateRequest(request, limits), "invalid_instruction_content")

	response := Response{
		Generation: 1, ID: "response", StopReason: StopEndTurn,
		Output: []OutputItem{{ID: "item", Role: RoleAssistant, Content: []Content{reference}}},
		Usage:  Usage{State: UsageUnavailable},
	}
	requireLLMProtocolErrorCode(t, ValidateResponse(response, limits), "incomplete_generated_audio_output")
	audio := &GeneratedAudio{ID: "audio_1", Data: "YQ==", Transcript: "hello", ExpiresAt: Int64(123)}
	content := Content{Kind: ContentGeneratedAudio, GeneratedAudio: audio}
	response.Output[0].Content[0] = content
	if err := ValidateResponse(response, limits); err != nil {
		t.Fatal(err)
	}
	required = RequiredResponseCapabilities(response)
	if !required.Supports(CapabilityAudioOutput) || required.Supports(CapabilityAudioInput) {
		t.Fatalf("output requires %v", required.Names())
	}
	if required := RequiredEventCapabilities(Event{Content: &content}); !required.Supports(CapabilityAudioOutput) {
		t.Fatalf("event requires %v", required.Names())
	}
	if got := response.AssistantText(nil); got != "" {
		t.Fatalf("audio data or transcript leaked into assistant text, got %q", got)
	}

	content.Kind = ContentText
	response.Output[0].Content[0] = content
	requireLLMProtocolErrorCode(t, ValidateResponse(response, limits), "invalid_generated_audio")
	content.Kind = ContentGeneratedAudio
	response.Output[0].Content[0] = content
	// Validate each independently of the memory budget.
	for _, tc := range []struct {
		field, code string
		mutate      func(*GeneratedAudio)
	}{
		{"id", "generated_audio_limit", func(a *GeneratedAudio) { a.ID = strings.Repeat("x", limits.IdentifierBytes+1) }},
		{"data", "generated_audio_limit", func(a *GeneratedAudio) { a.Data = strings.Repeat("x", limits.MediaDataBytes+1) }},
		{"transcript", "generated_audio_limit", func(a *GeneratedAudio) { a.Transcript = strings.Repeat("x", limits.TextBytes+1) }},
		{"base64", "invalid_generated_audio", func(a *GeneratedAudio) { a.Data = "!" }},
	} {
		t.Run(tc.field, func(t *testing.T) {
			cloned := *audio
			tc.mutate(&cloned)
			response.Output[0].Content[0].GeneratedAudio = &cloned
			requireLLMProtocolErrorCode(t, ValidateResponse(response, limits), tc.code)
		})
	}
}

func TestAbsentGeneratedAudioDoesNotChangeSerializedContent(t *testing.T) {
	encoded, err := json.Marshal(Content{Kind: ContentText, Text: "hello"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(encoded), "GeneratedAudio") {
		t.Fatalf("ordinary content gained an audio field: %s", encoded)
	}
}
