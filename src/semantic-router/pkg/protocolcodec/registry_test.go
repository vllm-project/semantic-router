package protocolcodec

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestRegistryCapabilitiesForResolvesBuiltinFormats(t *testing.T) {
	registry := NewBuiltinRegistry()

	set, ok := registry.CapabilitiesFor(llmprotocol.OpenAIResponsesV1)
	if !ok {
		t.Fatalf("responses format did not resolve")
	}
	if !set.Supports(llmprotocol.CapabilityImageGeneration) {
		t.Fatalf("responses wire must advertise image_generation capability")
	}

	chat, ok := registry.CapabilitiesFor(llmprotocol.OpenAIChatV1)
	if !ok {
		t.Fatalf("chat format did not resolve")
	}
	if chat.Supports(llmprotocol.CapabilityImageGeneration) {
		t.Fatalf("chat wire must not advertise image_generation capability")
	}

	speech, ok := registry.CapabilitiesFor(llmprotocol.OpenAISpeechV1)
	if !ok {
		t.Fatalf("speech format did not resolve")
	}
	if !speech.Supports(llmprotocol.CapabilitySpeechGeneration) {
		t.Fatalf("speech wire must advertise speech_generation capability")
	}
	if speech.Supports(llmprotocol.CapabilityAudioOutput) {
		t.Fatalf("speech_generation must stay distinct from audio_output")
	}
	if chat.Supports(llmprotocol.CapabilitySpeechGeneration) {
		t.Fatalf("chat wire must not advertise speech_generation capability")
	}

	embeddings, ok := registry.CapabilitiesFor(llmprotocol.OpenAIEmbeddingsV1)
	if !ok {
		t.Fatalf("embeddings format did not resolve")
	}
	if !embeddings.Supports(llmprotocol.CapabilityEmbeddings) || embeddings.Supports(llmprotocol.CapabilityText) {
		t.Fatalf("embeddings wire must advertise embeddings and not text, got %v", embeddings.Names())
	}
	if chat.Supports(llmprotocol.CapabilityEmbeddings) {
		t.Fatalf("chat wire must not advertise embeddings capability")
	}
}

func TestRegistryCapabilitiesForUnknownFormat(t *testing.T) {
	registry := NewBuiltinRegistry()
	if _, ok := registry.CapabilitiesFor(llmprotocol.WireFormat("no.such.format")); ok {
		t.Fatalf("unknown format must not resolve")
	}
}
