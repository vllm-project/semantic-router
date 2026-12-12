package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func decodeSignalRequest(t *testing.T, format llmprotocol.WireFormat, body string) *llmprotocol.Request {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, []byte(body))
	if err != nil {
		t.Fatalf("DecodeRequest(%s): %v", format, err)
	}
	return &request
}

func assertInputModalityFacts(t *testing.T, got, want classification.InputModalityFacts) {
	t.Helper()
	if got != want {
		t.Fatalf("InputModality = %+v, want %+v", got, want)
	}
}

func TestExtractSemanticRequestSignalsPreservesInlineImagesAcrossProtocols(t *testing.T) {
	const want = "data:image/png;base64,aGVsbG8="
	tests := []struct {
		name   string
		format llmprotocol.WireFormat
		body   string
	}{
		{
			name:   "chat completions",
			format: llmprotocol.OpenAIChatV1,
			body: `{"model":"vision-model","messages":[{"role":"user","content":[
				{"type":"image_url","image_url":{"url":"data:image/png;base64,aGVsbG8="}}
			]}]}`,
		},
		{
			name:   "responses",
			format: llmprotocol.OpenAIResponsesV1,
			body: `{"model":"vision-model","input":[{"type":"message","role":"user","content":[
				{"type":"input_image","image_url":"data:image/png;base64,aGVsbG8="}
			]}]}`,
		},
		{
			name:   "anthropic messages",
			format: llmprotocol.AnthropicMessagesV1,
			body: `{"model":"vision-model","max_tokens":32,"messages":[{"role":"user","content":[
				{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGVsbG8="}}
			]}]}`,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			request := decodeSignalRequest(t, test.format, test.body)
			snapshot := extractSemanticRequestSignals(request)
			if snapshot.FirstImageURL != want {
				t.Fatalf("FirstImageURL = %q, want %q", snapshot.FirstImageURL, want)
			}
		})
	}
}

func TestExtractSemanticRequestSignalsRejectsRemoteImageURL(t *testing.T) {
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{{
		Role: llmprotocol.RoleUser,
		Content: []llmprotocol.Content{{
			Kind: llmprotocol.ContentImage,
			URL:  "https://example.invalid/image.png",
		}},
	}}}
	snapshot := extractSemanticRequestSignals(request)
	if snapshot.FirstImageURL != "" {
		t.Fatalf("FirstImageURL = %q, remote URLs must not reach the classifier", snapshot.FirstImageURL)
	}
}

func TestExtractSemanticRequestSignalsCountsChatInputModalities(t *testing.T) {
	request := decodeSignalRequest(t, llmprotocol.OpenAIChatV1, `{
		"model": "vision-model",
		"messages": [
			{"role": "system", "content": "You are helpful."},
			{"role": "user", "content": [
				{"type": "text", "text": "what is in these?"},
				{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
				{"type": "input_audio", "input_audio": {"data": "aGVsbG8=", "format": "wav"}}
			]},
			{"role": "assistant", "content": "An image."},
			{"role": "user", "content": "and now text only"}
		]
	}`)
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{
		TextContentCount: 2, ImageContentCount: 1, AudioContentCount: 1,
	})
}

func TestExtractSemanticRequestSignalsTextOnlyChatHasNoMediaCounts(t *testing.T) {
	request := decodeSignalRequest(t, llmprotocol.OpenAIChatV1, `{"model":"m","messages":[{"role":"user","content":"hello"}]}`)
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{TextContentCount: 1})
}

// A Responses input_image referenced by file_id has no URL or inline data at
// ingress; the modality fact must still come from the neutral content kind.
func TestExtractSemanticRequestSignalsCountsResponsesFileIDImage(t *testing.T) {
	request := decodeSignalRequest(t, llmprotocol.OpenAIResponsesV1, `{
		"model": "vision-model",
		"input": [{"type": "message", "role": "user", "content": [
			{"type": "input_text", "text": "what is shown here?"},
			{"type": "input_image", "file_id": "file_abc123"}
		]}]
	}`)
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{
		TextContentCount: 1, ImageContentCount: 1,
	})
}

func TestExtractSemanticRequestSignalsCountsAnthropicInputModalities(t *testing.T) {
	request := decodeSignalRequest(t, llmprotocol.AnthropicMessagesV1, `{
		"model": "claude",
		"max_tokens": 32,
		"messages": [{"role": "user", "content": [
			{"type": "text", "text": "describe this"},
			{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}}
		]}]
	}`)
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{
		TextContentCount: 1, ImageContentCount: 1,
	})
}

// A document attachment counts as file input on every protocol that carries
// one, whether it arrives inline or as a short file reference.
func TestExtractSemanticRequestSignalsCountsFileInputAcrossProtocols(t *testing.T) {
	tests := []struct {
		name   string
		format llmprotocol.WireFormat
		body   string
	}{
		{
			name:   "chat completions inline file",
			format: llmprotocol.OpenAIChatV1,
			body: `{"model":"m","messages":[{"role":"user","content":[
				{"type":"text","text":"Hi!"},
				{"type":"file","file":{"filename":"question.txt","file_data":"data:text/plain;base64,MisyPT8="}}
			]}]}`,
		},
		{
			name:   "chat completions file id",
			format: llmprotocol.OpenAIChatV1,
			body: `{"model":"m","messages":[{"role":"user","content":[
				{"type":"text","text":"Hi!"},
				{"type":"file","file":{"file_id":"file_1"}}
			]}]}`,
		},
		{
			name:   "responses file id",
			format: llmprotocol.OpenAIResponsesV1,
			body: `{"model":"m","input":[{"type":"message","role":"user","content":[
				{"type":"input_text","text":"Hi!"},
				{"type":"input_file","file_id":"file_1"}
			]}]}`,
		},
		{
			name:   "anthropic document",
			format: llmprotocol.AnthropicMessagesV1,
			body: `{"model":"m","max_tokens":32,"messages":[{"role":"user","content":[
				{"type":"text","text":"Hi!"},
				{"type":"document","source":{"type":"file","file_id":"file_1"}}
			]}]}`,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			snapshot := extractSemanticRequestSignals(decodeSignalRequest(t, test.format, test.body))
			assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{
				TextContentCount: 1, FileContentCount: 1,
			})
		})
	}
}

// No ingress codec decodes a video part today, but the walker must already
// recognize the neutral video kind so a future codec lights the fact up.
func TestExtractSemanticRequestSignalsCountsNeutralVideoContent(t *testing.T) {
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{{
		Role:    llmprotocol.RoleUser,
		Content: []llmprotocol.Content{{Kind: llmprotocol.ContentVideo, URL: "https://example.com/a.mp4"}},
	}}}
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{VideoContentCount: 1})
}

// Input-modality facts are scoped to user turns: media carried by other roles
// is not input the request asks the model to consume.
func TestExtractSemanticRequestSignalsScopesInputModalitiesToUserMessages(t *testing.T) {
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "here is the picture"},
			{Kind: llmprotocol.ContentImage, URL: "https://example.com/reply.png"},
		}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "thanks"}}},
	}}
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{TextContentCount: 1})
}

// Whitespace-only text is not text input; the classify walk applies the same
// rule so preview and data plane agree on image_input AND NOT text_input.
func TestExtractSemanticRequestSignalsIgnoresWhitespaceOnlyText(t *testing.T) {
	request := decodeSignalRequest(t, llmprotocol.OpenAIChatV1, `{
		"model": "vision-model",
		"messages": [{"role": "user", "content": [
			{"type": "text", "text": "   "},
			{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
		]}]
	}`)
	snapshot := extractSemanticRequestSignals(request)
	assertInputModalityFacts(t, snapshot.InputModality, classification.InputModalityFacts{ImageContentCount: 1})
}
