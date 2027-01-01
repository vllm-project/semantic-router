package services

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
)

func TestIntentRequestResolveSignalInput_CollectsInputModalityFacts(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "text", "text": "what do you hear and see?"},
					{"type": "image_url", "image_url": map[string]string{"url": "https://example.com/a.png"}},
					{"type": "input_audio", "input_audio": map[string]string{"data": "aGVsbG8=", "format": "wav"}},
					{"type": "video_url", "video_url": map[string]string{"url": "https://example.com/a.mp4"}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, classification.InputModalityFacts{
		TextContentCount:  1,
		ImageContentCount: 1,
		AudioContentCount: 1,
		VideoContentCount: 1,
	}, input.requestFacts.InputModality)
}

func TestIntentRequestResolveSignalInput_CountsFileParts(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "text", "text": "Hi!"},
					{"type": "file", "file": map[string]string{"filename": "question.txt", "file_data": "data:text/plain;base64,MisyPT8="}},
					{"type": "input_file", "file_id": "file_1"},
					{"type": "document", "source": map[string]string{"type": "file", "file_id": "file_2"}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, classification.InputModalityFacts{
		TextContentCount: 1,
		FileContentCount: 3,
	}, input.requestFacts.InputModality)
}

func TestIntentRequestResolveSignalInput_TextOnlyFallbackSetsTextFact(t *testing.T) {
	req := IntentRequest{Text: "just plain text"}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, classification.InputModalityFacts{TextContentCount: 1}, input.requestFacts.InputModality)
}

func TestIntentRequestResolveSignalInput_PromotedSystemTextIsNotUserText(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role:    "system",
				Content: mustMessageContent(t, "You are helpful."),
			},
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "input_audio", "input_audio": map[string]string{"data": "aGVsbG8=", "format": "wav"}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, classification.InputModalityFacts{AudioContentCount: 1}, input.requestFacts.InputModality,
		"system text promoted into evaluation text must not count as user text input")
}

func TestIntentRequestResolveSignalInput_TopLevelTextWithImageOnlyMessagesCounts(t *testing.T) {
	req := IntentRequest{
		Text: "what is in this picture?",
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "image_url", "image_url": map[string]string{"url": "data:image/png;base64,aGVsbG8="}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, classification.InputModalityFacts{
		TextContentCount:  1,
		ImageContentCount: 1,
	}, input.requestFacts.InputModality)
}

func TestIntentRequestResolveSignalInput_NonUserMediaDoesNotCount(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "assistant",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "image_url", "image_url": map[string]string{"url": "https://example.com/a.png"}},
				}),
			},
			{
				Role:    "user",
				Content: mustMessageContent(t, "describe the picture you sent"),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, classification.InputModalityFacts{TextContentCount: 1}, input.requestFacts.InputModality)
}

func TestIntentRequestResolveSignalInput_WhitespaceOnlyTextIsNotTextInput(t *testing.T) {
	imageOnlyTurn := IntentMessage{
		Role: "user",
		Content: mustMessageContent(t, []map[string]interface{}{
			{"type": "text", "text": "   "},
			{"type": "image_url", "image_url": map[string]string{"url": "https://example.com/a.png"}},
		}),
	}

	req := IntentRequest{Messages: []IntentMessage{imageOnlyTurn}}
	input, err := req.resolveSignalInput()
	require.NoError(t, err)
	assert.Equal(t, classification.InputModalityFacts{ImageContentCount: 1}, input.requestFacts.InputModality)

	req = IntentRequest{Text: "   ", Messages: []IntentMessage{imageOnlyTurn}}
	input, err = req.resolveSignalInput()
	require.NoError(t, err)
	assert.Equal(t, classification.InputModalityFacts{ImageContentCount: 1}, input.requestFacts.InputModality,
		"a whitespace-only top-level text must not promote a text fact")
}

func TestIntentRequestResolveSignalInput_BareImagePartIsNotAnImage(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{{
			Role: "user",
			Content: mustMessageContent(t, []map[string]interface{}{
				{"type": "text", "text": "look"},
				{"type": "image", "source": map[string]string{"type": "base64", "data": "aGVsbG8="}},
			}),
		}},
	}
	input, err := req.resolveSignalInput()
	require.NoError(t, err)
	assert.Equal(t, classification.InputModalityFacts{TextContentCount: 1}, input.requestFacts.InputModality)
}
