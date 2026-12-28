package llmprotocol

import "strings"

// toolResultMediaLabels are the texts clients put before the media they move
// out of a tool result, compared case-insensitively. When the provider API
// takes only text in a tool result, as OpenAI-compatible Chat Completions
// does, opencode sends "Attached media from tool result:" with the images and
// PDFs of the tool results before it, and Pi, and the agents built on it,
// "Attached image(s) from tool result:" with their images.
var toolResultMediaLabels = []string{"attached media from tool result:", "attached image(s) from tool result:"}

// MarkToolResultMedia marks the user messages that only carry the media of
// the tool results right before them: at least one image, audio, video or
// file part, and no text but a client's media label. Such a message continues
// the tool loop, so it is ToolResultMedia and WithToolResults. A user message
// with any other text is the user's, even right after tool results.
func MarkToolResultMedia(messages []Message) {
	for index := 1; index < len(messages); index++ {
		previous := messages[index-1]
		if (previous.Role == RoleTool || previous.ToolResultMedia) && carriesOnlyToolResultMedia(messages[index]) {
			messages[index].ToolResultMedia = true
			messages[index].WithToolResults = true
		}
	}
}

func carriesOnlyToolResultMedia(message Message) bool {
	if message.Role != RoleUser {
		return false
	}
	media := false
	for _, content := range message.Content {
		switch content.Kind {
		case ContentImage, ContentAudio, ContentVideo, ContentFile:
			media = true
		case ContentText:
			if !isToolResultMediaLabel(content.Text) {
				return false
			}
		default:
			return false
		}
	}
	return media
}

func isToolResultMediaLabel(text string) bool {
	text = strings.TrimSpace(text)
	if text == "" {
		return true
	}
	for _, label := range toolResultMediaLabels {
		if strings.EqualFold(text, label) {
			return true
		}
	}
	return false
}
