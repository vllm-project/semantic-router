package llmprotocol

import "strings"

// toolResultMediaLabels are the texts clients put before the media they move
// out of a tool result, compared case-insensitively. When the provider API
// takes only text in a tool result, as OpenAI-compatible Chat Completions
// does, OpenCode 1.x sends "Attached media from tool result:" with the images
// and PDFs of the tool results before it, and Pi, and the agents built on it,
// "Attached image(s) from tool result:" with their images. OpenCode 2.x puts
// the file's name before each (namesReadFile). The last label is the Router's own,
// which it reads in the calls of its algorithms and behind another Router.
var toolResultMediaLabels = []string{"attached media from tool result:", "attached image(s) from tool result:", "the tool results above returned these images."}

// MarkToolResultMedia marks the user messages that only carry the media of
// the tool results right before them: at least one image, audio, video or
// file part, and no text but a client's media label, the name of a file those
// results say they read, or an update of its instructions that OpenCode 2.x
// sends behind them. Such a message continues the tool loop, so it is
// ToolResultMedia and WithToolResults. A user message with any other text is
// the user's, even right after tool results.
func MarkToolResultMedia(messages []Message) {
	for index := 1; index < len(messages); index++ {
		previous := messages[index-1]
		if (previous.Role == RoleTool || previous.ToolResultMedia) && carriesOnlyToolResultMedia(messages[index], messages[:index]) {
			messages[index].ToolResultMedia = true
			messages[index].WithToolResults = true
		}
	}
}

func carriesOnlyToolResultMedia(message Message, before []Message) bool {
	if message.Role != RoleUser {
		return false
	}
	media := false
	for _, content := range message.Content {
		switch content.Kind {
		case ContentImage, ContentAudio, ContentVideo, ContentFile:
			media = true
		case ContentText:
			if !isToolResultMediaLabel(content.Text) && !namesReadFile(content.Text, before) {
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
	if text == "" || strings.HasPrefix(text, "<system-update>") && strings.HasSuffix(text, "</system-update>") {
		return true
	}
	for _, label := range toolResultMediaLabels {
		if strings.EqualFold(text, label) {
			return true
		}
	}
	return false
}

// namesReadFile reports whether text is the name of a file that one of the
// tool results at the end of messages says it read, as OpenCode 2.x's read
// tool does: "Image read successfully: docs/diagram.png [image/png]". The
// media follows in a user message behind the file's name. This was checked
// with OpenCode 2.7.0.
func namesReadFile(text string, messages []Message) bool {
	said := " read successfully: " + text + " ["
	for index := len(messages) - 1; index >= 0; index-- {
		message := messages[index]
		if message.Role != RoleTool && !message.ToolResultMedia {
			return false
		}
		for _, content := range message.Content {
			if content.ToolResult == nil {
				continue
			}
			for _, part := range content.ToolResult.Content {
				if part.Kind == ContentText && strings.Contains(part.Text, said) {
					return true
				}
			}
		}
	}
	return false
}
