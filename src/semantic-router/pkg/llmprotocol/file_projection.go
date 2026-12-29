package llmprotocol

import "fmt"

// ProjectUnreadableFiles replaces each file in the conversation, in a message
// or inside a tool result, with a short note saying it was not sent. A coding
// agent that reads a PDF returns it as a file in a tool result, and every later
// call resends that result, so a model without file input would otherwise fail
// the rest of the session. With the note the agent can read the file another
// way. The caller applies it only when the operator lists
// LossyFieldUnreadableFile and the selected model declares no file input, and
// must report the returned diagnostic.
func ProjectUnreadableFiles(request Request, target WireFormat) (Request, Diagnostics) {
	return projectUnreadable(request, target, ContentFile, LossyFieldUnreadableFile, "files", unreadableFileNote)
}

// UnreadableImageField names, in a diagnostic, images that the selected model
// cannot read (ProjectUnreadableImages).
const UnreadableImageField = "content.image"

// ProjectUnreadableImages replaces each image in the conversation, in a message
// or inside a tool result, with a line that says so. Codex, OpenCode, Pi and
// OpenClaw do the same for a model they know to read no images. The caller must
// report the returned diagnostic.
func ProjectUnreadableImages(request Request, target WireFormat) (Request, Diagnostics) {
	return projectUnreadable(request, target, ContentImage, UnreadableImageField, "images", unreadableImageNote)
}

// projectUnreadable replaces every content of kind with its note. The note of a
// content is the same in every request, so what a provider has cached stays.
func projectUnreadable(request Request, target WireFormat, kind ContentKind, field, plural string, note func(Content) string) (Request, Diagnostics) {
	count := 0
	messages := make([]Message, len(request.Messages))
	for i, message := range request.Messages {
		var replaced int
		message.Content, replaced = replaceContents(message.Content, kind, note)
		messages[i] = message
		count += replaced
	}
	if count == 0 {
		return request, nil
	}
	projected := request
	projected.Messages = messages
	projected.Generation++ // The source envelope still carries them.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  field,
		Action: DiagnosticDropped,
		Reason: fmt.Sprintf("%d %s the selected model cannot read sent as a note", count, plural),
	}}
}

func replaceContents(contents []Content, kind ContentKind, note func(Content) string) ([]Content, int) {
	count := 0
	out := make([]Content, len(contents))
	for i, content := range contents {
		switch {
		case content.Kind == kind:
			content = Content{Kind: ContentText, Text: note(content), Cache: content.Cache}
			count++
		case content.Kind == ContentToolResult && content.ToolResult != nil:
			inner, replaced := replaceContents(content.ToolResult.Content, kind, note)
			if replaced > 0 {
				result := *content.ToolResult
				result.Content = inner
				content.ToolResult = &result
				count += replaced
			}
		}
		out[i] = content
	}
	if count == 0 {
		return contents, 0
	}
	return out, count
}

func unreadableFileNote(file Content) string {
	name := file.Filename
	if name == "" {
		name = file.MediaType
	}
	if name == "" {
		name = "file"
	}
	return fmt.Sprintf("A file (%s) was not sent because the selected model cannot read files.", name)
}

func unreadableImageNote(image Content) string {
	kind := ""
	if image.MediaType != "" {
		kind = " (" + image.MediaType + ")"
	}
	return "[An image" + kind + " was left out here, because you cannot read images. Go on without it, and say so if you need what it shows.]"
}
