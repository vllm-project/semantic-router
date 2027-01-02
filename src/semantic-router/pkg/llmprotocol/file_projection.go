package llmprotocol

import (
	"fmt"
	"slices"
)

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
	messages := request.Messages
	for i, message := range request.Messages {
		content, replaced := replaceContents(message.Content, kind, note)
		if replaced == 0 {
			continue
		}
		if count == 0 {
			messages = slices.Clone(request.Messages)
		}
		messages[i].Content = content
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

// replaceContents returns contents with a note for each of kind, those inside tool
// results included, and how many there were. It never edits the caller's slice, and
// returns it where there were none.
func replaceContents(contents []Content, kind ContentKind, note func(Content) string) ([]Content, int) {
	count := 0
	out := contents
	for i, content := range contents {
		replaced := 0
		switch {
		case content.Kind == kind:
			content = Content{Kind: ContentText, Text: note(content), Cache: content.Cache}
			replaced = 1
		case content.Kind == ContentToolResult && content.ToolResult != nil:
			result := *content.ToolResult
			if result.Content, replaced = replaceContents(result.Content, kind, note); replaced > 0 {
				content.ToolResult = &result
			}
		}
		if replaced == 0 {
			continue
		}
		if count == 0 {
			out = slices.Clone(contents)
		}
		out[i] = content
		count += replaced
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
