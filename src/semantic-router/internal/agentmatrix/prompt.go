package agentmatrix

import (
	"fmt"
	"strings"
)

// PieceKind is what a part of a prompt is to its model.
type PieceKind string

const (
	PieceSettings PieceKind = "settings"
	PieceTurn     PieceKind = "turn" // whose words follow
	PieceTool     PieceKind = "tool"
	PieceSystem   PieceKind = "system"
	PieceUser     PieceKind = "user"
	PieceText     PieceKind = "text"
	PieceThinking PieceKind = "thinking"
	PieceCall     PieceKind = "call"
	PieceResult   PieceKind = "result"
)

// Piece is one part of a prompt.
type Piece struct {
	Kind PieceKind
	// At is where the request has the piece, such as messages.3.content.0.
	At string
	// Text is the piece as the model reads it, its opening included.
	Text string
	// Said is what the piece says without the wire around it: a text, a call's
	// arguments, a result. Name and ID are those of a tool, a call or a result.
	// Reasoning has an ID when it is the model's own.
	Said, Name, ID string

	// meaning is Text where the order of JSON members does not count.
	meaning string
	// ends marks a place where the provider can end a cached prefix by itself,
	// and marked one where the request asked for it. binds says of a setting that
	// the reasoning behind it is bound to it, as to everything that is no setting.
	ends, marked, binds bool
}

// Prompt is a request as its model reads it.
type Prompt []Piece

// turn opens the words of another role, unless role is speaking already.
func (prompt *Prompt) turn(role, at string) {
	for index := len(*prompt) - 1; index >= 0; index-- {
		if (*prompt)[index].Kind == PieceTurn {
			if (*prompt)[index].Said == role {
				return
			}
			break
		}
	}
	*prompt = append(*prompt, Piece{Kind: PieceTurn, At: at, Said: role, Text: "\n<" + role + ">\n"})
}

// Text is the whole prompt.
func (prompt Prompt) Text() string {
	var out strings.Builder
	for _, piece := range prompt {
		out.WriteString(piece.Text)
	}
	return out.String()
}

// tokens is the size of text for a model that reads four bytes to a token.
// Only its constancy matters: a prefix has the same size in every request.
func tokens(length int) int { return length / 4 }

// Parting describes the first place where next stops going on from previous,
// as far as previous was kept, and is "" where next begins with all of it.
func Parting(previous, next Prompt, kept int) string {
	before, after := previous.Text(), next.Text()
	before = before[:min(kept, len(before))]
	at := 0
	for at < len(before) && at < len(after) && before[at] == after[at] {
		at++
	}
	if at == len(before) {
		return ""
	}
	return fmt.Sprintf("the prompt parts from the step before after %d of the %d characters it could keep\n  before, %s: %s\n  now, %s: %s",
		at, len(before), previous.at(at), excerpt(before, at), next.at(at), excerpt(after, at))
}

// at is where the request has the character at offset of the prompt.
func (prompt Prompt) at(offset int) string {
	for _, piece := range prompt {
		if offset < len(piece.Text) {
			return piece.At
		}
		offset -= len(piece.Text)
	}
	return "the end"
}

// excerpt shows text around at, which it marks.
func excerpt(text string, at int) string {
	const around = 60
	return fmt.Sprintf("%q ▸ %q", text[max(0, at-around):at], text[at:min(len(text), at+around)])
}
