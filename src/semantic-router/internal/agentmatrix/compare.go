package agentmatrix

import (
	"fmt"
	"strings"
)

// Render is a request as the model of its own API would read it: what the
// client said, to compare with what reached a provider.
func Render(family Family, body []byte) Prompt {
	x := &exchange{Request: Request{Body: body}, members: object(body), session: &Session{sealed: map[string]seal{}}}
	return family.read(x)
}

// Differences lists what a provider's prompt lacks of what the client said, and
// what it holds that the client did not say: texts, calls with their arguments,
// results and tools. A translation may join texts and may give them to another
// role, so the words are compared in their order and not their places.
func Differences(client, provider Prompt) []string {
	var out []string
	var heard strings.Builder
	for _, piece := range provider {
		heard.WriteString(spoken(piece))
		heard.WriteByte('\n')
	}
	rest := heard.String()
	var more strings.Builder
	for _, piece := range client {
		words := spoken(piece)
		if words == "" {
			continue
		}
		at := strings.Index(rest, words)
		if at < 0 {
			out = append(out, fmt.Sprintf("lost, or out of its place, %s: %.120q", piece.At, words))
			continue
		}
		more.WriteString(rest[:at])
		rest = rest[at+len(words):]
	}
	more.WriteString(rest)
	if made := strings.TrimSpace(more.String()); made != "" {
		out = append(out, fmt.Sprintf("the client never said: %.200q", made))
	}
	return append(out, toolDifferences(client, provider)...)
}

// Demoted lists the client's instructions that the provider's model doesn't read
// as instructions: a system or developer message that became the user's words.
func Demoted(client, provider Prompt) []string {
	var heard strings.Builder
	for _, piece := range provider {
		if piece.Kind == PieceSystem {
			heard.WriteString(spoken(piece))
			heard.WriteByte('\n')
		}
	}
	var out []string
	for _, piece := range client {
		if piece.Kind == PieceSystem && !strings.Contains(heard.String(), spoken(piece)) {
			out = append(out, fmt.Sprintf("%s: %.80q", piece.At, piece.Said))
		}
	}
	return out
}

// spoken is what a piece says, a call's arguments by their meaning.
func spoken(piece Piece) string {
	switch piece.Kind {
	case PieceCall:
		return Sorted([]byte(piece.Said))
	case PieceSystem, PieceUser, PieceText, PieceResult:
		return strings.TrimSpace(piece.Said)
	}
	return ""
}

func toolDifferences(client, provider Prompt) []string {
	offered := map[string]string{}
	for _, piece := range provider {
		if piece.Kind == PieceTool {
			offered[piece.Name] = Sorted([]byte(piece.Said))
		}
	}
	var out []string
	for _, piece := range client {
		if piece.Kind != PieceTool {
			continue
		}
		schema, ok := offered[find(provider, piece.Name)]
		if !ok {
			out = append(out, "lost the tool "+piece.Name)
		} else if want := Sorted([]byte(piece.Said)); schema != want {
			out = append(out, fmt.Sprintf("the schema of %s changed from %s to %s", piece.Name, want, schema))
		}
	}
	return out
}

// Thoughts counts the reasoning of the model's own that a prompt gives back to
// it for the turn in progress, the part after words, the user's last ones.
// Other text can reach the model in the user's name after them.
func Thoughts(prompt Prompt, words string) int {
	count := 0
	for index := len(prompt) - 1; index >= 0 && (prompt[index].Kind != PieceUser || !strings.Contains(prompt[index].Said, words)); index-- {
		if prompt[index].Kind == PieceThinking && prompt[index].ID != "" {
			count++
		}
	}
	return count
}
