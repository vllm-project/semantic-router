package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A provider can put state in a tool-call id, as a gateway does with Gemini's
// thought signature in an id of some 440 characters, and needs that id back
// with the call's result. Clients keep ids only within limits of their own and
// rewrite longer ones, so the Router hands a client a short, stable id for
// such an id and restores the provider's id when the client sends it back.

// toolCallIDMaxLength is the longest provider id a client receives as is.
const toolCallIDMaxLength = 64

// toolCallIDNeedsShortID reports whether a client should receive id in short
// form: one over toolCallIDMaxLength characters, or with characters other
// than letters, digits, "_" and "-", which clients rewrite.
func toolCallIDNeedsShortID(id string) bool {
	if len(id) > toolCallIDMaxLength {
		return true
	}
	return strings.IndexFunc(id, func(r rune) bool { return !toolCallIDRune(r) }) >= 0
}

func toolCallIDRune(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-'
}

// shortToolCallID is the id a client of the format receives for a provider
// id: "call" and 24 hex characters, letters and digits only since OpenClaw
// strips "_" from the ids it keeps, or for a Messages client "toolu_" and 24
// hex characters, the id the codec derives for a call from a backend of
// another format. It depends on the id alone, so a buffered and a streamed
// reply agree.
func shortToolCallID(id string, client llmprotocol.WireFormat) string {
	prefix := "call"
	if client == llmprotocol.AnthropicMessagesV1 {
		prefix = "toolu_"
	}
	sum := sha256.Sum256([]byte(id))
	return prefix + hex.EncodeToString(sum[:12])
}

// issuedShortToolCallID is the short id the Router issued that id may stand
// for: id itself, "call" and the rest for "call_" and the rest, the form of an
// earlier build that a proxy may still restore, and "toolu_" and the rest for
// a Messages id stripped of its "_". An id the session never issued is found
// in none of these forms and goes as the client sent it.
func issuedShortToolCallID(id string) string {
	if rest, ok := strings.CutPrefix(id, "call_"); ok {
		return "call" + rest
	}
	if rest, ok := strings.CutPrefix(id, "toolu"); ok && !strings.HasPrefix(rest, "_") {
		return "toolu_" + rest
	}
	return id
}

// shortToolCallIDForm reports whether id could be one shortToolCallID made. The
// ids providers give their own calls hardly ever are: Anthropic's go on in
// mixed case, and OpenAI's have an "_" after "call".
func shortToolCallIDForm(id string) bool {
	rest, ok := strings.CutPrefix(id, "toolu_")
	if !ok {
		rest, ok = strings.CutPrefix(id, "call")
	}
	return ok && len(rest) == 24 && strings.IndexFunc(rest, func(r rune) bool { return (r < '0' || r > '9') && (r < 'a' || r > 'f') }) < 0
}

// routerToolCallIDs keeps, per session, the provider id behind each short id
// a client holds.
var routerToolCallIDs = newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)

func resetToolCallIDsForTesting() {
	routerToolCallIDs = newSessionMemo("tool-call-ids", sessionMemoLimit, sessionMemoBytes)
}

// toolCallIDShortener returns the id a client receives for each provider
// tool-call id in a reply of the model servedBy gives: a short id, recorded
// for the session, for one that needs it, and any other id as it is. It is
// nil when the request has no session to record ids for.
func (r *OpenAIRouter) toolCallIDShortener(ctx *RequestContext, servedBy func() string) func(string) string {
	scopes := sessionMemoScopes(ctx)
	if len(scopes) == 0 {
		return nil
	}
	client, ttl := ctx.SourceFormat, r.sessionMemoTTL()
	return func(id string) string {
		if !toolCallIDNeedsShortID(id) {
			return id
		}
		short := shortToolCallID(id, client)
		for _, scope := range scopes {
			routerToolCallIDs.put(sessionMemoKey{scope: scope, id: short}, id, servedBy(), ttl, time.Now())
		}
		return short
	}
}

// shortenResponseToolCallIDs gives the response's tool calls the ids the
// client receives and reports whether any changed.
func shortenResponseToolCallIDs(response *llmprotocol.Response, shorten func(string) string) bool {
	if shorten == nil {
		return false
	}
	changed := shortenOutputToolCallIDs(response.Output, shorten)
	for _, alternative := range response.Alternatives {
		changed = shortenOutputToolCallIDs(alternative, shorten) || changed
	}
	return changed
}

func shortenOutputToolCallIDs(items []llmprotocol.OutputItem, shorten func(string) string) bool {
	changed := false
	for index := range items {
		for position, content := range items[index].Content {
			if call := shortenToolCallID(content.ToolCall, shorten); call != content.ToolCall {
				items[index].Content[position].ToolCall = call
				changed = true
			}
		}
	}
	return changed
}

// projectToolCallIDs sends model the provider id of each tool call it made
// that the client holds by a short id, in the call and in its result. Every
// other id, those of other models' calls and those the session does not
// know, goes as the client sent it.
func (r *OpenAIRouter) projectToolCallIDs(ctx *RequestContext, request llmprotocol.Request, model string) llmprotocol.Request {
	scope := sessionMemoScope(ctx)
	if scope == "" || model == "" {
		return request
	}
	ttl, now, newest := r.sessionMemoTTL(), time.Now(), newestReply(request.Messages)
	restore := func(index int, id string) (string, bool) {
		short := issuedShortToolCallID(id)
		if !shortToolCallIDForm(short) {
			return id, false
		}
		entry, ok := routerToolCallIDs.getHeld(sessionMemoKey{scope: scope, id: short}, index >= newest, ttl, now)
		if !ok || entry.model != model {
			return id, false
		}
		return entry.value, true
	}
	var messages []llmprotocol.Message
	for index, message := range request.Messages {
		var contents []llmprotocol.Content
		for position, content := range message.Content {
			switch {
			case content.ToolCall != nil:
				if original, ok := restore(index, content.ToolCall.ID); ok {
					call := *content.ToolCall
					call.ID = original
					content.ToolCall = &call
				} else {
					continue
				}
			case content.ToolResult != nil:
				if original, ok := restore(index, content.ToolResult.CallID); ok {
					result := *content.ToolResult
					result.CallID = original
					content.ToolResult = &result
				} else {
					continue
				}
			default:
				continue
			}
			if contents == nil {
				contents = append([]llmprotocol.Content(nil), message.Content...)
			}
			contents[position] = content
		}
		if contents == nil {
			continue
		}
		if messages == nil {
			messages = append([]llmprotocol.Message(nil), request.Messages...)
		}
		messages[index].Content = contents
	}
	if messages == nil {
		return request
	}
	request.Messages = messages
	request.Generation++ // The source envelope still carries the client's ids.
	return request
}
