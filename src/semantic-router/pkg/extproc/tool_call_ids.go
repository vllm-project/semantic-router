package extproc

import (
	"container/list"
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// A provider can put state in a tool-call id, as a gateway does with Gemini's
// thought signature in an id of some 440 characters, and needs that id back
// with the call's result. Clients keep ids only within limits of their own and
// rewrite longer ones, so the Router hands a client a short, stable id for
// such an id and restores the provider's id when the client sends it back.
const (
	// toolCallIDMaxLength is the longest provider id a client receives as is.
	toolCallIDMaxLength = 64
	// toolCallIDStoreLimit and toolCallIDStoreBytes bound the ids kept across
	// all sessions, by count and by size; the least recently used go first.
	toolCallIDStoreLimit = 1 << 16
	toolCallIDStoreBytes = 64 << 20
	// toolCallIDTTLWithoutIdleTimeout keeps ids of sessions that never idle
	// out, as protection with idle_timeout_seconds: 0 holds them.
	toolCallIDTTLWithoutIdleTimeout = 24 * time.Hour
)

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
// id, in that format's style. It depends on the id alone, so a buffered and a
// streamed reply agree, and for a Messages client it is the id the codec
// derives for a call from a backend of another format.
func shortToolCallID(id string, client llmprotocol.WireFormat) string {
	prefix := "call_"
	if client == llmprotocol.AnthropicMessagesV1 {
		prefix = "toolu_"
	}
	sum := sha256.Sum256([]byte(id))
	return prefix + hex.EncodeToString(sum[:12])
}

type toolCallIDKey struct {
	scope string // the session, as toolCallIDScope gives it
	id    string // the id the client holds
}

type toolCallIDEntry struct {
	key      toolCallIDKey
	original string // the provider's id
	model    string // the model whose reply carried it
	expires  time.Time
}

func (entry *toolCallIDEntry) size() int {
	return len(entry.key.scope) + len(entry.key.id) + len(entry.original) + len(entry.model)
}

// toolCallIDStore keeps the provider ids clients hold in short form, per
// session, for as long as the session stays in use.
type toolCallIDStore struct {
	mu      sync.Mutex
	entries map[toolCallIDKey]*list.Element
	order   *list.List // front: most recently used
	limit   int
	budget  int // bytes
	bytes   int
}

func newToolCallIDStore(limit, budget int) *toolCallIDStore {
	return &toolCallIDStore{entries: make(map[toolCallIDKey]*list.Element), order: list.New(), limit: limit, budget: budget}
}

// routerToolCallIDs is process memory, as Router session state is without a
// shared state store.
var routerToolCallIDs = newToolCallIDStore(toolCallIDStoreLimit, toolCallIDStoreBytes)

func resetToolCallIDsForTesting() {
	routerToolCallIDs = newToolCallIDStore(toolCallIDStoreLimit, toolCallIDStoreBytes)
}

func (store *toolCallIDStore) put(key toolCallIDKey, original, model string, ttl time.Duration, now time.Time) {
	store.mu.Lock()
	defer store.mu.Unlock()
	if element, ok := store.entries[key]; ok {
		entry := element.Value.(*toolCallIDEntry)
		store.bytes -= entry.size()
		entry.original, entry.model, entry.expires = original, model, now.Add(ttl)
		store.bytes += entry.size()
		store.order.MoveToFront(element)
	} else {
		entry := &toolCallIDEntry{key: key, original: original, model: model, expires: now.Add(ttl)}
		store.entries[key] = store.order.PushFront(entry)
		store.bytes += entry.size()
	}
	for store.order.Len() > store.limit || store.bytes > store.budget {
		store.remove(store.order.Back())
	}
	for oldest := store.order.Back(); oldest != nil && oldest.Value.(*toolCallIDEntry).expires.Before(now); oldest = store.order.Back() {
		store.remove(oldest)
	}
}

// get returns the entry for key and keeps it for another ttl: a session that
// keeps using its ids keeps them.
func (store *toolCallIDStore) get(key toolCallIDKey, ttl time.Duration, now time.Time) (toolCallIDEntry, bool) {
	store.mu.Lock()
	defer store.mu.Unlock()
	element, ok := store.entries[key]
	if !ok {
		return toolCallIDEntry{}, false
	}
	entry := element.Value.(*toolCallIDEntry)
	if entry.expires.Before(now) {
		store.remove(element)
		return toolCallIDEntry{}, false
	}
	entry.expires = now.Add(ttl)
	store.order.MoveToFront(element)
	return *entry, true
}

func (store *toolCallIDStore) remove(element *list.Element) {
	entry := element.Value.(*toolCallIDEntry)
	delete(store.entries, entry.key)
	store.bytes -= entry.size()
	store.order.Remove(element)
}

// toolCallIDScope names the session a request belongs to for its tool-call
// ids, beside the user it is authenticated as. A request without a session
// that repeats across requests has none, so its ids go as the provider sent
// them.
func toolCallIDScope(ctx *RequestContext) string {
	if ctx == nil || ctx.SessionID == "" || ctx.SessionProvenance == SessionProvenanceRequestID {
		return ""
	}
	sum := sha256.Sum256([]byte(extractUserID(ctx) + "\x00" + ctx.SessionID))
	return hex.EncodeToString(sum[:16])
}

// toolCallIDTTL is how long a session keeps its ids unused: protection's
// idle timeout, the time a session's state lives.
func (r *OpenAIRouter) toolCallIDTTL() time.Duration {
	seconds := selection.DefaultSessionAwareConfig().IdleTimeoutSeconds
	if r != nil && r.Config != nil && r.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds != nil {
		seconds = *r.Config.RouterLearning.Protection.Tuning.IdleTimeoutSeconds
	}
	if seconds <= 0 {
		return toolCallIDTTLWithoutIdleTimeout
	}
	return time.Duration(seconds) * time.Second
}

// toolCallIDShortener returns the id a client receives for each provider
// tool-call id in a reply of the model servedBy gives: a short id, recorded
// for the session, for one that needs it, and any other id as it is. It is
// nil when the request has no session to record ids for.
func (r *OpenAIRouter) toolCallIDShortener(ctx *RequestContext, servedBy func() string) func(string) string {
	scope := toolCallIDScope(ctx)
	if scope == "" {
		return nil
	}
	client, ttl := ctx.SourceFormat, r.toolCallIDTTL()
	return func(id string) string {
		if !toolCallIDNeedsShortID(id) {
			return id
		}
		short := shortToolCallID(id, client)
		routerToolCallIDs.put(toolCallIDKey{scope: scope, id: short}, id, servedBy(), ttl, time.Now())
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
	scope := toolCallIDScope(ctx)
	if scope == "" || model == "" {
		return request
	}
	ttl, now := r.toolCallIDTTL(), time.Now()
	restore := func(id string) (string, bool) {
		if id == "" {
			return id, false
		}
		entry, ok := routerToolCallIDs.get(toolCallIDKey{scope: scope, id: id}, ttl, now)
		if !ok || entry.model != model {
			return id, false
		}
		return entry.original, true
	}
	var messages []llmprotocol.Message
	for index, message := range request.Messages {
		var contents []llmprotocol.Content
		for position, content := range message.Content {
			switch {
			case content.ToolCall != nil:
				if original, ok := restore(content.ToolCall.ID); ok {
					call := *content.ToolCall
					call.ID = original
					content.ToolCall = &call
				} else {
					continue
				}
			case content.ToolResult != nil:
				if original, ok := restore(content.ToolResult.CallID); ok {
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
