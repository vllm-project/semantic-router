package memory

import (
	"context"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync/atomic"
	"time"

	"github.com/openai/openai-go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// SDKMessageContent extracts the plain-text content from an SDK message union.
func SDKMessageContent(msg openai.ChatCompletionMessageParamUnion) string {
	switch {
	case msg.OfUser != nil:
		return extractUserContentString(msg.OfUser.Content)
	case msg.OfSystem != nil:
		return extractSystemContentString(msg.OfSystem.Content)
	case msg.OfAssistant != nil:
		return extractAssistantContentString(msg.OfAssistant.Content)
	default:
		return ""
	}
}

func extractUserContentString(c openai.ChatCompletionUserMessageParamContentUnion) string {
	if c.OfString.Value != "" {
		return c.OfString.Value
	}
	var parts []string
	for _, p := range c.OfArrayOfContentParts {
		if p.OfText != nil {
			parts = append(parts, p.OfText.Text)
		}
	}
	return strings.Join(parts, " ")
}

func extractSystemContentString(c openai.ChatCompletionSystemMessageParamContentUnion) string {
	if c.OfString.Value != "" {
		return c.OfString.Value
	}
	var parts []string
	for _, p := range c.OfArrayOfContentParts {
		if p.Text != "" {
			parts = append(parts, p.Text)
		}
	}
	return strings.Join(parts, " ")
}

func extractAssistantContentString(c openai.ChatCompletionAssistantMessageParamContentUnion) string {
	if c.OfString.Value != "" {
		return c.OfString.Value
	}
	var parts []string
	for _, p := range c.OfArrayOfContentParts {
		if p.OfText != nil {
			parts = append(parts, p.OfText.Text)
		}
	}
	return strings.Join(parts, " ")
}

// sdkUserMessage constructs an SDK user message from a plain string.
func sdkUserMessage(content string) openai.ChatCompletionMessageParamUnion {
	return openai.ChatCompletionMessageParamUnion{
		OfUser: &openai.ChatCompletionUserMessageParam{
			Content: openai.ChatCompletionUserMessageParamContentUnion{
				OfString: openai.String(content),
			},
		},
	}
}

// sdkAssistantMessage constructs an SDK assistant message from a plain string.
func sdkAssistantMessage(content string) openai.ChatCompletionMessageParamUnion {
	return openai.ChatCompletionMessageParamUnion{
		OfAssistant: &openai.ChatCompletionAssistantMessageParam{
			Content: openai.ChatCompletionAssistantMessageParamContentUnion{
				OfString: openai.String(content),
			},
		},
	}
}

// SDKMessageForRole constructs an SDK message for the given role and content.
func SDKMessageForRole(role, content string) openai.ChatCompletionMessageParamUnion {
	switch role {
	case "system":
		return openai.ChatCompletionMessageParamUnion{
			OfSystem: &openai.ChatCompletionSystemMessageParam{
				Content: openai.ChatCompletionSystemMessageParamContentUnion{
					OfString: openai.String(content),
				},
			},
		}
	case "assistant":
		return sdkAssistantMessage(content)
	default:
		return sdkUserMessage(content)
	}
}

// =============================================================================
// Memory Chunk Store
// =============================================================================

// DefaultSessionWindowSize is the number of turns included in each session
// chunk. A sliding window of this size is stored every DefaultSessionStride
// turns, creating overlapping chunks for better multi-hop retrieval coverage.
const DefaultSessionWindowSize = 5

// DefaultSessionStride is how often (in turns) a session chunk is stored.
// Stride < WindowSize creates overlapping windows so facts at window
// boundaries still appear together in at least one chunk.
const DefaultSessionStride = 3

// A stored turn reads "Q: <user>\nA: <assistant>", and a session chunk joins
// its turns with sessionTurnSeparator.
const (
	turnQuestionPrefix   = "Q: "
	turnAnswerPrefix     = "A: "
	sessionTurnSeparator = "\n---\n"
	turnChunkSource      = "conversation"
	// Windows stored as "session_window" predate escaped turn boundaries.
	sessionChunkSource         = "session_window_v2"
	answerEscapedTurnSource    = "conversation_v2"
	answerEscapedSessionSource = "session_window_v3"
	escapedTurnSource          = "conversation_v3"
	escapedSessionSource       = "session_window_v4"
)

// MemoryExtractor stores conversation turns directly in the vector store.
// No LLM extraction is performed -- the original user question and assistant
// response (with think tags stripped) are embedded and stored as-is, preserving
// full conversation fidelity with zero additional inference cost.
//
// In addition to per-turn chunks, a session-level rolling window chunk is
// stored every N turns (default 5) to improve multi-hop retrieval.
//
// Usage:
//
//	store := NewMemoryChunkStore(milvusStore)
//	count, err := store.ProcessResponseWithHistoryCount(ctx, sessionID, userID, userMsg, assistantMsg, history)
type MemoryExtractor struct {
	store             Store
	sessionWindowSize int
	sessionStride     int
}

// NewMemoryChunkStore creates a MemoryExtractor backed by the given Store.
// Unlike the previous LLM-based extractor, this requires no external model
// endpoint -- conversation chunks are embedded and stored directly.
func NewMemoryChunkStore(store Store) *MemoryExtractor {
	if store == nil {
		return nil
	}
	return &MemoryExtractor{
		store:             store,
		sessionWindowSize: DefaultSessionWindowSize,
		sessionStride:     DefaultSessionStride,
	}
}

// =============================================================================
// Think-Tag Stripping
// =============================================================================

var (
	thinkClosedPattern   = regexp.MustCompile(`(?s)<think>.*?</think>\s*`)
	thinkUnclosedPattern = regexp.MustCompile(`(?s)<think>.*`)
	memoryIDSequence     atomic.Uint64
)

// StripThinkTags removes <think>...</think> blocks (and unclosed <think> tails)
// from LLM output. This is a safety net for backends that embed reasoning in
// the content field instead of the separate reasoning_content field.
func StripThinkTags(s string) string {
	s = thinkClosedPattern.ReplaceAllString(s, "")
	s = thinkUnclosedPattern.ReplaceAllString(s, "")
	return strings.TrimSpace(s)
}

// =============================================================================
// Direct Chunk Storage
// =============================================================================

// ProcessResponse stores the current conversation turn without prior history.
func (e *MemoryExtractor) ProcessResponse(
	ctx context.Context,
	sessionID string,
	userID string,
	userMessage string,
	assistantResponse string,
) error {
	return e.ProcessResponseWithHistory(ctx, sessionID, userID, userMessage, assistantResponse, nil)
}

// ProcessResponseWithHistory stores the current turn and any due session chunk.
// Call ProcessResponseWithHistoryCount when the successful-write count is needed.
func (e *MemoryExtractor) ProcessResponseWithHistory(
	ctx context.Context,
	sessionID string,
	userID string,
	userMessage string,
	assistantResponse string,
	history []openai.ChatCompletionMessageParamUnion,
) error {
	_, err := e.ProcessResponseWithHistoryCount(ctx, sessionID, userID, userMessage, assistantResponse, history)
	return err
}

// ProcessResponseWithHistoryCount stores the current conversation turn directly in
// the vector store (Q: ... / A: ...) and, every N turns, a session-level
// rolling window chunk that concatenates recent turns for multi-hop retrieval.
// assistantResponse is raw prose. Use StoreAssistantTurn for a structured answer
// whose prose has already been cleaned separately from its tool arguments.
//
// The session chunk is built from the conversation history (obtained from the
// Response API's previous_response_id chain) plus the current turn. This gives
// retrieval a broader context window to match multi-hop queries that span
// multiple turns.
//
// Low-entropy turns are skipped for per-turn storage but still counted toward
// the session window trigger.
// The returned count is the number of chunks successfully stored. A write failure
// is returned even if an earlier chunk succeeded; successful writes are not rolled back.
func (e *MemoryExtractor) ProcessResponseWithHistoryCount(
	ctx context.Context,
	_ string, // sessionID (unused, kept for interface compatibility)
	userID string,
	userMessage string,
	assistantResponse string,
	history []openai.ChatCompletionMessageParamUnion,
) (int, error) {
	return e.storeAssistantTurn(ctx, userID, userMessage, history, func() string {
		return StripThinkTags(assistantResponse)
	})
}

// StoreAssistantTurn stores a rendered current answer, including literal tool
// arguments. The caller has already stripped inline reasoning from its prose.
func (e *MemoryExtractor) StoreAssistantTurn(
	ctx context.Context, userID, userMessage, assistantResponse string,
	history []openai.ChatCompletionMessageParamUnion,
) (int, error) {
	return e.storeAssistantTurn(ctx, userID, userMessage, history, func() string {
		return assistantResponse
	})
}

func (e *MemoryExtractor) storeAssistantTurn(
	ctx context.Context, userID, userMessage string,
	history []openai.ChatCompletionMessageParamUnion, prepareAnswer func() string,
) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if e == nil || e.store == nil || !e.store.IsEnabled() {
		logging.Infof("Memory chunk store: SKIPPED - store not enabled (store=%v)", e != nil && e.store != nil)
		return 0, nil
	}

	assistantResponse := prepareAnswer()
	if userMessage == "" && assistantResponse == "" {
		logging.Debugf("Memory chunk store: SKIPPED - empty turn")
		return 0, nil
	}

	startTime := time.Now()
	factsCount := 0
	status := "success"
	defer func() {
		duration := time.Since(startTime).Seconds()
		RecordMemoryExtraction(status, duration, factsCount, "episodic")
	}()

	// --- Per-turn chunk ---
	if isLowEntropy(userMessage, assistantResponse) {
		logging.Debugf("Memory chunk store: SKIPPED low-entropy turn for user=%s", userID)
	} else if stored, err := e.storeTurnChunk(ctx, userMessage, assistantResponse, userID); err != nil {
		status = "error"
		// Negative count skips the facts-count histogram for failed extraction attempts.
		factsCount = -1
		return 0, err
	} else if stored {
		factsCount++
	}

	// --- Session-level rolling window chunk ---
	if stored, err := e.maybeStoreSessionChunk(ctx, userID, userMessage, assistantResponse, history); err != nil {
		status = "error"
		storedCount := factsCount
		// Preserve the successful-write count while excluding failed attempts
		// from the extraction facts-count histogram.
		factsCount = -1
		return storedCount, err
	} else if stored {
		// The session window is stored as a separate episodic memory chunk.
		factsCount++
	}

	return factsCount, nil
}

func (e *MemoryExtractor) storeTurnChunk(ctx context.Context, userMessage, assistantResponse, userID string) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	chunk := formatTurnChunk(userMessage, assistantResponse)
	sanitized, err := sanitizeMemoryContent(chunk)
	if err != nil {
		logging.Debugf("Memory chunk store: sanitization rejected: not stored - %v (user=%s)", err, userID)
		return false, nil
	}
	mem := &Memory{
		ID:         generateMemoryID(),
		Type:       MemoryTypeEpisodic,
		Content:    sanitized,
		UserID:     userID,
		Source:     storedChunkSource(sanitized, turnChunkSource, escapedTurnSource),
		CreatedAt:  time.Now(),
		Importance: 0.5,
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if err := e.store.Store(ctx, mem); err != nil {
		return false, fmt.Errorf("failed to store conversation chunk: %w", err)
	}
	logging.Infof("Memory chunk store: stored turn for user=%s (len=%d)", userID, len(sanitized))
	return true, nil
}

// maybeStoreSessionChunk stores a session-level chunk every `stride` turns.
// Each chunk covers the last `windowSize` turns, creating overlapping windows
// (stride < windowSize) so facts near window boundaries still co-occur in at
// least one chunk -- critical for multi-hop retrieval. It returns true when a
// session chunk was actually stored, and propagates backend write failures.
func (e *MemoryExtractor) maybeStoreSessionChunk(
	ctx context.Context,
	userID string,
	userMessage string,
	assistantResponse string,
	history []openai.ChatCompletionMessageParamUnion,
) (bool, error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if len(history) == 0 {
		return false, nil
	}

	windowSize := e.sessionWindowSize
	if windowSize <= 0 {
		windowSize = DefaultSessionWindowSize
	}
	stride := e.sessionStride
	if stride <= 0 {
		stride = DefaultSessionStride
	}

	// history contains prior turns; +1 for the current turn
	totalTurns := countTurns(history) + 1
	if totalTurns < stride {
		return false, nil
	}
	// Fire on every stride-th turn (once we have enough turns for a window)
	if totalTurns%stride != 0 {
		return false, nil
	}

	// Build session chunk from the last windowSize turns of history + current
	sessionChunk := buildSessionChunk(history, userMessage, assistantResponse, windowSize)
	if sessionChunk == "" {
		return false, nil
	}

	sanitized, err := sanitizeMemoryContent(sessionChunk)
	if err != nil {
		logging.Debugf("Memory session chunk: REJECTED - %v (user=%s)", err, userID)
		return false, nil
	}

	mem := &Memory{
		ID:         generateMemoryID(),
		Type:       MemoryTypeEpisodic,
		Content:    sanitized,
		UserID:     userID,
		Source:     storedChunkSource(sanitized, sessionChunkSource, escapedSessionSource),
		CreatedAt:  time.Now(),
		Importance: 0.7,
	}

	if err := ctx.Err(); err != nil {
		return false, err
	}
	if err := e.store.Store(ctx, mem); err != nil {
		return false, fmt.Errorf("failed to store session chunk: %w", err)
	}

	logging.Infof("Memory session chunk: stored %d-turn window (stride=%d) for user=%s (len=%d)",
		windowSize, stride, userID, len(sanitized))
	return true, nil
}

// countTurns counts user turns in a message history. Each user message is one turn.
func countTurns(history []openai.ChatCompletionMessageParamUnion) int {
	n := 0
	for _, m := range history {
		if m.OfUser != nil {
			n++
		}
	}
	return n
}

// buildSessionChunk keeps the newest complete turns that fit with the current
// turn. If the current turn alone is oversized, sanitization bounds that turn.
func buildSessionChunk(history []openai.ChatCompletionMessageParamUnion, userMsg, assistantResp string, windowSize int) string {
	pairs := []string{formatTurnChunk(userMsg, assistantResp)}
	size := len(pairs[0])
	turnEnd := len(history)
	for i := len(history) - 1; i >= 0 && len(pairs) < windowSize; i-- {
		if history[i].OfUser != nil {
			answer := historicalTurnAnswer(history[i+1 : turnEnd])
			turn := formatTurnChunk(SDKMessageContent(history[i]), answer)
			size += len(sessionTurnSeparator) + len(turn)
			if size > maxMemoryContentBytes {
				break
			}
			pairs = append(pairs, turn)
			turnEnd = i
		}
	}
	slices.Reverse(pairs)
	return strings.Join(pairs, sessionTurnSeparator)
}

// Plain turns use the reply immediately following the user. A tool exchange
// discards provisional prose and starts a new search for the final visible text.
func historicalTurnAnswer(messages []openai.ChatCompletionMessageParamUnion) string {
	var answer string
	afterTool := false
	for i, msg := range messages {
		assistant := msg.OfAssistant
		switch {
		case msg.OfTool != nil || (assistant != nil && len(assistant.ToolCalls) > 0):
			afterTool = true
			answer = ""
		case assistant != nil && (i == 0 || afterTool):
			if text := StripThinkTags(extractAssistantContentString(assistant.Content)); text != "" {
				answer = text
			}
		}
	}
	return answer
}

// formatTurnChunk combines a user message and assistant response into a single
// searchable chunk. Both halves are included so that semantic search can match
// on either the question or the answer.
func formatTurnChunk(userMessage, assistantResponse string) string {
	var parts []string
	if userMessage != "" {
		parts = append(parts, turnQuestionPrefix+lineEscapes.encode(userMessage))
	}
	if assistantResponse != "" {
		parts = append(parts, turnAnswerPrefix+lineEscapes.encode(assistantResponse))
	}
	return strings.Join(parts, "\n")
}

var (
	turnLineEscaper = strings.NewReplacer(
		"\n\\", "\n\\\\",
		"\n"+turnQuestionPrefix, "\n\\"+turnQuestionPrefix,
		"\n"+turnAnswerPrefix, "\n\\"+turnAnswerPrefix,
		"\n---", "\n\\---",
	)
	literalAnswerLine = regexp.MustCompile(`\n(\\*A: )`)
	escapedAnswerLine = regexp.MustCompile(`\n\\(\\*A: )`)
)

type turnEscapes uint8

const (
	noEscapes turnEscapes = iota
	answerEscapes
	lineEscapes
)

func (e turnEscapes) encode(text string) string {
	switch e {
	case lineEscapes:
		return turnLineEscaper.Replace(text)
	case answerEscapes:
		return literalAnswerLine.ReplaceAllString(text, "\n"+`\${1}`)
	default:
		return text
	}
}

func (e turnEscapes) decode(text string) string {
	switch e {
	case lineEscapes:
		// The encoder escapes a literal leading backslash too. Removing exactly
		// one therefore restores every payload line without touching framing.
		return strings.ReplaceAll(text, "\n\\", "\n")
	case answerEscapes:
		return escapedAnswerLine.ReplaceAllString(text, "\n${1}")
	default:
		return text
	}
}

func (m *Memory) turnEscapes() turnEscapes {
	switch m.Source {
	case escapedTurnSource, escapedSessionSource:
		return lineEscapes
	case answerEscapedTurnSource, answerEscapedSessionSource:
		return answerEscapes
	default:
		return noEscapes
	}
}

func storedChunkSource(content, plain, escaped string) string {
	if strings.Contains(content, "\n\\") {
		return escaped
	}
	return plain
}

func isTurnChunk(source string) bool {
	return source == turnChunkSource || source == answerEscapedTurnSource || source == escapedTurnSource
}

func isTrustedWindow(source string) bool {
	return source == sessionChunkSource || source == answerEscapedSessionSource || source == escapedSessionSource
}

// PromptContent restores payload lines according to the stored format. Older
// formats did not distinguish a literal question escape from a backslash.
func (m *Memory) PromptContent() string {
	return m.turnEscapes().decode(m.Content)
}

// =============================================================================
// Entropy Gate (SimpleMem-inspired)
// =============================================================================

// lowEntropyPatterns match user messages that carry no retrievable information.
var lowEntropyPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)^(hi|hello|hey|howdy|yo|sup)[\s\!\.\,]*$`),
	regexp.MustCompile(`(?i)^(good\s+)?(morning|afternoon|evening|night)[\s\!\.\,]*$`),
	regexp.MustCompile(`(?i)^(thanks|thank\s+you|thx|ty)[\s\!\.\,]*$`),
	regexp.MustCompile(`(?i)^(bye|goodbye|see\s+you|later|cheers)[\s\!\.\,]*$`),
	regexp.MustCompile(`(?i)^(ok|okay|sure|yes|no|yep|nope|yea|nah|k|alright|got\s+it)[\s\!\.\,]*$`),
	regexp.MustCompile(`(?i)^(cool|great|nice|awesome|perfect|sounds\s+good)[\s\!\.\,]*$`),
}

// refusalPatterns match assistant responses that carry no retrievable information.
var refusalPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)^i('m|\s+am)\s+(sorry|unable|not\s+able|afraid\s+i\s+can)`),
	regexp.MustCompile(`(?i)^(as\s+an?\s+ai|i\s+don'?t\s+have\s+(access|the\s+ability))`),
	regexp.MustCompile(`(?i)^i\s+can'?t\s+(help|assist|provide)\s+with\s+that`),
}

const minTurnLength = 30

// isLowEntropy returns true if a conversation turn is unlikely to contain
// useful information for future retrieval. Skipping these avoids polluting
// the memory store with greetings, acknowledgments, and refusals.
func isLowEntropy(userMessage, assistantResponse string) bool {
	userTrimmed := strings.TrimSpace(userMessage)
	assistantTrimmed := strings.TrimSpace(assistantResponse)

	combinedLen := len(userTrimmed) + len(assistantTrimmed)
	if combinedLen < minTurnLength {
		return true
	}

	if userTrimmed != "" {
		for _, pat := range lowEntropyPatterns {
			if pat.MatchString(userTrimmed) {
				return true
			}
		}
	}

	if assistantTrimmed != "" {
		for _, pat := range refusalPatterns {
			if pat.MatchString(assistantTrimmed) {
				return true
			}
		}
	}

	return false
}

// =============================================================================
// Helpers
// =============================================================================

func generateMemoryID() string {
	return fmt.Sprintf("mem_%d_%d", time.Now().UnixNano(), memoryIDSequence.Add(1))
}
