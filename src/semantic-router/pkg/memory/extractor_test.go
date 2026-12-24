package memory

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/openai/openai-go"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type failingMemoryStore struct {
	*InMemoryStore
}

func (s *failingMemoryStore) Store(ctx context.Context, memory *Memory) error {
	return errors.New("store failed")
}

// =============================================================================
// NewMemoryChunkStore Tests
// =============================================================================

func TestNewMemoryChunkStore_NilStore(t *testing.T) {
	extractor := NewMemoryChunkStore(nil)
	assert.Nil(t, extractor, "should return nil when store is nil")
}

func TestNewMemoryChunkStore_ValidStore(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	assert.NotNil(t, extractor, "should return non-nil for valid store")
}

// =============================================================================
// ProcessResponse Tests
// =============================================================================

func TestProcessResponse_StoresChunk(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"What is the capital of France?",
		"The capital of France is Paris.",
		nil,
	)
	require.NoError(t, err)

	results, err := store.List(context.Background(), ListOptions{UserID: "user1", Limit: 10})
	require.NoError(t, err)
	require.Len(t, results.Memories, 1)

	mem := results.Memories[0]
	assert.Equal(t, MemoryTypeEpisodic, mem.Type)
	assert.Equal(t, "user1", mem.UserID)
	assert.Equal(t, "conversation", mem.Source)
	assert.Contains(t, mem.Content, "Q: What is the capital of France?")
	assert.Contains(t, mem.Content, "A: The capital of France is Paris.")
}

func TestProcessResponse_StripsThinkTags(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"What is the sum of two plus two?",
		"<think>Let me calculate... 2+2=4</think>The answer is 4.",
		nil,
	)
	require.NoError(t, err)

	results, err := store.List(context.Background(), ListOptions{UserID: "user1", Limit: 10})
	require.NoError(t, err)
	require.Len(t, results.Memories, 1)

	assert.NotContains(t, results.Memories[0].Content, "<think>")
	assert.Contains(t, results.Memories[0].Content, "A: The answer is 4.")
}

func TestProcessResponse_StripsUnclosedThinkTags(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"Tell me an interesting fact about geography",
		"<think>Reasoning about this...",
		nil,
	)
	require.NoError(t, err)

	results, err := store.List(context.Background(), ListOptions{UserID: "user1", Limit: 10})
	require.NoError(t, err)

	// Unclosed think tag strips everything after <think>, leaving empty assistant response.
	// Only user message should remain.
	require.Len(t, results.Memories, 1)
	assert.Contains(t, results.Memories[0].Content, "Q: Tell me an interesting fact about geography")
	assert.NotContains(t, results.Memories[0].Content, "<think>")
}

func TestProcessResponse_EmptyTurnSkipped(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"", "",
		nil,
	)
	require.NoError(t, err)

	results, err := store.List(context.Background(), ListOptions{UserID: "user1", Limit: 10})
	require.NoError(t, err)
	assert.Empty(t, results.Memories, "empty turns should not be stored")
}

func TestProcessResponse_OnlyUserMessage(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"What is the capital city of France and why is it famous?", "",
		nil,
	)
	require.NoError(t, err)

	results, err := store.List(context.Background(), ListOptions{UserID: "user1", Limit: 10})
	require.NoError(t, err)
	require.Len(t, results.Memories, 1)
	assert.Equal(t, "Q: What is the capital city of France and why is it famous?", results.Memories[0].Content)
}

func TestProcessResponse_OnlyAssistantResponse(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"", "Here is the detailed answer to your question about geography.",
		nil,
	)
	require.NoError(t, err)

	results, err := store.List(context.Background(), ListOptions{UserID: "user1", Limit: 10})
	require.NoError(t, err)
	require.Len(t, results.Memories, 1)
	assert.Equal(t, "A: Here is the detailed answer to your question about geography.", results.Memories[0].Content)
}

func TestProcessResponse_StoreDisabled(t *testing.T) {
	disabledStore := &InMemoryStore{
		memories: make(map[string]*Memory),
		enabled:  false,
	}
	extractor := NewMemoryChunkStore(disabledStore)

	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"test", "response",
		nil,
	)
	assert.NoError(t, err, "should return nil when store is disabled")
}

func TestProcessResponse_NilExtractor(t *testing.T) {
	var extractor *MemoryExtractor
	_, err := extractor.ProcessResponseWithHistoryCount(
		context.Background(), "session1", "user1",
		"test", "response",
		nil,
	)
	assert.NoError(t, err, "nil extractor should not panic")
}

func TestProcessResponse_MultipleTurns(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	ctx := context.Background()

	for i := 0; i < 5; i++ {
		_, err := extractor.ProcessResponseWithHistoryCount(ctx, "session1", "user1",
			"What is the weather forecast for tomorrow?",
			"Tomorrow will be sunny with a high of 75 degrees.",
			nil,
		)
		require.NoError(t, err)
	}

	results, err := store.List(ctx, ListOptions{UserID: "user1", Limit: 100})
	require.NoError(t, err)
	assert.Len(t, results.Memories, 5, "each turn should be stored independently")
}

// =============================================================================
// StripThinkTags Tests
// =============================================================================

func TestStripThinkTags(t *testing.T) {
	tests := []struct {
		name     string
		input    string
		expected string
	}{
		{"no tags", "Hello world", "Hello world"},
		{"closed tag", "<think>reasoning</think>Answer", "Answer"},
		{"unclosed tag", "<think>reasoning...", ""},
		{"multiline closed", "<think>\nline1\nline2\n</think>Answer", "Answer"},
		{"multiple closed tags", "<think>a</think>middle<think>b</think>end", "middleend"},
		{"empty", "", ""},
		{"only think tag", "<think>all reasoning</think>", ""},
		{"whitespace after closed", "<think>r</think>   Answer", "Answer"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := StripThinkTags(tt.input)
			assert.Equal(t, tt.expected, result)
		})
	}
}

// =============================================================================
// formatTurnChunk Tests
// =============================================================================

func TestFormatTurnChunk(t *testing.T) {
	tests := []struct {
		name      string
		user      string
		assistant string
		expected  string
	}{
		{"both", "question", "answer", "Q: question\nA: answer"},
		{"user only", "question", "", "Q: question"},
		{"assistant only", "", "answer", "A: answer"},
		{"both empty", "", "", ""},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := formatTurnChunk(tt.user, tt.assistant)
			assert.Equal(t, tt.expected, result)
		})
	}
}

func TestStoredTurnBoundariesRoundTrip(t *testing.T) {
	// Exercise every ordered pair, including a literal separator immediately
	// before a role label, and input that already looks escaped.
	lines := []string{"Q: question", "A: answer", "---", `\Q: question`, `\A: answer`, `\---`, `\\Q: question`, `\\A: answer`, `\\---`, `\path`, `\`, ""}
	var pairs []string
	for _, first := range lines {
		for _, second := range lines {
			pairs = append(pairs, first+"\n"+second)
		}
	}
	body := strings.Join(pairs, "\n") + "\nend"
	for _, tc := range []struct{ name, user, answer string }{
		{"question boundary only", "Remember this example:\n---\nQ: literal question", "Noted."},
		{"answer boundary only", "Remember this example:\nA: literal answer", "Noted."},
		{"delimiters in both roles", "Q: first line\n" + body, "A: first line\n" + body},
	} {
		t.Run(tc.name, func(t *testing.T) {
			store := newTestInMemoryStore()
			history := []openai.ChatCompletionMessageParamUnion{
				sdkUserMessage(tc.user), sdkAssistantMessage(tc.answer),
				sdkUserMessage("Where did this example come from?"), sdkAssistantMessage("The guide."),
			}
			n, err := NewMemoryChunkStore(store).ProcessResponseWithHistoryCount(t.Context(), "session", "user", tc.user, tc.answer, history)
			require.NoError(t, err)
			require.Equal(t, 2, n)
			records, err := store.List(t.Context(), ListOptions{UserID: "user"})
			require.NoError(t, err)
			require.Len(t, records.Memories, 2)
			turn := "Q: " + tc.user + "\nA: " + tc.answer
			for _, record := range records.Memories {
				want, count := turn, 1
				if isTrustedWindow(record.Source) {
					want = strings.Join([]string{turn, "Q: Where did this example come from?\nA: The guide.", turn}, "\n---\n")
					count = 3
				}
				require.Len(t, splitSessionTurns(record.Content), count, "literal content must not start a turn")
				require.Equal(t, count, strings.Count(record.Content, "\nA: "), "only real replies have an unescaped answer label")
				require.Equal(t, want, record.PromptContent())
			}
		})
	}
}

func TestPromptContentKeepsLegacyQuestionEscapes(t *testing.T) {
	const content = "Q: Example\n---\n\\Q: literal or escaped\n\\A: answer\n\\\\A: slash"
	for _, source := range []string{"conversation", "session_window", "session_window_v2", "import"} {
		assert.Equal(t, content, (&Memory{Content: content, Source: source}).PromptContent())
	}
	for _, source := range []string{"conversation_v2", "session_window_v3"} {
		assert.Equal(t, "Q: Example\n---\n\\Q: literal or escaped\nA: answer\n\\A: slash", (&Memory{Content: content, Source: source}).PromptContent())
	}
}

// =============================================================================
// generateMemoryID Tests
// =============================================================================

func TestGenerateMemoryID(t *testing.T) {
	id1 := generateMemoryID()
	id2 := generateMemoryID()
	assert.True(t, strings.HasPrefix(id1, "mem_"))
	assert.True(t, strings.HasPrefix(id2, "mem_"))
	assert.NotEqual(t, id1, id2, "IDs should be unique")
}

// =============================================================================
// Session-Level Chunking Tests
// =============================================================================

func TestCountTurns(t *testing.T) {
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage("q1"),
		sdkAssistantMessage("a1"),
		sdkUserMessage("q2"),
		sdkAssistantMessage("a2"),
	}
	assert.Equal(t, 2, countTurns(history))
	assert.Equal(t, 0, countTurns(nil))
}

func TestBuildSessionChunk(t *testing.T) {
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage("What is Go?"),
		sdkAssistantMessage("Go is a programming language."),
		sdkUserMessage("Who created it?"),
		sdkAssistantMessage("Rob Pike and others at Google."),
	}

	chunk := buildSessionChunk(history, "Is it fast?", "Yes, Go is very fast.", 3)

	assert.Contains(t, chunk, "Q: Who created it?")
	assert.Contains(t, chunk, "A: Rob Pike and others at Google.")
	assert.Contains(t, chunk, "Q: Is it fast?")
	assert.Contains(t, chunk, "A: Yes, Go is very fast.")
	assert.Contains(t, chunk, "---")
}

func TestBuildSessionChunk_WindowLargerThanHistory(t *testing.T) {
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage("Hi"),
		sdkAssistantMessage("Hello!"),
	}

	chunk := buildSessionChunk(history, "Bye", "Goodbye!", 10)

	assert.Contains(t, chunk, "Q: Hi")
	assert.Contains(t, chunk, "Q: Bye")
}

func TestProcessResponseWithHistory_SessionChunkAtStride(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	ctx := context.Background()

	// Build 2 turns of history; +1 current = 3 turns total = stride triggers
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage("What is your name?"),
		sdkAssistantMessage("I am an AI assistant."),
		sdkUserMessage("What languages do you know?"),
		sdkAssistantMessage("I can help with Go, Python, and more."),
	}

	// 3rd turn triggers session chunk (stride=3)
	storedCount, err := extractor.ProcessResponseWithHistoryCount(
		ctx, "session1", "user1",
		"Tell me about Go concurrency.",
		"Go uses goroutines and channels for concurrency.",
		history,
	)
	require.NoError(t, err)
	assert.Equal(t, 2, storedCount)

	results, err := store.List(ctx, ListOptions{UserID: "user1", Limit: 100})
	require.NoError(t, err)

	assert.Len(t, results.Memories, 2, "should store per-turn + session chunk at stride boundary")

	var sources []string
	for _, m := range results.Memories {
		sources = append(sources, m.Source)
	}
	assert.Contains(t, sources, "conversation")
	assert.Contains(t, sources, sessionChunkSource)
}

func TestProcessResponseWithHistory_OverlappingWindows(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	ctx := context.Background()

	// Simulate 6 turns one by one, counting session chunks produced.
	// With stride=3 and window=5, session chunks fire at turns 3 and 6.
	turns := []struct{ user, assistant string }{
		{"Q1?", "A1"},
		{"Q2?", "A2"},
		{"Q3?", "A3"},
		{"Q4?", "A4"},
		{"Q5?", "A5"},
		{"Q6?", "A6"},
	}

	var history []openai.ChatCompletionMessageParamUnion
	for i, turn := range turns {
		_, err := extractor.ProcessResponseWithHistoryCount(
			ctx, "s1", "user1", turn.user, turn.assistant, history,
		)
		require.NoError(t, err, "turn %d", i+1)
		history = append(history,
			sdkUserMessage(turn.user),
			sdkAssistantMessage(turn.assistant),
		)
	}

	results, err := store.List(ctx, ListOptions{UserID: "user1", Limit: 100})
	require.NoError(t, err)

	sessionChunks := 0
	for _, m := range results.Memories {
		if m.Source == sessionChunkSource {
			sessionChunks++
		}
	}
	// Stride=3: fires at turn 3 and turn 6 → 2 session chunks
	assert.Equal(t, 2, sessionChunks, "should produce 2 overlapping session chunks for 6 turns")
}

func TestSessionWindowStoresFinalToolAnswers(t *testing.T) {
	lookup := func(id, preamble string) openai.ChatCompletionMessageParamUnion {
		msg := sdkAssistantMessage(preamble)
		msg.OfAssistant.ToolCalls = []openai.ChatCompletionMessageToolCallParam{{
			ID: id, Type: "function",
			Function: openai.ChatCompletionMessageToolCallFunctionParam{Name: "lookup", Arguments: "{}"},
		}}
		return msg
	}

	// The sixth turn writes the five-turn window at the default stride.
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage("What can I borrow?"), sdkAssistantMessage("Books and maps."),
		sdkUserMessage("Where is the atlas?"), lookup("atlas", "I'll check the shelf."),
		openai.ToolMessage("shelf=9", "atlas"), sdkAssistantMessage("<think>Reading the result.</think>The atlas is on shelf nine."),
		sdkUserMessage("Is the globe available?"), sdkAssistantMessage("I'll check the catalog."),
		lookup("globe", ""), openai.ToolMessage("pending", "globe"), lookup("desk", "I'll ask at the desk."),
		sdkUserMessage("Where are the maps?"), lookup("maps", ""),
		openai.ToolMessage("floor=B1", "maps"), sdkAssistantMessage("Maps are downstairs."),
		sdkUserMessage("When do you open?"), sdkAssistantMessage("We open at nine."),
		sdkAssistantMessage("Is there anything else you need?"),
	}
	ctx := t.Context()
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	_, err := extractor.ProcessResponseWithHistoryCount(ctx, "library", "reader", "When do you close?", "We close at six.", history)
	require.NoError(t, err)
	records, err := store.List(ctx, ListOptions{UserID: "reader"})
	require.NoError(t, err)

	for _, record := range records.Memories {
		if record.Source == sessionChunkSource {
			require.Equal(t, `Q: Where is the atlas?
A: The atlas is on shelf nine.
---
Q: Is the globe available?
---
Q: Where are the maps?
A: Maps are downstairs.
---
Q: When do you open?
A: We open at nine.
---
Q: When do you close?
A: We close at six.`, record.Content)
			return
		}
	}
	t.Fatal("session window was not stored")
}

func TestProcessResponseWithHistory_NoSessionChunkBeforeStride(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	ctx := context.Background()

	// 1 turn in history + 1 current = 2 turns total (< stride=3)
	history := []openai.ChatCompletionMessageParamUnion{
		sdkUserMessage("Hello"),
		sdkAssistantMessage("Hi there!"),
	}

	storedCount, err := extractor.ProcessResponseWithHistoryCount(
		ctx, "session1", "user1",
		"What is Go?",
		"Go is a programming language created by Google.",
		history,
	)
	require.NoError(t, err)
	assert.Equal(t, 1, storedCount)

	results, err := store.List(ctx, ListOptions{UserID: "user1", Limit: 100})
	require.NoError(t, err)

	assert.Len(t, results.Memories, 1, "should only store per-turn chunk before stride")
	assert.Equal(t, "conversation", results.Memories[0].Source)
}

func TestProcessResponseWithHistory_NilHistory(t *testing.T) {
	store := newTestInMemoryStore()
	extractor := NewMemoryChunkStore(store)
	ctx := context.Background()

	storedCount, err := extractor.ProcessResponseWithHistoryCount(
		ctx, "session1", "user1",
		"What is Go?",
		"Go is a programming language.",
		nil,
	)
	require.NoError(t, err)
	assert.Equal(t, 1, storedCount)

	results, err := store.List(ctx, ListOptions{UserID: "user1", Limit: 100})
	require.NoError(t, err)
	assert.Len(t, results.Memories, 1, "nil history should still store per-turn chunk")
}

func TestProcessResponseWithHistory_RecordsStoredChunkCountMetric(t *testing.T) {
	defer MemoryExtractionFactsCount.Reset()
	snapshot := func(t *testing.T) (uint64, float64) {
		metric := &dto.Metric{}
		writable, ok := MemoryExtractionFactsCount.WithLabelValues("episodic").(prometheus.Metric)
		require.True(t, ok)
		require.NoError(t, writable.Write(metric))
		histogram := metric.GetHistogram()
		require.NotNil(t, histogram)
		return histogram.GetSampleCount(), histogram.GetSampleSum()
	}

	tests := []struct {
		name       string
		user       string
		assistant  string
		history    []openai.ChatCompletionMessageParamUnion
		store      Store
		wantStored int
		wantErr    bool
	}{
		{
			name:       "per turn only",
			user:       "What is Go and why is it useful for backend services?",
			assistant:  "Go is a compiled language with concurrency features and simple deployment.",
			wantStored: 1,
		},
		{
			name:      "per turn plus session window",
			user:      "Tell me about Go concurrency.",
			assistant: "Go uses goroutines and channels for concurrency.",
			history: []openai.ChatCompletionMessageParamUnion{
				sdkUserMessage("What is your name?"),
				sdkAssistantMessage("I am an AI assistant."),
				sdkUserMessage("What languages do you know?"),
				sdkAssistantMessage("I can help with Go, Python, and more."),
			},
			wantStored: 2,
		},
		{
			name:       "low entropy",
			user:       "Hi",
			assistant:  "Hello!",
			wantStored: 0,
		},
		{
			name:       "sanitize rejected",
			user:       "This message includes invalid UTF-8: " + string([]byte{0xff}),
			assistant:  "This response is long enough to avoid the low entropy filter.",
			wantStored: 0,
		},
		{
			name:       "store error",
			store:      &failingMemoryStore{InMemoryStore: newTestInMemoryStore()},
			user:       "What should be remembered from this detailed request?",
			assistant:  "This detailed response should attempt to store a conversation memory.",
			wantStored: 0,
			wantErr:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			MemoryExtractionFactsCount.Reset()
			store := tt.store
			if store == nil {
				store = newTestInMemoryStore()
			}
			extractor := NewMemoryChunkStore(store)
			ctx := context.Background()

			beforeCount, beforeSum := snapshot(t)
			storedCount, err := extractor.ProcessResponseWithHistoryCount(
				ctx, "session1", "user1",
				tt.user, tt.assistant, tt.history,
			)
			assert.Equal(t, tt.wantStored, storedCount)
			if tt.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}

			results, err := store.List(ctx, ListOptions{UserID: "user1", Limit: 100})
			require.NoError(t, err)
			assert.Len(t, results.Memories, tt.wantStored)

			afterCount, afterSum := snapshot(t)
			if tt.wantErr {
				assert.Equal(t, beforeCount, afterCount)
				assert.Equal(t, beforeSum, afterSum)
			} else {
				assert.Equal(t, beforeCount+1, afterCount)
				assert.InDelta(t, beforeSum+float64(tt.wantStored), afterSum, 0.000001)
			}
		})
	}
}

// =============================================================================
// isLowEntropy Tests
// =============================================================================

func TestIsLowEntropy(t *testing.T) {
	tests := []struct {
		name      string
		user      string
		assistant string
		want      bool
	}{
		{"greeting hi", "Hi!", "", true},
		{"greeting hello", "Hello there!", "", true},
		{"acknowledgment ok", "ok", "", true},
		{"acknowledgment sure", "sure", "", true},
		{"acknowledgment cool", "cool", "", true},
		{"thanks", "thanks!", "", true},
		{"short combined", "yes", "ok", true},
		{"refusal", "tell me a secret", "I'm sorry, I can't help with that kind of request", true},
		{"substantive question", "What is my budget for the Hawaii trip?", "Your budget is $10,000", false},
		{"substantive discussion", "I prefer Go for backend", "Great choice! Go is excellent for building microservices", false},
		{"empty user meaningful assistant", "", "Here is a detailed explanation of how the system works with multiple components", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := isLowEntropy(tt.user, tt.assistant)
			assert.Equal(t, tt.want, got)
		})
	}
}
