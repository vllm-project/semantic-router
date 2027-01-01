package extproc

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func TestPopulateSessionTransitionFieldsUsesRetainedObjectHistory(t *testing.T) {
	ctx := &RequestContext{ResponseObjectState: &ResponseObjectState{
		ConversationID:     "conv-123",
		SessionTrackingID:  "respapi:conversation:conv-123",
		PreviousResponseID: "resp-abc",
		ConversationHistory: []*responseapi.StoredResponse{
			{Model: "model-a", Usage: &responseapi.Usage{InputTokens: 100, OutputTokens: 50}},
			// a Responses continuation carries the earlier turn in its input
			{Model: "model-b", Usage: &responseapi.Usage{InputTokens: 170, OutputTokens: 10}},
		},
	}}
	populateSessionTransitionFields(ctx)
	if ctx.SessionID != "respapi:conversation:conv-123" || ctx.PreviousResponseID != "resp-abc" ||
		ctx.PreviousModel != "model-b" || ctx.TurnIndex != 2 || ctx.HistoryTokenCount != 180 {
		t.Fatalf("object session state = %+v", ctx)
	}
	if ctx.SessionProvenance != SessionProvenanceResponseAPI {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceResponseAPI)
	}
}

// TestPopulateSessionTransitionFieldsUsesTrackingIDWhenConversationEmpty
// covers a previous_response_id-only continuation: ConversationID is empty
// (strict external membership), but ctx.SessionID must still come from the
// non-empty internal SessionTrackingID rather than going blank.
func TestPopulateSessionTransitionFieldsUsesTrackingIDWhenConversationEmpty(t *testing.T) {
	ctx := &RequestContext{ResponseObjectState: &ResponseObjectState{
		ConversationID:      "",
		SessionTrackingID:   "respapi:lineage:resp-root",
		PreviousResponseID:  "resp-abc",
		ConversationHistory: []*responseapi.StoredResponse{{Model: "model-a"}},
	}}
	populateSessionTransitionFields(ctx)
	if ctx.SessionID != "respapi:lineage:resp-root" {
		t.Fatalf("session id = %q, want internal tracking id despite empty ConversationID", ctx.SessionID)
	}
	if ctx.SessionProvenance != SessionProvenanceResponseAPI {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceResponseAPI)
	}
}

func TestPopulateSessionTransitionFieldsUsesNeutralMessages(t *testing.T) {
	ctx := &RequestContext{
		SemanticRequest: &llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "first"}}},
			{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "answer"}}},
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "second"}}},
		}},
	}
	populateSessionTransitionFields(ctx)
	if ctx.SessionID == "" || ctx.TurnIndex != 1 || ctx.HistoryTokenCount != 2 {
		t.Fatalf("neutral session state = %+v", ctx)
	}
	// No AuthzUserID header, so extractUserID returns "" and the session
	// falls to the conversation-start fingerprint, not the userID+message
	// hash — both are SessionProvenanceMessageHash regardless.
	if ctx.SessionProvenance != SessionProvenanceMessageHash {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceMessageHash)
	}
}

// A request pins its session with x-vsr-session-id, else with the first
// client header session_id_headers accepts; the Anthropic metadata user id
// is derived only when no header pins one.
func TestSessionIdentityPriority(t *testing.T) {
	request := &llmprotocol.Request{Generation: 1, Metadata: map[string]string{"user_id": "semantic-user"}}
	ctx := &RequestContext{Headers: map[string]string{}, SemanticRequest: request}
	if got := deriveSessionIDFromAnthropicSignals(ctx); got != "ant-md-semantic-user" {
		t.Fatalf("semantic metadata session = %q", got)
	}
	for _, step := range []struct{ header, value string }{
		{"x-litellm-session-id", "litellm-session"},
		{headers.XClaudeCodeSessionID, "claude-session"},
		{headers.XSessionID, "client-session"},
		{headers.VSRSessionID, "pinned"},
	} {
		ctx.Headers[step.header] = step.value
		populateSessionTransitionFields(ctx)
		if ctx.SessionID != step.value || ctx.SessionIDHeader != step.header || ctx.SessionProvenance != SessionProvenanceHeader {
			t.Fatalf("with %s: session %q from %q (%s), want %q from it", step.header, ctx.SessionID, ctx.SessionIDHeader, ctx.SessionProvenance, step.value)
		}
	}
}

func TestLiteLLMTraceHeaderDoesNotPinSession(t *testing.T) {
	ctx := &RequestContext{Headers: map[string]string{"x-litellm-trace-id": "trace-1"}}
	if sid, header := pinnedSessionID(ctx); sid != "" || header != "" {
		t.Fatalf("pinned session = %q from %q, want no accepted header", sid, header)
	}
}

func TestOperatorsChooseTheAcceptedSessionHeaders(t *testing.T) {
	ctx := &RequestContext{
		Headers:          map[string]string{headers.XClaudeCodeSessionID: "claude-session", "x-litellm-session-id": "litellm-session"},
		sessionIDHeaders: config.RouterHeadersConfig{SessionIDHeaders: []string{"x-tenant-thread"}}.SessionIDHeaderNames(),
	}
	if sid, header := pinnedSessionID(ctx); sid != "" || header != "" {
		t.Fatalf("pinned session = %q from %q, want no accepted header", sid, header)
	}
	ctx.Headers["x-tenant-thread"] = "thread-7"
	if sid, header := pinnedSessionID(ctx); sid != "thread-7" || header != "x-tenant-thread" {
		t.Fatalf("pinned session = %q from %q, want the configured header's", sid, header)
	}
}

func TestHistoryTokenFallbackUsesInputAndOutput(t *testing.T) {
	stored := &responseapi.StoredResponse{
		Input: []responseapi.InputItem{{
			Type: responseapi.ItemTypeMessage, Role: responseapi.RoleUser,
			Content: json.RawMessage(`"abcdefgh"`),
		}},
		OutputText: "abcdefgh",
	}
	if got := estimateStoredResponseTokens(stored); got != 4 {
		t.Fatalf("estimated tokens = %d", got)
	}
	if got := historyTokensFromStoredResponses([]*responseapi.StoredResponse{nil, stored}); got != 4 {
		t.Fatalf("history tokens = %d", got)
	}
}

// The retained Responses chain is cumulative: each response's InputTokens
// already includes every earlier turn, so summing every usage grew
// quadratically (5,000 vs 2,000 at four turns) and a gte gate fired far
// earlier for Responses clients than for Chat clients. The newest usage is the
// history; responses after it carry only their own turn and are estimated.
func TestHistoryTokensFromResponsesChainMatchesChat(t *testing.T) {
	const (
		userChars      = 1600 // 400 tokens at four bytes per token
		assistantChars = 400  // 100 tokens
		want           = 2000 // four prior turns of 400 + 100
	)
	messages := make([]llmprotocol.Message, 0, 9)
	history := make([]*responseapi.StoredResponse, 0, 4)
	cumulativeInput := 0
	for turn := 0; turn < 4; turn++ {
		messages = append(messages,
			llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{
				Kind: llmprotocol.ContentText, Text: strings.Repeat("x", userChars),
			}}},
			llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{
				Kind: llmprotocol.ContentText, Text: strings.Repeat("x", assistantChars),
			}}},
		)
		// each request carries every earlier turn plus this turn's user message
		cumulativeInput += userChars / 4
		history = append(history, &responseapi.StoredResponse{
			Usage: &responseapi.Usage{InputTokens: cumulativeInput, OutputTokens: assistantChars / 4},
		})
		cumulativeInput += assistantChars / 4
	}
	// the current user turn is not part of the history
	messages = append(messages, llmprotocol.Message{
		Role:    llmprotocol.RoleUser,
		Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "next"}},
	})

	if got := historyTokensFromConversation(contextcompression.ConversationHistory{Messages: messages}); got != want {
		t.Fatalf("chat history tokens = %d, want %d", got, want)
	}
	if got := historyTokensFromStoredResponses(history); got != want {
		t.Fatalf("responses history tokens = %d, want %d (newest retained usage, not the chain sum)", got, want)
	}

	// A snapshot without usage keeps only its own turn's input, so every such
	// response must be estimated and added; four turns match Chat, not one.
	noUsage := make([]*responseapi.StoredResponse, 0, 4)
	for turn := 0; turn < 4; turn++ {
		noUsage = append(noUsage, &responseapi.StoredResponse{
			Input: []responseapi.InputItem{{
				Type: responseapi.ItemTypeMessage, Role: responseapi.RoleUser,
				Content: json.RawMessage(`"` + strings.Repeat("x", userChars) + `"`),
			}},
			OutputText: strings.Repeat("x", assistantChars),
		})
	}
	if got := historyTokensFromStoredResponses(noUsage); got != want {
		t.Fatalf("no-usage chain tokens = %d, want %d", got, want)
	}

	// A mixed chain adds the estimated turns newer than the newest usage, which
	// already covers everything before it.
	mixed := []*responseapi.StoredResponse{history[len(history)-1], noUsage[len(noUsage)-1]}
	const mixedWant = want + userChars/4 + assistantChars/4
	if got := historyTokensFromStoredResponses(mixed); got != mixedWant {
		t.Fatalf("mixed chain tokens = %d, want %d", got, mixedWant)
	}
}

func TestEmptyNeutralThreadUsesRequestFallback(t *testing.T) {
	ctx := &RequestContext{RequestID: "request-123"}
	populateSessionTransitionFields(ctx)
	if !strings.HasPrefix(ctx.SessionID, "rid-") {
		t.Fatalf("session id = %q", ctx.SessionID)
	}
	if ctx.SessionProvenance != SessionProvenanceRequestID {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceRequestID)
	}
}

func TestPopulateSessionTransitionFieldsAnthropicProvenance(t *testing.T) {
	ctx := &RequestContext{
		Headers:         map[string]string{},
		SemanticRequest: &llmprotocol.Request{Generation: 1, Metadata: map[string]string{"user_id": "claude-user"}},
	}
	populateSessionTransitionFields(ctx)
	if ctx.SessionID != "ant-md-claude-user" {
		t.Fatalf("session id = %q, want the Anthropic metadata user id", ctx.SessionID)
	}
	if ctx.SessionProvenance != SessionProvenanceAnthropicPromptCache {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceAnthropicPromptCache)
	}
}

func TestPopulateSessionTransitionFieldsMessageHashWithUserIDProvenance(t *testing.T) {
	ctx := &RequestContext{
		Headers: map[string]string{headers.AuthzUserID: "user-42"},
		SemanticRequest: &llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}}},
		}},
	}
	populateSessionTransitionFields(ctx)
	if ctx.SessionID == "" {
		t.Fatal("expected a non-empty session id")
	}
	if ctx.SessionProvenance != SessionProvenanceMessageHash {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceMessageHash)
	}
}

func TestPopulateSessionTransitionFieldsAuthenticatedPrincipal(t *testing.T) {
	t.Run("present auth header", func(t *testing.T) {
		ctx := &RequestContext{Headers: map[string]string{headers.AuthzUserID: "user-42"}}
		populateSessionTransitionFields(ctx)
		if ctx.AuthenticatedPrincipal != "user-42" {
			t.Fatalf("AuthenticatedPrincipal = %q, want %q", ctx.AuthenticatedPrincipal, "user-42")
		}
	})
	t.Run("absent auth header", func(t *testing.T) {
		ctx := &RequestContext{}
		populateSessionTransitionFields(ctx)
		if ctx.AuthenticatedPrincipal != "" {
			t.Fatalf("AuthenticatedPrincipal = %q, want empty with no auth header", ctx.AuthenticatedPrincipal)
		}
	})
}

func TestPopulatePinnedSessionFromHeadersProvenanceAndPrincipal(t *testing.T) {
	ctx := &RequestContext{Headers: map[string]string{
		headers.XSessionID:  "pinned-session",
		headers.AuthzUserID: "user-42",
	}}
	populatePinnedSessionFromHeaders(ctx)
	if ctx.SessionID != "pinned-session" {
		t.Fatalf("session id = %q", ctx.SessionID)
	}
	if ctx.SessionProvenance != SessionProvenanceHeader {
		t.Fatalf("provenance = %q, want %q", ctx.SessionProvenance, SessionProvenanceHeader)
	}
	if ctx.AuthenticatedPrincipal != "user-42" {
		t.Fatalf("AuthenticatedPrincipal = %q, want %q", ctx.AuthenticatedPrincipal, "user-42")
	}
}

func TestPopulatePinnedSessionFromHeaders_NoSessionHeader_ProvenanceStaysNone(t *testing.T) {
	ctx := &RequestContext{Headers: map[string]string{headers.AuthzUserID: "user-42"}}
	populatePinnedSessionFromHeaders(ctx)
	if ctx.SessionID != "" {
		t.Fatalf("session id = %q, want empty with no x-session-id header", ctx.SessionID)
	}
	if ctx.SessionProvenance != SessionProvenanceNone {
		t.Fatalf("provenance = %q, want %q (unset)", ctx.SessionProvenance, SessionProvenanceNone)
	}
	// AuthenticatedPrincipal is populated regardless of whether a session
	// was pinned — the fast-extract path needs it available as early as
	// the session header itself.
	if ctx.AuthenticatedPrincipal != "user-42" {
		t.Fatalf("AuthenticatedPrincipal = %q, want %q", ctx.AuthenticatedPrincipal, "user-42")
	}
}

// The session_history_tokens estimate must count the text a tool loop adds to
// the history: tool-result payloads and tool-call arguments. Growing a
// historical tool result from a few bytes to thousands once left the estimate
// flat, so a gte threshold on the signal never fired.
func TestHistoryTokensCountToolResultPayload(t *testing.T) {
	result := strings.Repeat("x", 8000)
	messages := []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "run it"}}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "call_1", Name: "shell", Arguments: `{"command":"ls"}`}}}},
		{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "call_1", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: result}}}}}},
	}
	if got := historyTokensFromSemanticMessages(messages); got < 1024 {
		t.Fatalf("an 8000-byte tool result estimated %d tokens, want at least 1024", got)
	}
}

func TestStoredResponseTokensCountToolOutput(t *testing.T) {
	output, err := json.Marshal(strings.Repeat("x", 8000))
	if err != nil {
		t.Fatal(err)
	}
	resp := &responseapi.StoredResponse{Input: []responseapi.InputItem{
		{Type: "function_call_output", CallID: "call_1", Output: output},
	}}
	if got := estimateStoredResponseTokens(resp); got < 1024 {
		t.Fatalf("an 8000-byte tool output estimated %d tokens, want at least 1024", got)
	}
}

// The signal must match the post-routing record: a Responses continuation
// counts the retained responses' billed usage instead of re-estimating the
// projection the object store prepended to the request.
func TestSessionPositionFactsPreferRetainedUsage(t *testing.T) {
	history := contextcompression.CaptureHistory(&llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: strings.Repeat("x", 4000)}}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "next"}}},
	}})
	ctx := &RequestContext{
		OriginalContextHistory: history,
		ResponseObjectState: &ResponseObjectState{ConversationHistory: []*responseapi.StoredResponse{
			{Usage: &responseapi.Usage{InputTokens: 12, OutputTokens: 3}},
		}},
	}
	if _, tokens := sessionPositionFacts(ctx); tokens != 15 {
		t.Fatalf("history tokens = %d, want the retained usage 15", tokens)
	}
}

// Instructions are resent with every request and belong to the history the gate
// measures; reading only messages dropped the system and developer text.
func TestHistoryTokensIncludeOriginalInstructions(t *testing.T) {
	messages := []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "do it"}}},
	}
	ctx := &RequestContext{OriginalContextHistory: contextcompression.CaptureHistory(&llmprotocol.Request{
		Instructions: []llmprotocol.InstructionBlock{{
			Role:    llmprotocol.RoleSystem,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: strings.Repeat("x", 4000)}},
		}},
		Messages: messages,
	})}
	_, withInstructions := sessionPositionFacts(ctx)

	withoutInstructions := &RequestContext{
		OriginalContextHistory: contextcompression.CaptureHistory(&llmprotocol.Request{Messages: messages}),
	}
	_, messagesOnly := sessionPositionFacts(withoutInstructions)
	if withInstructions < 1000 || withInstructions <= messagesOnly {
		t.Fatalf("instructions estimated %d tokens, messages only %d", withInstructions, messagesOnly)
	}
}

// An official function_call_output array uses input_text parts; the output-side
// extractor reads only output_text, which dropped the whole payload.
func TestStoredResponseTokensCountInputTextOutput(t *testing.T) {
	output, err := json.Marshal([]map[string]string{
		{"type": "input_text", "text": strings.Repeat("x", 4000)},
	})
	if err != nil {
		t.Fatal(err)
	}
	resp := &responseapi.StoredResponse{Input: []responseapi.InputItem{
		{Type: "function_call_output", CallID: "call_1", Output: output},
	}}
	if got := estimateStoredResponseTokens(resp); got < 1000 {
		t.Fatalf("a 4000-byte input_text output estimated %d tokens, want at least 1000", got)
	}
}

// The signal feeds comparison operators, so the estimate must be the history's
// real size: a session_history_tokens gate above a ceiling the estimate never
// passed could never match.
func TestHistoryTokensEstimateIsNotCapped(t *testing.T) {
	result := strings.Repeat("x", 40000)
	messages := []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "run it"}}},
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "call_1", Name: "shell", Arguments: `{"command":"ls"}`}}}},
		{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "call_1", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: result}}}}}},
	}
	if got := historyTokensFromSemanticMessages(messages); got <= 8192 {
		t.Fatalf("a 40000-byte tool result estimated %d tokens, want an uncapped count above 8192", got)
	}

	output, err := json.Marshal(strings.Repeat("x", 40000))
	if err != nil {
		t.Fatal(err)
	}
	history := []*responseapi.StoredResponse{{Input: []responseapi.InputItem{
		{Type: "function_call_output", CallID: "call_1", Output: output},
	}}}
	if got := historyTokensFromStoredResponses(history); got <= 8192 {
		t.Fatalf("a 40000-byte stored output estimated %d tokens, want an uncapped count above 8192", got)
	}
}
