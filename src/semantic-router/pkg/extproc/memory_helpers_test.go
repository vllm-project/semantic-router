package extproc

import (
	"encoding/json"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func TestExtractMemoryInfoUsesNeutralConversationAndAuthenticatedIdentity(t *testing.T) {
	request := &llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
		neutralTextMessage(llmprotocol.RoleUser, "What is Go?"),
		neutralTextMessage(llmprotocol.RoleAssistant, "A language."),
	}}
	ctx := &RequestContext{
		SemanticRequest: request,
		SessionID:       "session-7",
		Headers:         map[string]string{"x-authz-user-id": "user-7"},
	}
	sessionID, userID, history, err := extractMemoryInfo(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if sessionID != "session-7" || userID != "user-7" || len(history) != 2 {
		t.Fatalf("session=%q user=%q history=%+v", sessionID, userID, history)
	}
	history[0].Content[0].Text = "changed"
	if request.Messages[0].Content[0].Text != "What is Go?" {
		t.Fatal("returned history aliases the live neutral request")
	}
}

func TestExtractMemoryInfoPrefixesRetainedObjectHistory(t *testing.T) {
	ctx := &RequestContext{
		SemanticRequest: &llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
			neutralTextMessage(llmprotocol.RoleUser, "current"),
		}},
		Headers: map[string]string{"x-authz-user-id": "user-7"},
		ResponseObjectState: &ResponseObjectState{ConversationHistory: []*responseapi.StoredResponse{{
			Input: []responseapi.InputItem{{
				Type: responseapi.ItemTypeMessage, Role: responseapi.RoleUser,
				Content: json.RawMessage(`"previous"`),
			}},
			OutputText: "answer",
		}}},
	}
	_, _, history, err := extractMemoryInfo(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if len(history) != 3 || semanticText(history[0].Content) != "previous" ||
		semanticText(history[1].Content) != "answer" || semanticText(history[2].Content) != "current" {
		t.Fatalf("history=%+v", history)
	}
}

func TestExtractMemoryInfoRejectsMissingAuthenticatedUser(t *testing.T) {
	ctx := &RequestContext{SemanticRequest: &llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
		neutralTextMessage(llmprotocol.RoleUser, "hello"),
	}}}
	if _, _, history, err := extractMemoryInfo(ctx); err == nil || len(history) != 0 {
		t.Fatalf("history=%+v err=%v", history, err)
	}
}

func TestNeutralMemoryMessageAndCurrentUserExtraction(t *testing.T) {
	ctx := &RequestContext{SemanticRequest: &llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
		neutralTextMessage(llmprotocol.RoleUser, "first"),
		neutralTextMessage(llmprotocol.RoleAssistant, "answer"),
		neutralTextMessage(llmprotocol.RoleUser, "latest"),
	}}}
	if got := extractCurrentUserMessage(ctx); got != "latest" {
		t.Fatalf("current user message=%q", got)
	}
	if got := neutralMemoryMessage("not-a-role", "text"); got.Role != llmprotocol.RoleUser {
		t.Fatalf("unknown role=%q", got.Role)
	}
}

// Tool arguments are payload, not prose: reasoning-tag cleanup strips the
// text parts of the answer but keeps a literal <think> an argument carries,
// so valid arguments such as {"path":"<think>.txt"} reach memory intact.
func TestExtractSemanticAssistantResponseTextPreservesToolCallArguments(t *testing.T) {
	arguments := `{"path":"<think>.txt","contents":"keep me"}`
	response := &llmprotocol.Response{Output: []llmprotocol.OutputItem{{
		Role: llmprotocol.RoleAssistant,
		Content: []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "Saving your notes. <think>plan the write</think>"},
			{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{Namespace: "fs", Name: "write", Arguments: arguments}},
		},
	}}}
	want := "Saving your notes.\ntool fs.write\n" + arguments
	if got := extractSemanticAssistantResponseText(response); got != want {
		t.Fatalf("extract = %q, want %q", got, want)
	}
	if got := extractSemanticAssistantResponseText(hallucinationAssistantResponse("<think>reasoning only</think>")); got != "" {
		t.Fatalf("a pure-reasoning text part still strips to empty, got %q", got)
	}
}

func TestExtractSemanticAssistantResponseTextJoinsProseRuns(t *testing.T) {
	for _, tc := range []struct {
		name    string
		content []llmprotocol.Content
		want    string
	}{
		{"multipart spacing", []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "Hello "},
			{Kind: llmprotocol.ContentText, Text: "world"},
		}, "Hello world"},
		{"split think block", []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "A <think>plan"},
			{Kind: llmprotocol.ContentRefusal, Text: " more</think> B"},
		}, "A B"},
		{"mixed prose and tool calls", []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "Before <think>planning"},
			{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{Name: "read", Arguments: `{"file":"<think>.txt"}`}},
			{Kind: llmprotocol.ContentRefusal, Text: "Between "},
			{Kind: llmprotocol.ContentText, Text: "calls"},
			{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{Name: "list", Arguments: "{}"}},
			{Kind: llmprotocol.ContentText, Text: "<think>done</think> After"},
		}, "Before\ntool read\n" + `{"file":"<think>.txt"}` + "\nBetween calls\ntool list\n{}\nAfter"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			response := &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Role: llmprotocol.RoleAssistant, Content: tc.content}}}
			if got := extractSemanticAssistantResponseText(response); got != tc.want {
				t.Fatalf("answer = %q, want %q", got, tc.want)
			}
		})
	}
}

func neutralTextMessage(role llmprotocol.Role, text string) llmprotocol.Message {
	return llmprotocol.Message{Role: role, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}}
}

func conversationStartRequest(role llmprotocol.Role, system string, messages ...llmprotocol.Message) *llmprotocol.Request {
	return &llmprotocol.Request{
		Instructions: []llmprotocol.InstructionBlock{{Role: role, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: system}}}},
		Messages:     messages,
	}
}

func TestDeriveConversationStartIDReadsOnlyTheConversationStart(t *testing.T) {
	system := "You are a coding agent." + strings.Repeat(" Follow the repository's conventions.", 20)
	task := "Fix the failing test in parser.py." + strings.Repeat(" The traceback follows.", 40)
	base := deriveConversationStartID(conversationStartRequest(llmprotocol.RoleSystem, system,
		neutralTextMessage(llmprotocol.RoleUser, task)), "")
	if !strings.HasPrefix(base, "cc-start-") || len(base) != len("cc-start-")+16 {
		t.Fatalf("fingerprint %q", base)
	}
	for name, test := range map[string]struct {
		request *llmprotocol.Request
		tenant  string
		same    bool
	}{
		"later turns": {request: conversationStartRequest(llmprotocol.RoleSystem, system,
			neutralTextMessage(llmprotocol.RoleUser, task),
			neutralTextMessage(llmprotocol.RoleAssistant, "Running the tests."),
			neutralTextMessage(llmprotocol.RoleUser, "Now update the changelog.")), same: true},
		"developer role": {request: conversationStartRequest(llmprotocol.RoleDeveloper, system,
			neutralTextMessage(llmprotocol.RoleUser, task)), same: true},
		"instructions changed past the bound": {request: conversationStartRequest(llmprotocol.RoleSystem, system+" Today is Friday.",
			neutralTextMessage(llmprotocol.RoleUser, task)), same: true},
		"task changed past the bound": {request: conversationStartRequest(llmprotocol.RoleSystem, system,
			neutralTextMessage(llmprotocol.RoleUser, task+" One more line.")), same: true},
		"other instructions": {request: conversationStartRequest(llmprotocol.RoleSystem, "Write a five-word title.",
			neutralTextMessage(llmprotocol.RoleUser, task))},
		"other task": {request: conversationStartRequest(llmprotocol.RoleSystem, system,
			neutralTextMessage(llmprotocol.RoleUser, "Add a --dry-run flag to the release script."))},
		"tenant": {request: conversationStartRequest(llmprotocol.RoleSystem, system,
			neutralTextMessage(llmprotocol.RoleUser, task)), tenant: "tenant-a"},
	} {
		if got := deriveConversationStartID(test.request, test.tenant); (got == base) != test.same || got == "" {
			t.Errorf("%s: %q against %q, same=%t", name, got, base, test.same)
		}
	}
}

func TestDeriveConversationStartIDBoundaries(t *testing.T) {
	if got := deriveConversationStartID(&llmprotocol.Request{Messages: []llmprotocol.Message{
		neutralTextMessage(llmprotocol.RoleAssistant, "No user turn yet."),
	}}, "tenant-a"); got != "" {
		t.Fatalf("a request without instructions or user text got %q", got)
	}
	// Each part is length-prefixed, so text cannot move between parts.
	split := deriveConversationStartID(conversationStartRequest(llmprotocol.RoleSystem, "b", neutralTextMessage(llmprotocol.RoleUser, "c")), "a")
	joined := deriveConversationStartID(conversationStartRequest(llmprotocol.RoleSystem, "", neutralTextMessage(llmprotocol.RoleUser, "c")), "ab")
	if split == joined {
		t.Fatalf("tenant and instructions collide: %q", split)
	}
	wide := strings.Repeat("会", conversationStartRunes+8)
	if got := leadingRunes(wide, conversationStartRunes); !utf8.ValidString(got) || utf8.RuneCountInString(got) != conversationStartRunes {
		t.Fatalf("leadingRunes kept %d runes, valid=%t", utf8.RuneCountInString(got), utf8.ValidString(got))
	}
}

func TestConversationStartIsTakenOnceFromTheClientRequest(t *testing.T) {
	ctx := &RequestContext{SemanticRequest: conversationStartRequest(llmprotocol.RoleSystem, "You are a coding agent.",
		neutralTextMessage(llmprotocol.RoleUser, "Fix the failing test."))}
	populateSessionTransitionFields(ctx)
	taken := ctx.SessionID
	ctx.SemanticRequest.Instructions[0].Content[0].Text = "A system prompt the Router inserted."
	if got := ctx.conversationStart(); got != taken || got == "" {
		t.Fatalf("conversation start moved after the request changed: %q, was %q", got, taken)
	}
	responses := &RequestContext{
		SemanticRequest:     ctx.SemanticRequest,
		ResponseObjectState: &ResponseObjectState{SessionTrackingID: "respapi:lineage:resp_root", PreviousResponseID: "resp_root"},
	}
	if got := responses.conversationStart(); got != "" {
		t.Fatalf("a Responses request got a conversation start %q; its lineage identifies it", got)
	}
	stateless := &RequestContext{
		SemanticRequest:     ctx.SemanticRequest,
		ResponseObjectState: &ResponseObjectState{SessionTrackingID: "respapi:standalone:resp_new"},
	}
	if got := stateless.conversationStart(); got == "" {
		t.Fatal("a Responses request that carries its whole conversation got no conversation start")
	}
}

// With USER_SCOPE_NAMESPACE_SECRET the fingerprint is keyed: it holds for the
// conversation, but a plain SHA-256 of a guessed start does not match it, and
// another deployment's secret gives the same start another id.
func TestDeriveConversationStartIDIsKeyedByTheDeploymentSecret(t *testing.T) {
	request := conversationStartRequest(llmprotocol.RoleSystem, "You are a coding agent.",
		neutralTextMessage(llmprotocol.RoleUser, "Fix the failing test."))
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "")
	plain := deriveConversationStartID(request, "tenant-a")
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "deployment-a")
	keyed := deriveConversationStartID(request, "tenant-a")
	again := deriveConversationStartID(request, "tenant-a")
	otherTenant := deriveConversationStartID(request, "tenant-b")
	t.Setenv("USER_SCOPE_NAMESPACE_SECRET", "deployment-b")
	otherDeployment := deriveConversationStartID(request, "tenant-a")
	if keyed != again || len(keyed) != len(plain) || !strings.HasPrefix(keyed, "cc-start-") {
		t.Fatalf("keyed fingerprint %q then %q, plain %q", keyed, again, plain)
	}
	if keyed == plain || keyed == otherTenant || keyed == otherDeployment {
		t.Fatalf("keyed %q matches plain %q, another tenant %q or another deployment %q", keyed, plain, otherTenant, otherDeployment)
	}
}
