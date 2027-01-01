package extproc

import (
	"context"
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// codexSessionID is the session and root thread of the captured Codex CLI
// 0.156.1 requests.
const codexSessionID = "00000000-0000-4000-8000-000000000004"

// codexConversationRouter runs protection as an agent gateway does for Codex:
// scope conversation and the default identity headers.
func codexConversationRouter(t *testing.T) (*OpenAIRouter, *selection.Registry) {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	registry := selection.NewRegistry()
	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation)
	cfg.RouterLearning.Protection.Identity.Headers.Session = nil
	cfg.RouterLearning.Protection.Identity.Headers.Conversation = nil
	return &OpenAIRouter{Config: cfg, ModelSelector: registry}, registry
}

// codexSession is a Codex CLI session through /v1/responses: the captured
// requests of its first instruction and tool turn, then the items Codex adds
// on later turns. Every request carries the whole conversation, store: false
// and no previous_response_id, as Codex sends it.
type codexSession struct {
	t        *testing.T
	router   *OpenAIRouter
	registry *selection.Registry
	turns    []map[string]any
	body     map[string]any
	headers  map[string]string
}

func newCodexSession(t *testing.T, router *OpenAIRouter, registry *selection.Registry) *codexSession {
	t.Helper()
	var turns []map[string]any
	readCodexCapture(t, "../protocolcodec/testdata/clients/codex-cli-0.156.1-tool-loop.json", &turns)
	return &codexSession{
		t: t, router: router, registry: registry, turns: turns, body: turns[0],
		headers: map[string]string{"session-id": codexSessionID, "thread-id": codexSessionID},
	}
}

func readCodexCapture(t *testing.T, path string, into any) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = json.Unmarshal(raw, into); err != nil {
		t.Fatal(err)
	}
}

// capturedToolTurn moves the session to the captured request of its first
// tool turn.
func (s *codexSession) capturedToolTurn() { s.body = s.turns[1] }

func (s *codexSession) add(items ...map[string]any) {
	input, _ := s.body["input"].([]any)
	for _, item := range items {
		input = append(input, item)
	}
	s.body["input"] = input
}

// compaction is the call Codex compacts the session with: a tool-less request
// whose last user message is its checkpoint prompt.
func (s *codexSession) compaction() map[string]any {
	side := make(map[string]any, len(s.body))
	for key, value := range s.body {
		side[key] = value
	}
	input := append([]any(nil), s.body["input"].([]any)...)
	side["input"] = append(input, codexMessage("user", codexCompactionPrompt+" Create a handoff summary for another LLM that will resume the task."))
	side["tools"] = []any{}
	return side
}

// prepare decodes a request at ingress and reads its conversation facts, as
// live routing does before selection, which also settles its session turn.
func (s *codexSession) prepare(body map[string]any) *RequestContext {
	s.t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		s.t.Fatal(err)
	}
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIResponsesV1,
		RequestID:    "request_codex_session",
		TraceContext: context.Background(),
		Headers:      map[string]string{},
		SessionID:    s.headers["session-id"],
	}
	for name, value := range s.headers {
		ctx.Headers[name] = value
	}
	ctx.sessionIDHeaders = s.router.Config.Headers.SessionIDHeaderNames()
	request, immediate := s.router.prepareProtocolRequest(raw, ctx)
	if immediate != nil || request == nil {
		s.t.Fatalf("rejected at ingress: %+v", ctx.ImmediateProtocolError)
	}
	ctx.VSRConversationFacts = s.router.prepareSignalEvaluationInput(extractSignalConversationHistory(request)).conversationFacts
	ctx.VSRConversationFacts.TurnIndex, ctx.VSRConversationFacts.HistoryTokens = sessionPositionFacts(ctx)
	return ctx
}

// selectModel runs candidate selection for a prepared request with the
// decision's algorithm proposing proposal, and commits the session decision.
// It returns the selected model and the protection key it was held under.
func (s *codexSession) selectModel(ctx *RequestContext, proposal string) (string, string) {
	s.t.Helper()
	ctx.VSRSelectedDecision = &config.Decision{Name: "choice"}
	s.registry.Register(selection.MethodStatic, selectionResultSelector{result: &selection.SelectionResult{
		SelectedModel: proposal, Score: 1, Confidence: 1, Method: selection.MethodStatic,
		AllScores: map[string]float64{proposal: 1},
	}})
	selCtx := s.router.buildSelectionContext([]config.ModelRef{{Model: "cheap"}, {Model: "frontier"}}, "choice", "", "", nil, ctx)
	selected, _, err := s.router.selectModelFromCandidates(selCtx, nil, ctx)
	if err != nil || selected == nil {
		s.t.Fatalf("selection failed: %+v, %v", selected, err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		s.t.Fatal(err)
	}
	if policy, ok := ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection); ok && policy.Reason == "missing_identity" {
		s.t.Fatalf("protection found no identity for a Codex request")
	}
	identity, _ := ctx.VSRLearningPolicy.ToMap()["identity"].(map[string]interface{})
	keyHash, _ := identity["memory_key_hash"].(string)
	return selected.Model, keyHash
}

func codexMessage(role, text string) map[string]any {
	kind := "input_text"
	if role == "assistant" {
		kind = "output_text"
	}
	return map[string]any{"type": "message", "role": role, "content": []map[string]any{{"type": kind, "text": text}}}
}

func codexReasoning(id string) map[string]any {
	return map[string]any{"type": "reasoning", "id": id, "summary": []any{}, "encrypted_content": "gAAAAB-sanitised-" + id}
}

func codexShell(callID, command, output string) []map[string]any {
	return []map[string]any{
		{"type": "function_call", "name": "exec_command", "arguments": `{"cmd": "` + command + `"}`, "call_id": callID},
		{"type": "function_call_output", "call_id": callID, "output": "Process exited with code 0\nOutput:\n" + output + "\n"},
	}
}

// Under scope conversation a Codex session's tool loop is held on the model
// its thread chose: the captured tool turn and a later turn with reasoning and
// a shell call keep it under one key, and the session turn follows the
// request's own history, as a Chat request's does. A compaction in between is
// decided under a key of its own and moves nothing.
func TestCodexResponsesAreHeldOnTheirThreadUnderConversationScope(t *testing.T) {
	router, registry := codexConversationRouter(t)
	session := newCodexSession(t, router, registry)

	first := session.prepare(session.body)
	model, key := session.selectModel(first, "frontier")
	if model != "frontier" || key == "" {
		t.Fatalf("first instruction: %q under key %q", model, key)
	}

	session.capturedToolTurn()
	toolTurn := session.prepare(session.body)
	if got, gotKey := session.selectModel(toolTurn, "cheap"); got != "frontier" || gotKey != key {
		t.Fatalf("captured tool turn: %q under key %q, want frontier under %q", got, gotKey, key)
	}
	if toolTurn.TurnIndex <= first.TurnIndex {
		t.Fatalf("session turn %d after %d: a stateless Responses request did not count its history", toolTurn.TurnIndex, first.TurnIndex)
	}

	compaction := session.prepare(session.compaction())
	if got, gotKey := session.selectModel(compaction, "cheap"); got != "cheap" || gotKey == key {
		t.Fatalf("compaction: %q under key %q, want cheap under a key of its own", got, gotKey)
	}

	session.add(codexReasoning("rs_1"))
	session.add(codexShell("call_2", "sh hello.sh", "hi")...)
	next := session.prepare(session.body)
	if got, gotKey := session.selectModel(next, "cheap"); got != "frontier" || gotKey != key {
		t.Fatalf("tool turn after the compaction: %q under key %q, want frontier under %q", got, gotKey, key)
	}
	if next.TurnIndex <= toolTurn.TurnIndex {
		t.Fatalf("session turn %d after %d", next.TurnIndex, toolTurn.TurnIndex)
	}
}

// Codex keys protection on its thread, from its headers or, when it sends
// none, from the turn metadata in client_metadata: a sub-agent thread, such
// as the approval reviewer's, is held apart from the root thread of its
// session. Without a thread, a stateless request is keyed on its
// conversation start, as a Chat request is.
func TestCodexResponsesProtectionIdentity(t *testing.T) {
	router, registry := codexConversationRouter(t)
	cfg := router.Config.RouterLearning.Protection
	root := newCodexSession(t, router, registry)
	identity, ok := router.protectionIdentity(root.prepare(root.body), cfg)
	if !ok || identity.conversationID != codexSessionID || identity.conversationHeader != "thread-id" || identity.agentID != "" {
		t.Fatalf("root thread identity = %+v, %v", identity, ok)
	}

	child := newCodexSession(t, router, registry)
	child.headers["thread-id"] = "00000000-0000-4000-8000-0000000000aa"
	childIdentity, ok := router.protectionIdentity(child.prepare(child.body), cfg)
	if !ok || childIdentity.memoryKey == identity.memoryKey || childIdentity.agentID != "00000000-0000-4000-8000-0000000000aa" {
		t.Fatalf("a sub-agent thread shares the root's key: %+v", childIdentity)
	}

	bare := newCodexSession(t, router, registry)
	bare.headers = map[string]string{}
	bareIdentity, ok := router.protectionIdentity(bare.prepare(bare.body), cfg)
	if !ok || bareIdentity.memoryKey != identity.memoryKey || bareIdentity.conversationHeader != headers.XCodexTurnMetadata {
		t.Fatalf("a request with its ids only in client_metadata: identity %+v, %v", bareIdentity, ok)
	}

	reviewer := &codexSession{t: t, router: router, registry: registry, headers: map[string]string{}}
	readCodexCapture(t, "../codexreview/testdata/codex-cli-0.166.0-approval-review.json", &reviewer.body)
	reviewIdentity, ok := router.protectionIdentity(reviewer.prepare(reviewer.body), cfg)
	const reviewSession, reviewThread = "00000000-0000-4000-8000-000000000005", "00000000-0000-4000-8000-000000000007"
	if !ok || reviewIdentity.sessionID != reviewSession || reviewIdentity.conversationID != reviewThread || reviewIdentity.agentID != reviewThread {
		t.Fatalf("the approval reviewer is not keyed on its own thread: identity %+v, %v", reviewIdentity, ok)
	}

	unthreaded := newCodexSession(t, router, registry)
	delete(unthreaded.headers, "thread-id")
	delete(unthreaded.body, "client_metadata")
	plainIdentity, ok := router.protectionIdentity(unthreaded.prepare(unthreaded.body), cfg)
	if !ok || !strings.HasPrefix(plainIdentity.conversationID, "cc-start-") || !plainIdentity.conversationDerived {
		t.Fatalf("a stateless request without thread-id: identity %+v, %v", plainIdentity, ok)
	}
}

// Codex sends local_shell_call items only with the built-in local_shell tool,
// which the Router does not carry: such a request is refused at ingress and
// never reaches protection. Codex's shell through a gateway is the function
// tool exec_command.
func TestCodexLocalShellItemsAreRefusedAtIngress(t *testing.T) {
	router, registry := codexConversationRouter(t)
	session := newCodexSession(t, router, registry)
	session.add(
		map[string]any{
			"type": "local_shell_call", "call_id": "call_9", "status": "completed",
			"action": map[string]any{"type": "exec", "command": []string{"bash", "-lc", "ls"}},
		},
		map[string]any{"type": "local_shell_call_output", "call_id": "call_9", "output": "hello.sh\n"},
	)
	raw, err := json.Marshal(session.body)
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, TraceContext: context.Background(), Headers: map[string]string{}}
	if request, immediate := router.prepareProtocolRequest(raw, ctx); immediate == nil || request != nil ||
		ctx.ImmediateProtocolError == nil || ctx.ImmediateProtocolError.Code != "invalid_input_item_variant" && ctx.ImmediateProtocolError.Code != "unsupported_input_item" {
		t.Fatalf("a local_shell_call reached routing: %+v", ctx.ImmediateProtocolError)
	}
}

// A Responses request that continues stored state, by previous_response_id,
// or that asks the Router to store its response with store: true names no
// conversation from the thread or the request. Without the lineage that ties
// its turns (no history read for the chain, no response id generated for
// its start), scope conversation holds nothing unless a conversation header
// is configured; TestAResponsesChainIsHeldByItsRoot covers the lineage.
func TestCodexResponsesContinuationsKeepTheirIdentity(t *testing.T) {
	router, registry := codexConversationRouter(t)
	cfg := router.Config.RouterLearning.Protection
	for name, state := range map[string]*ResponseObjectState{
		"previous_response_id": {PreviousResponseID: "resp_previous"},
		"store true":           {ShouldStore: true, StoreSet: true},
	} {
		session := newCodexSession(t, router, registry)
		ctx := session.prepare(session.body)
		ctx.ResponseObjectState = state
		ctx.conversationStartTaken, ctx.conversationStartID = false, ""
		if conversation, _, _ := protectionConversationID(ctx, cfg, codexSessionID); conversation != "" {
			t.Fatalf("%s: conversation %q", name, conversation)
		}
		if _, ok := router.protectionIdentity(ctx, cfg); ok {
			t.Fatalf("%s: protection found an identity", name)
		}
	}
	if !(&ResponseObjectState{StoreSet: true}).CarriesWholeConversation() || !(&ResponseObjectState{ShouldStore: true}).CarriesWholeConversation() ||
		(&ResponseObjectState{ShouldStore: true, StoreSet: true}).CarriesWholeConversation() ||
		(&ResponseObjectState{PreviousResponseID: "resp_previous"}).CarriesWholeConversation() {
		t.Fatal("CarriesWholeConversation")
	}
}

// A Responses request that leaves store unset and sends no
// previous_response_id carries its whole conversation as Codex's store: false
// request does: its response is still stored, as OpenAI's default, and
// protection names its conversation and holds its tool turns.
func TestAResponsesSessionThatLeavesStoreUnsetIsHeldLikeStoreFalse(t *testing.T) {
	router, registry := codexConversationRouter(t)
	cfg := router.Config.RouterLearning.Protection
	session := newCodexSession(t, router, registry)
	for _, turn := range session.turns {
		delete(turn, "store")
	}
	prepare := func() *RequestContext {
		ctx := session.prepare(session.body)
		state, err := router.prepareResponseObjectState(ctx, *ctx.SemanticRequest, nil)
		if err != nil {
			t.Fatal(err)
		}
		ctx.ResponseObjectState = state
		return ctx
	}
	first := prepare()
	state := first.ResponseObjectState
	if !state.ShouldStore || state.StoreSet || !state.CarriesWholeConversation() {
		t.Fatalf("store-unset request: stored %v, store set %v, whole conversation %v", state.ShouldStore, state.StoreSet, state.CarriesWholeConversation())
	}
	if _, ok := router.protectionIdentity(first, cfg); !ok {
		t.Fatal("protection found no identity for a request that leaves store unset")
	}
	model, key := session.selectModel(first, "frontier")
	session.capturedToolTurn()
	if held, heldKey := session.selectModel(prepare(), "cheap"); held != model || heldKey != key {
		t.Fatalf("tool turn on %q under key %q, want held on %q under %q", held, heldKey, model, key)
	}
}
