package extproc

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// A Responses chain is held by its root: the request that starts a stored
// chain and every previous_response_id continuation of it share one
// protection key, derived from the root response the Router generated,
// while another chain of the same session gets its own. The conversation is
// marked derived, so it never stands in for a session.
func TestAResponsesChainIsHeldByItsRoot(t *testing.T) {
	router, registry := codexConversationRouter(t)
	cfg := router.Config.RouterLearning.Protection
	chain := func(history ...string) []*responseapi.StoredResponse {
		stored := make([]*responseapi.StoredResponse, 0, len(history))
		for _, id := range history {
			stored = append(stored, &responseapi.StoredResponse{ID: id})
		}
		return stored
	}
	identityOf := func(state *ResponseObjectState) (string, string, bool) {
		t.Helper()
		session := newCodexSession(t, router, registry)
		ctx := session.prepare(session.body)
		ctx.ResponseObjectState = state
		ctx.conversationStartTaken, ctx.conversationStartID = false, ""
		conversation, _, derived := protectionConversationID(ctx, cfg, codexSessionID)
		identity, ok := router.protectionIdentity(ctx, cfg)
		if !ok {
			t.Fatalf("no identity for %+v", state)
		}
		if source := newRouterLearningIdentityDiagnostics(identity).conversation.source; source != string(SessionProvenanceResponseChain) {
			t.Fatalf("the chain's conversation is reported from %q", source)
		}
		return conversation, identity.memoryKey, derived
	}

	start, startKey, derived := identityOf(&ResponseObjectState{ShouldStore: true, StoreSet: true, GeneratedResponseID: "resp_root"})
	if !strings.HasPrefix(start, "resp-root-") || strings.Contains(start, "resp_root") || !derived {
		t.Fatalf("the chain's start names conversation %q (derived %v)", start, derived)
	}
	for _, previous := range [][]string{{"resp_root"}, {"resp_root", "resp_2"}, {"resp_root", "resp_2", "resp_3"}} {
		state := &ResponseObjectState{PreviousResponseID: previous[len(previous)-1], ConversationHistory: chain(previous...), GeneratedResponseID: "resp_next"}
		conversation, key, _ := identityOf(state)
		if conversation != start || key != startKey {
			t.Fatalf("continuation of %v: conversation %q key %q, want the start's %q %q", previous, conversation, key, start, startKey)
		}
	}
	other, otherKey, _ := identityOf(&ResponseObjectState{PreviousResponseID: "resp_9", ConversationHistory: chain("resp_8", "resp_9")})
	if other == start || otherKey == startKey {
		t.Fatal("another chain of the session shares the first chain's key")
	}
}
