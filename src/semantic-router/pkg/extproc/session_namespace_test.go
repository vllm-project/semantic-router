package extproc

import (
	"net/http"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// asVersion renames loopConfig's recipe to a version's name, in namespace when
// that is not empty.
func asVersion(t *testing.T, from, to, namespace string) func(string) string {
	t.Helper()
	return func(cfg string) string {
		cfg = replacing(t, "recipe: "+from+",", "recipe: "+to+",")(cfg)
		if namespace != "" {
			return replacing(t, "  - name: "+from+"\n    session_namespace: "+namespace+"\n", "  - name: "+to+"\n    session_namespace: "+namespace+"\n")(cfg)
		}
		return replacing(t, "  - name: "+from+"\n", "  - name: "+to+"\n")(cfg)
	}
}

// inNamespace puts loopConfig's recipe in a namespace.
func inNamespace(t *testing.T, namespace string) func(string) string {
	t.Helper()
	return replacing(t, "  - name: agent\n", "  - name: agent\n    session_namespace: "+namespace+"\n")
}

// A new version of a recipe has a name of its own and lists another model
// first. In one session_namespace a session goes on where it was: a tool turn
// is held, and the next instruction knows the model the session had. Without
// one, the version begins the session anew. Replay names the version.
func TestASessionGoesOnInTheNextVersionOfItsRecipe(t *testing.T) {
	for _, tc := range loopMoves {
		for _, namespace := range []string{"coding", ""} {
			t.Run(tc.name+"/"+namespace, func(t *testing.T) {
				edits := []func(string) string{withLoopModels(tc.from, tc.to)}
				if namespace != "" {
					edits = append(edits, inNamespace(t, namespace))
				}
				agent := newLoopAgent(t, tc.client, edits...)
				agent.secondLoop(t, tc.from)

				agent.h.load(t, asVersion(t, "agent", "agent-v2", namespace),
					replacing(t, "modelRefs: [{model: "+tc.from+"}, {model: "+tc.to+"}]", "modelRefs: [{model: "+tc.to+"}, {model: "+tc.from+"}]"))
				moved := agent.toolTurn(t, "package b")
				require.Equal(t, http.StatusOK, moved.status, string(moved.body))
				require.Equal(t, "agent-v2", moved.record.Recipe)
				require.Equal(t, "agent-v2", moved.header.Get("x-vsr-selected-recipe"))
				if namespace == "" {
					require.Equal(t, []string{tc.to}, moved.called)
					require.NotEqual(t, toolTurnHoldReason, protectionReason(moved))
					return
				}
				requireHeld(t, moved, tc.from)

				agent.answer("package c")
				agent.shorten(loopSummary)
				requireHeld(t, agent.send(t), tc.from)
				agent.answer("ok")
				agent.say("The tests are written.")
				next := agent.instruct(t, "WORK on the notes")
				require.Equal(t, tc.from, sessionPolicyString(next.record, "current_model"))
				require.Equal(t, "coding::work", sessionPolicyString(next.record, "last_decision_name"))
			})
		}
	}
}

// The next version no longer lists the loop's model: the loop goes on with one
// it lists, and says that it was let go, as when its own version changes.
func TestALoopWhoseModelLeftTheNextVersionGoesOn(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), inNamespace(t, "coding"))
	agent.secondLoop(t, "claude-a")
	agent.h.load(t, asVersion(t, "agent", "agent-v2", "coding"), withOnly(t, "claude-b"))
	moved := agent.toolTurn(t, "package b")
	require.Equal(t, []string{"claude-b"}, moved.called, string(moved.body))
	require.Equal(t, selection.LoopReleaseNotListed, loopRelease(moved))
	require.Equal(t, "claude-a", sessionPolicyString(moved.record, "current_model"))
	requireHeld(t, agent.toolTurn(t, "package c"), "claude-b")
}

// A loop that outgrew its model's window is told to compact in the next
// version too, which would have a wider model for it.
func TestALoopThatOutgrewItsModelIsToldToCompactInTheNextVersion(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), inNamespace(t, "coding"),
		withWindows(t, map[string]int{"claude-a": 2000, "claude-b": 100_000}))
	agent.secondLoop(t, "claude-a")
	agent.h.load(t, asVersion(t, "agent", "agent-v2", "coding"))
	agent.answer(strings.Repeat(englishSentence, 400))
	refused := agent.exchange(t)
	require.Equal(t, http.StatusBadRequest, refused.status, string(refused.body))
	require.Contains(t, string(refused.body), "prompt is too long: ")
}

// A version can go on with the sessions of one that has no namespace, by that
// one's name.
func TestAVersionCanNameTheRecipeBeforeIt(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"))
	agent.secondLoop(t, "claude-a")
	agent.h.load(t, asVersion(t, "agent", "agent-v2", ""), replacing(t, "  - name: agent-v2\n", "  - name: agent-v2\n    session_namespace: agent\n"),
		replacing(t, "modelRefs: [{model: claude-a}, {model: claude-b}]", "modelRefs: [{model: claude-b}, {model: claude-a}]"))
	requireHeld(t, agent.toolTurn(t, "package b"), "claude-a")
}

// A fallback took the loop over under the version before. The loop stays with
// the model that answered, and the next instruction starts again from the one
// its instruction was held on.
func TestAFailoverIsKnownToTheNextVersion(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), inNamespace(t, "coding"),
		replacing(t, "modelRefs: [{model: claude-a}, {model: claude-b}]\n", "modelRefs: [{model: claude-a}, {model: claude-b}]\n        fallback: {enabled: true, max_attempts: 2}\n"))
	answer, failing := agent.h.backend.answer, atomic.Bool{}
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		if failing.Load() && body["model"] == "claude-a" {
			w.WriteHeader(http.StatusServiceUnavailable)
			return true
		}
		return answer(w, r, body)
	}
	agent.secondLoop(t, "claude-a")
	failing.Store(true)
	require.Equal(t, []string{"claude-a", "claude-b"}, agent.toolTurn(t, "package b").called)
	failing.Store(false)

	agent.h.load(t, asVersion(t, "agent", "agent-v2", "coding"))
	requireHeld(t, agent.toolTurn(t, "package c"), "claude-b")
	agent.answer("ok")
	agent.say("The tests are written.")
	require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK on the notes").called)
}

// Preview reads a session where live routing keeps it, and knows the decision it
// was routed by: the next instruction stays on the model of a decision that
// did not change.
func TestPreviewReadsASessionInItsNamespace(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), inNamespace(t, "coding"),
		replacing(t, "protection: {enabled: true,", "protection: {enabled: true, tuning: {min_turns_before_switch: 9},"))
	agent.extra = append(agent.extra, routing.HeaderField{Name: "x-conversation-id", Value: "conversation"})
	agent.secondLoop(t, "claude-a")
	agent.h.load(t, asVersion(t, "agent", "agent-v2", "coding"),
		replacing(t, "modelRefs: [{model: claude-a}, {model: claude-b}]", "modelRefs: [{model: claude-b}, {model: claude-a}]"))
	router := agent.h.router
	recipe, ok := router.Config.RecipeByName("agent-v2")
	require.True(t, ok)
	preview := router.SelectModelForEval(services.EvalModelSelectionInput{
		Recipe: recipe.Name, Decision: &recipe.Profile.Decisions[0], Query: "WORK on",
		PreviewContext: &services.PreviewContext{SessionID: agent.session, ConversationID: "conversation"},
	})
	require.Equal(t, services.EvalSelectionSelected, preview.Status, preview.Reason)
	require.Equal(t, "claude-a", preview.SelectedModel)
}

// Every key of a session's state follows the namespace. What names a decision
// in metrics follows the recipe.
func TestSessionKeysFollowTheNamespace(t *testing.T) {
	keys := func(name, namespace config.RecipeName) map[string]string {
		ctx := &RequestContext{
			SessionID: "session", VSRLearningSessionID: "session/conversation", VSRSelectedDecisionName: "work",
			SemanticRequest: &llmprotocol.Request{PromptCacheKey: "cache"},
		}
		ctx.Routing.SelectRecipe(&config.RoutingRecipe{Name: name, Profile: config.RoutingProfile{SessionNamespace: namespace}})
		router := &OpenAIRouter{Config: &config.RouterConfig{}}
		selCtx := router.buildSelectionContext(nil, "work", "", "", nil, ctx)
		thread := &OpenAIRouter{Config: &config.RouterConfig{}}
		header := "thread-id"
		thread.Config.RouterLearning.Protection.Identity.Headers.Agent = &header
		stateless := *ctx
		stateless.ResponseObjectState = &ResponseObjectState{}
		stateless.Headers = map[string]string{"session-id": "session", "thread-id": "thread"}
		return map[string]string{
			"session":          routingSessionStateKey(ctx),
			"protection":       protectionSessionStateKey(ctx),
			"learning":         routingLearningStateKey(ctx),
			"prompt cache":     promptCacheKeyStateKey(ctx),
			"selection":        selCtx.SessionStateKey,
			"fallback":         selectionSessionStateKey(&selection.SelectionContext{RecipeName: name, SessionScope: selCtx.SessionScope, SessionID: "session"}),
			"decision":         selCtx.SessionDecisionKey(),
			"responses thread": thread.resolveResponseThreadObservationKey(&stateless),
			"metrics":          requestDecisionStateKey(ctx),
			"experience":       selectionDecisionStateKey(selCtx),
		}
	}
	first, second, apart := keys("coding-v7", "coding"), keys("coding-v8", "coding"), keys("coding-v8", "")
	for name, key := range first {
		require.NotEmpty(t, key, name)
		if name == "metrics" || name == "experience" {
			require.Equal(t, apart[name], second[name], name)
			require.NotEqual(t, key, second[name], name)
			continue
		}
		require.Equal(t, key, second[name], name)
		require.NotEqual(t, key, apart[name], name)
	}
	unscoped := &selection.SelectionContext{RecipeName: "coding-v8", DecisionName: "work"}
	require.Equal(t, apart["decision"], unscoped.SessionDecisionKey())
}
