package extproc

import (
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func TestResponseThreadRequiresConfiguredIdentityAndWholeConversation(t *testing.T) {
	r := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := routerLearningRequestContext(uuid.NewString(), "")
	ctx.Headers[headers.CodexThreadID] = "review"
	ctx.Headers["x-worker"] = "review"
	ctx.ResponseObjectState = &ResponseObjectState{}
	require.Nil(t, r.openResponseThread(ctx))

	identity := &r.Config.RouterLearning.Protection.Identity.Headers
	identity.Agent = stringPtr("x-worker")
	require.NotNil(t, r.openResponseThread(ctx), "omitted store with a pinned session")
	identity.Session = stringPtr("x-run")
	require.Nil(t, r.openResponseThread(ctx), "the configured session header is missing")
	ctx.Headers["x-run"] = "run"
	ctx.Headers["x-worker"] = "  "
	require.Nil(t, r.openResponseThread(ctx))
	ctx.Headers["x-worker"] = "review"
	for _, state := range []*ResponseObjectState{nil, {ShouldStore: true, StoreSet: true}, {PreviousResponseID: "resp_prior"}} {
		ctx.ResponseObjectState = state
		require.Nil(t, r.openResponseThread(ctx))
	}
	ctx.ResponseObjectState = &ResponseObjectState{}
	ctx.Routing.SelectPassthrough()
	require.Nil(t, r.openResponseThread(ctx))
}

func TestResponseThreadKeepsUserAndSideRequestsApart(t *testing.T) {
	r := &OpenAIRouter{Config: &config.RouterConfig{}}
	r.Config.RouterLearning.Protection.Identity.Headers.Agent = stringPtr("x-worker")
	ctx := routerLearningRequestContext(uuid.NewString(), "")
	ctx.ResponseObjectState = &ResponseObjectState{}
	ctx.Headers["x-worker"], ctx.Headers[headers.AuthzUserID] = "review", "alice"
	now := time.Now()
	thread := r.openResponseThread(ctx)
	thread.dispatch("resp_a", "model-a", now.Add(-10*time.Minute))
	thread.served("model-a", now.Add(-5*time.Minute))

	ctx.Headers[headers.AuthzUserID] = "bob"
	require.Empty(t, r.openResponseThread(ctx).last.Model)
	ctx.Headers[headers.AuthzUserID] = "alice"
	ctx.Headers[headers.XClaudeCodeRequestClass] = "auxiliary"
	require.Empty(t, r.openResponseThread(ctx).last.Model)
	delete(ctx.Headers, headers.XClaudeCodeRequestClass)
	model, idle, known := r.openResponseThread(ctx).previous(now)
	require.True(t, known)
	require.Equal(t, "model-a", model)
	require.Equal(t, 5*time.Minute, idle)
}

// A shared prefix can still suggest a model for a cold child. It does not
// give the child its parent's idle time or cache accounting.
func TestResponseThreadKeepsExplicitPromptCacheAffinity(t *testing.T) {
	f := newThreadObservationFixture(t, "disabled", true)
	prefix := `"input":"continue","prompt_cache_key":"` + f.run + `"`
	f.send(t, observationTurn{thread: f.run, model: "model-a", fields: prefix})
	f.start(t, observationTurn{thread: "review", model: "model-b", fields: prefix, affinity: "model-a"})
	require.Nil(t, f.selector.observed.AgenticSession.CacheReceipt)
	require.Empty(t, f.selector.observed.AgenticSession.MemoryCacheAccountingSource)
	f.start(t, observationTurn{thread: "second", model: "model-b", fields: `"input":"continue","prompt_cache_key":"different"`})
}

func TestResponseThreadIgnoresBlockedFallbackUsage(t *testing.T) {
	f := newThreadObservationFixture(t, "disabled", true)
	ctx := f.start(t, observationTurn{thread: f.run, model: "model-a"})
	ctx.RequestModel, ctx.ResponsePath = "model-b", headers.ResponsePathBlocked
	recordSessionLastModel(ctx)
	f.start(t, observationTurn{thread: f.run, model: "model-a", previous: "model-a"})
}

// The native gateway accepts the fallback's answer before the next request
// reads the thread. Protection keeps its own dispatch owner.
func TestResponseThreadFollowsServedFallback(t *testing.T) {
	h := newServedModelHarness(t, func(cfg string) string {
		cfg = strings.Replace(cfg, "  services:", "  services:\n    response_api: {enabled: true, store_backend: memory}", 1)
		return strings.Replace(cfg, "scope: session}", "scope: session, identity: {headers: {agent: thread-id}}}", 1)
	})
	run := uuid.NewString()
	send := func(thread string) servedCall {
		return h.send(t, "/v1/responses", `{"model":"vllm-sr/auto","store":false,"input":"FAILOVER question"}`,
			routing.HeaderField{Name: "session-id", Value: run}, routing.HeaderField{Name: "thread-id", Value: thread})
	}
	first := send(run)
	require.Equal(t, http.StatusOK, first.status)
	require.Equal(t, []string{"fail-model", "cheap-model"}, first.called)
	require.Equal(t, "cheap-model", first.record.SelectedModel)
	selector := &threadObservationSelector{}
	selector.result = &selection.SelectionResult{SelectedModel: "cheap-model", Method: selection.MethodStatic}
	h.router.RecipeModelSelectors["agent"].Register(selection.MethodStatic, selector)
	require.Equal(t, http.StatusOK, send("review").status)
	require.NotNil(t, selector.observed)
	require.Empty(t, selector.observed.AgenticSession.PreviousModel)
	require.Equal(t, http.StatusOK, send(run).status)
	require.Equal(t, "cheap-model", selector.observed.AgenticSession.PreviousModel)
}

// Even the same user turn on the same model can have two in-flight calls.
// The first call's accepted fallback must not change the second dispatch.
func TestResponseThreadIgnoresLateFallback(t *testing.T) {
	for _, backend := range []string{"local", "redis"} {
		t.Run(backend, func(t *testing.T) {
			f := newThreadObservationFixture(t, "disabled", false)
			if backend == "redis" {
				publishSharedMemoStore(t)
			}
			first := f.start(t, observationTurn{thread: f.run, model: "model-a"})
			next := f.start(t, observationTurn{thread: f.run, model: "model-a", previous: "model-a"})
			require.Equal(t, first.committedSessionDecision.DecisionTurn, next.committedSessionDecision.DecisionTurn)
			fallback := &fallbackCandidate{
				model: "model-b", ref: &config.ModelRef{Model: "model-b"}, dispatch: &providerDispatch{},
			}
			f.router.recordServedFallback(first, fallback)
			require.Equal(t, "model-a", f.router.openResponseThread(next).last.Model)
			pending := string(next.responseThread.dispatched)
			f.router.recordServedFallback(next, fallback)
			if backend == "redis" {
				// Another Router still has the original dispatch in memory.
				responseThreads.putLocal(next.responseThread.key, pending, "", responseThreadTTL, time.Now())
			}
			f.start(t, observationTurn{thread: f.run, model: "model-a", previous: "model-b"})
		})
	}
}
