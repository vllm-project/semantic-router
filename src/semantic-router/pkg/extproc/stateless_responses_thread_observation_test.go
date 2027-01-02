package extproc

import (
	"context"
	"fmt"
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// Codex resends a whole conversation even when a tool or a rewrite has
// changed its input. The root and its reviewer keep their own observations
// but all six requests contribute to the same run.
func TestStatelessResponsesKeepThreadRoutingObservations(t *testing.T) {
	const tools = `,"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"}}]`
	const prompt = `"input":"What is the weather in Paris?"`
	const continuation = `"input":[{"role":"user","content":"What is the weather in Paris?"},
		{"type":"function_call","name":"get_weather","arguments":"{}","call_id":"call_weather"},
		{"type":"function_call_output","call_id":"call_weather","output":"sunny"}]`
	const toolCall = `"message":{"role":"assistant","content":null,"tool_calls":[{
		"id":"call_weather","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},"finish_reason":"tool_calls"`

	for _, mode := range []string{"disabled", "apply"} {
		for _, configured := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/configured=%t", mode, configured), func(t *testing.T) {
				f := newThreadObservationFixture(t, mode, configured)
				first := f.send(t, observationTurn{thread: f.run, model: "model-a", fields: prompt + tools, toolCall: toolCall})
				second := f.send(t, observationTurn{thread: f.run, model: "model-a", previous: "model-a", fields: continuation + tools})
				require.Equal(t, SessionProvenanceHeader, first.SessionProvenance)
				require.Equal(t, first.SessionID, second.SessionID, "both calls name their session")
				f.send(t, observationTurn{thread: f.run, model: "model-a", previous: "model-a", fields: `"input":"Resume from the summary"`})
				rootFinished := time.Now()
				// A child thread is a subagent, which routes in a session of
				// its own: its selection reads none of the root's models
				// (start checks what the selector saw), and it moves none.
				child := f.send(t, observationTurn{thread: "review", model: "model-b"})
				require.Equal(t, sessiontelemetry.RoutingSessionKey("codex", f.run, "agent", "review"), routingSessionStateKey(child))
				if mode == "apply" {
					require.NotEmpty(t, child.VSRLearningSessionID)
					require.False(t, child.protectionKeyApart, "the child thread's usage is not its own session's")
				}
				f.send(t, observationTurn{thread: "review", model: "model-b", previous: "model-b"})
				childDuration := time.Since(rootFinished)
				resumed := f.send(t, observationTurn{thread: f.run, model: "model-a", previous: "model-a"})
				require.GreaterOrEqual(t, f.selector.observed.AgenticSession.IdleFor, childDuration)
				f.checkReplayRun(t, resumed.RouterReplayID)
			})
		}
	}
}

func TestStatelessResponsesWithoutThreadReadSharedDispatch(t *testing.T) {
	for _, mode := range []string{"disabled", "observe"} {
		t.Run(mode, func(t *testing.T) {
			f := newThreadObservationFixture(t, mode, true)
			f.send(t, observationTurn{model: "model-a"})
			f.send(t, observationTurn{thread: "review", model: "model-b"})
			f.send(t, observationTurn{model: "model-a", previous: "model-a"})

			// Observe mode reads switch history from the session's own
			// requests: the child thread's turn is its own session's.
			state, found := sessiontelemetry.GetRouterSessionSnapshot(sessiontelemetry.RoutingSessionKey("codex", f.run), time.Now())
			require.True(t, found)
			require.Equal(t, 2, state.TurnCount)
			require.Equal(t, 0, state.SwitchCount)
			require.Equal(t, int64(10), state.CumulativePromptTokens)
			child, found := sessiontelemetry.GetRouterSessionSnapshot(sessiontelemetry.RoutingSessionKey("codex", f.run, "agent", "review"), time.Now())
			require.True(t, found)
			require.Equal(t, 1, child.TurnCount)
			require.Equal(t, int64(5), child.CumulativePromptTokens)
		})
	}
}

func TestStatelessResponsesObserveDispatchBeforeUsage(t *testing.T) {
	f := newThreadObservationFixture(t, "disabled", true)
	f.send(t, observationTurn{thread: f.run, model: "model-a"})
	f.start(t, observationTurn{thread: "review", model: "model-b"})
	// The child thread's dispatch is its own session's; the root's next
	// requests read the root's own dispatch, before any usage of it.
	f.start(t, observationTurn{model: "model-b", previous: "model-a"})
	f.start(t, observationTurn{model: "model-a", previous: "model-b"})
	f.start(t, observationTurn{thread: "second", model: "model-a"})
	f.start(t, observationTurn{thread: "review", model: "model-b", previous: "model-b"})
	f.start(t, observationTurn{thread: f.run, model: "model-b", alternate: true})
}

// Observe what actually reaches the base selector, before Protection can
// independently hold a model.
type threadObservationSelector struct {
	selectionResultSelector
	observed *selection.SelectionContext
}

func (s *threadObservationSelector) Select(ctx context.Context, selCtx *selection.SelectionContext) (*selection.SelectionResult, error) {
	s.observed = selCtx
	return s.selectionResultSelector.Select(ctx, selCtx)
}

type threadObservationFixture struct {
	router   *OpenAIRouter
	selector *threadObservationSelector
	run      string
}

// newThreadObservationFixture names Codex's headers in the configuration, or
// leaves them to the Router.
func newThreadObservationFixture(t *testing.T, mode string, configured bool) *threadObservationFixture {
	t.Helper()
	t.Cleanup(sessiontelemetry.ResetLastModelForTesting)
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	headers, identity := "", "{}"
	if configured {
		headers, identity = "headers: {session_id_headers: [session-id]}", "{headers: {session: session-id, agent: thread-id}}"
	}
	enabled := mode != "disabled"
	if !enabled {
		mode = "apply"
	}
	cfg, err := config.ParseYAMLBytes([]byte(fmt.Sprintf(`
version: v0.5
providers:
  models:
    - name: model-a
      api_format: openai
      pricing: {currency: USD, prompt_per_1m: 1, completion_per_1m: 5}
      backend_refs: [{name: a, provider: openai, endpoint: "https://api.example.com/v1"}]
    - name: model-b
      api_format: openai
      pricing: {currency: USD, prompt_per_1m: 3, completion_per_1m: 15}
      backend_refs: [{name: b, provider: openai, endpoint: "https://api.example.com/v1"}]
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: codex
    default: true
  - model_names: [vllm-sr/alternate]
    recipe: alternate
recipes:
  - name: codex
    decisions:
      - name: route
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: model-a}, {model: model-b}]
        adaptations: {protection: {mode: %s}}
  - name: alternate
    decisions:
      - name: route
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: model-a}, {model: model-b}]
global:
  router:
    %s
    learning:
      enabled: %t
      adaptation: {enabled: false}
      protection:
        enabled: %t
        identity: %s
  services:
    response_api: {enabled: true, store_backend: memory}
    router_replay: {store_backend: memory}
  plugins:
    - type: router_replay
      configuration: {enabled: true}
`, mode, headers, enabled, enabled, identity)))
	require.NoError(t, err)
	router := newParityRouter(t, cfg)
	router.CredentialResolver = newTestCredentialResolver(cfg)
	selector := &threadObservationSelector{}
	for _, recipe := range []config.RecipeName{"codex", "alternate"} {
		router.RecipeModelSelectors[recipe].Register(selection.MethodStatic, selector)
	}
	return &threadObservationFixture{router: router, selector: selector, run: uuid.NewString()}
}

type observationTurn struct {
	thread, model, previous string
	fields, toolCall        string
	affinity                string
	alternate               bool
}

func (f *threadObservationFixture) start(t *testing.T, turn observationTurn) *RequestContext {
	t.Helper()
	f.selector.result = &selection.SelectionResult{SelectedModel: turn.model, Method: selection.MethodStatic}
	f.selector.observed = nil
	ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context()}
	headers := newRequestHeaders("POST", "/v1/responses")
	identity := codexRunHeaders(f.run, f.run, "")
	switch {
	case turn.thread == "":
		delete(identity, "thread-id") // Metadata alone does not supply an explicitly configured header.
	case turn.thread != f.run:
		identity = codexRunHeaders(f.run, turn.thread, f.run)
	}
	for key, value := range identity {
		headers.RequestHeaders.Headers.Headers = append(headers.RequestHeaders.Headers.Headers, &core.HeaderValue{Key: key, Value: value})
	}
	stream := NewMockStream(nil)
	require.NoError(t, f.router.processRequestHeaders(stream, headers, ctx))
	if turn.fields == "" {
		turn.fields = `"input":"continue the task"`
	}
	entrypoint := "vllm-sr/auto"
	if turn.alternate {
		entrypoint = "vllm-sr/alternate"
	}
	request := fmt.Sprintf(`{"model":%q,"store":false,%s}`, entrypoint, turn.fields)
	require.NoError(t, f.router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: []byte(request), EndOfStream: true},
	}, ctx))
	require.NotEmpty(t, stream.Responses)
	reply := stream.Responses[len(stream.Responses)-1]
	require.Nil(t, reply.GetImmediateResponse(), "%s", reply.GetImmediateResponse().GetBody())
	require.Equal(t, turn.model, ctx.VSRSelectedModel)
	observed := f.selector.observed
	require.NotNil(t, observed)
	require.NotNil(t, observed.AgenticSession)
	require.Equal(t, turn.previous, observed.AgenticSession.PreviousModel, "thread %q", turn.thread)
	require.Equal(t, turn.previous != "", observed.AgenticSession.IdleKnown, "thread %q", turn.thread)
	require.NotNil(t, observed.CacheAffinityCtx)
	require.Equal(t, firstNonEmpty(turn.affinity, turn.previous), observed.CacheAffinityCtx.PreviousModel, "thread %q", turn.thread)
	return ctx
}

func (f *threadObservationFixture) send(t *testing.T, turn observationTurn) *RequestContext {
	t.Helper()
	ctx := f.start(t, turn)
	choice := turn.toolCall
	if choice == "" {
		choice = `"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"`
	}
	body := answerMessagesTurn(t, f.router, ctx, "application/json", fmt.Sprintf(`{
		"id":"chatcmpl-observation", "object":"chat.completion", "created":1700000000,
		"model":%q, "choices":[{"index":0,%s}],
		"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}
	}`, turn.model, choice))
	if turn.toolCall != "" {
		require.Contains(t, body, `"type":"function_call"`)
	}
	return ctx
}

func (f *threadObservationFixture) checkReplayRun(t *testing.T, finalAnswerID string) {
	t.Helper()
	var response routerreplay.RunResponse
	require.Equal(t, 200, replayAPIJSON(t, f.router, routerReplayRunPath+"?session_id="+f.run, &response))
	run := response.Run
	require.Equal(t, f.run, run.SessionID)
	require.Equal(t, 6, run.Calls)
	require.Len(t, run.Agents, 2)
	require.Equal(t, "main", run.Agents[0].Label)
	require.Equal(t, shortLearningIdentityHash("review"), run.Agents[1].ID)
	require.Equal(t, "collab_spawn", run.Agents[1].Kind)
	require.Equal(t, routerreplay.RunStatusAnswered, run.Outcome.Status)
	require.Equal(t, finalAnswerID, run.Outcome.FinalAnswerRecordID)
	require.Equal(t, []routerreplay.AggregateValue{{Name: "model-a", Value: 4}, {Name: "model-b", Value: 2}}, run.Models)
	require.Equal(t, 30, run.Cost.PromptTokens)
	require.Equal(t, 6, run.Cost.CompletionTokens)
	require.Len(t, run.Cost.ByCurrency, 1)
	require.Equal(t, "USD", run.Cost.ByCurrency[0].Currency)
	require.InDelta(t, (4*10+2*30)/1e6, run.Cost.ByCurrency[0].Total, 1e-10)
}
