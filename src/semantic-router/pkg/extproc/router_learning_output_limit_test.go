package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// The reported request: narrow holds its input of about 18,000 tokens, and
// wide holds its output limit too.
const (
	moveNarrowWindow = 135_168
	moveWideWindow   = 1_048_576
	moveLargeLimit   = 128_000
	moveSmallLimit   = 8_192
	moveInstruction  = "Review this module."
)

var movePadding = strings.Repeat(" a", 17_900)

// moveGateway serves a recipe through the gateway, with a mock backend for
// each model.
type moveGateway struct {
	t        *testing.T
	router   *OpenAIRouter
	handler  http.Handler
	backends map[string]*umbrellaBackend
	decider  *scriptedRoles
}

// newMoveGateway deploys narrow with narrowWindow, zero for an unknown one,
// and wide. A recipe that names a model other gets it too, as large as wide.
func newMoveGateway(t *testing.T, narrowWindow int, recipe string, roles ...string) *moveGateway {
	t.Helper()
	return newMoveGatewayOn(t, llmprotocol.OpenAIChatV1, narrowWindow, recipe, roles...)
}

// newMoveGatewayOn is newMoveGateway with backends that speak format, Chat
// Completions or Responses.
func newMoveGatewayOn(t *testing.T, format llmprotocol.WireFormat, narrowWindow int, recipe string, roles ...string) *moveGateway {
	t.Helper()
	reset := func() {
		sessiontelemetry.ResetRouterSessionMemoryForTesting()
		sessiontelemetry.ResetLastModelForTesting()
		resetHeldFailoversForTesting()
	}
	reset()
	seed := routerLearningSamplingSeedSource
	routerLearningSamplingSeedSource = func() int64 { return 1 }
	t.Cleanup(func() { reset(); routerLearningSamplingSeedSource = seed })
	backends := map[string]*umbrellaBackend{}
	document := "version: v0.5\nlisteners: [{name: public, address: 127.0.0.1, port: 8899}]\nproviders:\n  defaults: {model: wide}\n  models:\n"
	for _, model := range []struct {
		name   string
		window int
	}{{"narrow", narrowWindow}, {"wide", moveWideWindow}, {"other", moveWideWindow}} {
		if !strings.Contains(recipe, "{model: "+model.name+"}") {
			continue
		}
		backend, server := newUmbrellaBackend(t, format)
		backends[model.name] = backend
		document += fmt.Sprintf("    - name: %s\n      tokenizer: o200k_base\n      backend_refs: [{endpoint: %q, protocol: http, provider: vllm}]\n",
			model.name, strings.TrimPrefix(server.URL, "http://"))
		if format == llmprotocol.OpenAIResponsesV1 {
			document += "      api_format: responses\n"
		}
		if model.window > 0 {
			document += fmt.Sprintf("      context_window_size: %d\n", model.window)
		}
	}
	cfg, err := config.ParseYAMLBytes([]byte(document + recipe))
	require.NoError(t, err)
	router, decider := newLooperRouter(t, cfg), &scriptedRoles{roles: roles}
	if len(roles) > 0 {
		router.Classifier.SetDecisionDecider(decider)
	}
	pools, err := upstream.Build(cfg, upstream.Options{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = pools.Close(context.Background()) })
	handler, err := gateway.NewHandler(gateway.Options{Listener: "public", Serving: gateway.Static(gateway.Serving{
		Engine: looperAdapters["sessions"](router), Upstream: pools, TrustIdentity: gateway.IdentityTrust{Headers: true},
	})})
	require.NoError(t, err)
	return &moveGateway{t: t, router: router, handler: handler, backends: backends, decider: decider}
}

// moveLearningRecipe matches work, whose tier sibling quick lists narrow.
func moveLearningRecipe(candidateSet, protection, workRefs, workExtra string) string {
	recipe := func(name string) string {
		return `  - name: ` + name + `
    signals: {keywords: [{name: quick, operator: OR, keywords: [quickly]}]}
    decisions:
      - name: quick
        priority: 100
        tier: 1
        rules: {operator: AND, conditions: [{type: keyword, name: quick}]}
        modelRefs: [{model: narrow}]
      - name: work
        priority: 1
        tier: 1
        rules: {operator: AND, conditions: []}
        modelRefs: ` + workRefs + workExtra + "\n"
	}
	return `global: {router: {learning: {enabled: true, adaptation: {enabled: true, candidate_set: ` + candidateSet + `}, protection: ` + protection + `}}}
entrypoints: [{model_names: [vllm-sr/auto], recipe: default, default: true}, {model_names: [vllm-sr/other], recipe: other}]
recipes:
` + recipe("default") + recipe("other")
}

// moveHandoffRecipe is handoffConfig over narrow and wide.
func moveHandoffRecipe(from, to string) string {
	_, recipes, _ := strings.Cut(handoffConfig(testHandoff), "recipes:")
	return strings.NewReplacer("strong", from, "fast", to).Replace("recipes:" + recipes)
}

// moveRequest is one request of an agent: an instruction and the tool turns
// after it, in format, with an output limit.
type moveRequest struct {
	format  llmprotocol.WireFormat
	model   string
	session string
	user    string
	limit   int
	prompt  string
	steps   []step
	release bool
	// headers are sent as they are, and truncation is that of a Responses
	// request.
	headers    map[string]string
	truncation string
}

func (q moveRequest) encode(t *testing.T) (string, []byte) {
	t.Helper()
	wire := map[string]any{"model": q.model}
	if q.model == "" {
		wire["model"] = "vllm-sr/auto"
	}
	path, limit, turns := "/v1/chat/completions", "max_tokens", []map[string]any{agentUserText(q.prompt)}
	for i, s := range q.steps {
		id, arguments := fmt.Sprintf("call_%d", i), string(mustToolLoopJSON(t, map[string]any{"command": s.command}))
		if q.format == llmprotocol.OpenAIResponsesV1 {
			turns = append(turns,
				map[string]any{"type": "function_call", "call_id": id, "name": s.tool, "arguments": arguments},
				map[string]any{"type": "function_call_output", "call_id": id, "output": s.output})
			continue
		}
		turns = append(turns,
			map[string]any{"role": "assistant", "content": nil, "tool_calls": []map[string]any{{"id": id, "type": "function", "function": map[string]any{"name": s.tool, "arguments": arguments}}}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": s.output})
	}
	switch q.format {
	case llmprotocol.OpenAIResponsesV1:
		path, limit = "/v1/responses", "max_output_tokens"
		wire["input"] = turns
	case llmprotocol.AnthropicMessagesV1:
		path = "/v1/messages"
		wire["messages"] = loop(nil, q.prompt, q.steps...)
	default:
		wire["messages"] = turns
	}
	if q.limit > 0 {
		wire[limit] = q.limit
	}
	if q.truncation != "" {
		wire["truncation"] = q.truncation
	}
	return path, mustToolLoopJSON(t, wire)
}

// post sends q and returns the reply alone, for concurrent use.
func (g *moveGateway) post(q moveRequest) *httptest.ResponseRecorder {
	path, body := q.encode(g.t)
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(string(body)))
	req.Header.Set("Content-Type", "application/json")
	if q.session != "" {
		req.Header.Set("x-vsr-session-id", q.session)
	}
	if q.user != "" {
		req.Header.Set(g.router.Config.Authz.Identity.GetUserIDHeader(), q.user)
	}
	if q.release {
		req.Header.Set(headers.VSRProtectionRelease, "true")
	}
	for name, value := range q.headers {
		req.Header.Set(name, value)
	}
	recorder := httptest.NewRecorder()
	g.handler.ServeHTTP(recorder, req)
	return recorder
}

// send reports what the client and the backends saw of q: "wide 128000" for an
// answer by wide with that output limit, or the refusal's status and code, and
// fails on a refused request that reached a backend.
func (g *moveGateway) send(q moveRequest) string {
	g.t.Helper()
	reply := g.post(q)
	var served []string
	for name, backend := range g.backends {
		for _, call := range backend.ownCalls() {
			limit := int64(0)
			if call.Sampling.MaxOutputTokens != nil {
				limit = *call.Sampling.MaxOutputTokens
			}
			served = append(served, fmt.Sprintf("%s %d", name, limit))
		}
	}
	if reply.Code == http.StatusOK {
		require.Len(g.t, served, 1, "one backend call per answer")
		return served[0]
	}
	require.Empty(g.t, served, "a refused request reaches no backend: %s", reply.Body)
	var failure struct {
		Error struct{ Type, Code string } `json:"error"`
	}
	require.NoError(g.t, json.Unmarshal(reply.Body.Bytes(), &failure), reply.Body.String())
	return strings.TrimSpace(fmt.Sprintf("%d %s %s", reply.Code, failure.Error.Type, failure.Error.Code))
}

// cold reports whether adaptation has no experience with model yet.
func (g *moveGateway) cold(model string) bool {
	return g.router.routerLearningRuntimeState().experienceSnapshot("", 0, model).LastUpdated.IsZero()
}

// learn gives adaptation experience with model under decision, so that it is
// not cold.
func (g *moveGateway) learn(decision, model string, verdict routerLearningOutcomeVerdict) {
	g.router.routerLearningRuntimeState().recordModelExperience(decision, 1, model, verdict, 50)
}

func moveSteps(n int) []step { return slices.Repeat([]step{bash("cat main.go")}, n) }

const (
	moveOnWide          = "wide 128000"
	moveLowered         = "narrow 113" // what narrow holds of moveLargeLimit beside the prompt
	moveOpenAIRefusal   = "400 invalid_request_error context_length_exceeded"
	moveMessagesRefusal = "400 invalid_request_error"
	moveUnprotected     = "{enabled: false}"
	moveProtected       = "{enabled: true}"
	moveHeld            = "{enabled: true, hold_decision_on_tool_turns: true}"
)

// Adaptation explores a cold model first, and a refused model stays cold. So
// it never proposes one that holds the input alone: every turn of the loop runs
// on the model that holds the output limit too, which it reaches unchanged.
func TestLearningNeverMovesATurnToAModelItsOutputLimitOverruns(t *testing.T) {
	for _, tt := range []struct {
		set, protection, session, refs string
		format                         llmprotocol.WireFormat
	}{
		{"tier", moveUnprotected, "", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"tier", moveUnprotected, "", "[{model: wide}]", llmprotocol.OpenAIResponsesV1},
		{"tier", moveUnprotected, "", "[{model: wide}]", llmprotocol.AnthropicMessagesV1},
		{"tier", moveProtected, "", "[{model: wide}]", llmprotocol.AnthropicMessagesV1},
		{"tier", moveProtected, "s1", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"tier", moveHeld, "s1", "[{model: wide}]", llmprotocol.AnthropicMessagesV1},
		{"tier", "{enabled: true, scope: session}", "s1", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"global", moveUnprotected, "", "[{model: wide}]", llmprotocol.OpenAIChatV1},
		{"global", moveProtected, "", "[{model: wide}]", llmprotocol.OpenAIResponsesV1},
		{"decision", moveUnprotected, "", "[{model: wide}, {model: narrow}]", llmprotocol.OpenAIChatV1},
	} {
		t.Run(fmt.Sprintf("%s/%s/%s/%s", tt.set, tt.protection, tt.session, tt.format), func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe(tt.set, tt.protection, tt.refs, ""))
			for turn := 0; turn <= 6; turn++ {
				require.Equal(t, moveOnWide, g.send(moveRequest{
					format: tt.format, session: tt.session, limit: moveLargeLimit, prompt: moveInstruction + movePadding, steps: moveSteps(turn),
				}), "turn %d", turn)
			}
			require.True(t, g.cold("narrow"), "a model that was never called has no experience")
			require.False(t, g.cold("wide"))
		})
	}
}

// The other side of the check: a model that holds the limit, or whose window is
// unknown, or that holds it once the decision's request_params capped it or
// final admission lowered it, is explored as before.
func TestLearningStillExploresAModelThatHoldsTheOutputLimit(t *testing.T) {
	for name, tt := range map[string]struct {
		window, limit int
		extra, want   string
	}{
		"small limit":        {moveNarrowWindow, moveSmallLimit, "", "narrow 8192"},
		"no limit":           {moveNarrowWindow, 0, "", "narrow 0"},
		"unknown window":     {0, moveLargeLimit, "", "narrow 128000"},
		"limit in the band":  {moveNarrowWindow, 117_000, "", "narrow 113"},
		"limit the cap cuts": {moveNarrowWindow, moveLargeLimit, "\n        plugins: [{type: request_params, configuration: {max_tokens_limit: 4096}}]", "narrow 4096"},
	} {
		t.Run(name, func(t *testing.T) {
			g := newMoveGateway(t, tt.window, moveLearningRecipe("tier", moveUnprotected, "[{model: wide}]", tt.extra))
			var served []string
			for turn := 0; turn <= 2; turn++ {
				served = append(served, g.send(moveRequest{limit: tt.limit, prompt: moveInstruction + movePadding, steps: moveSteps(turn)}))
			}
			require.True(t, slices.ContainsFunc(served, func(turn string) bool { return strings.HasPrefix(turn, tt.want) }), "%v", served)
			require.False(t, g.cold("narrow"))
		})
	}
}

// A limit that only the decision sets is no wish of the client's. It keeps no
// model out that has room for an answer, and comes down there.
func TestLearningExploresAModelBesideTheOutputLimitOfTheDecision(t *testing.T) {
	g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("tier", moveUnprotected, "[{model: wide}]",
		"\n        plugins: [{type: request_params, configuration: {default_max_tokens: 128000}}]"))
	var served []string
	for turn := 0; turn <= 2; turn++ {
		served = append(served, g.send(moveRequest{prompt: moveInstruction + movePadding, steps: moveSteps(turn)}))
	}
	require.True(t, slices.ContainsFunc(served, func(turn string) bool { return strings.HasPrefix(turn, moveLowered) }), "%v", served)
	require.False(t, g.cold("narrow"))
}

// A loop without a session leaves narrow, which adaptation prefers, when its
// tool results or its limit outgrow it. A failed backend call and lost session
// memory do not bring it back.
func TestLearningLeavesAModelTheLoopOutgrows(t *testing.T) {
	g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("tier", moveUnprotected, "[{model: wide}]", ""))
	g.learn("work", "narrow", routerLearningOutcomeGoodFit)
	g.learn("work", "wide", routerLearningOutcomeUnderpowered)
	for turn := range 3 {
		require.Equal(t, "narrow 8192", g.send(moveRequest{limit: moveSmallLimit, prompt: moveInstruction + movePadding, steps: moveSteps(turn)}))
	}
	grown := moveRequest{limit: 100_000, prompt: moveInstruction + movePadding, steps: []step{{tool: "Bash", output: strings.Repeat(" b", 30_000)}}}
	for turn := 0; turn < 8; turn++ {
		require.Equal(t, "wide 100000", g.send(grown), "turn %d", turn)
		grown.steps = append(grown.steps, bash("cat main.go"))
	}
	g.backends["wide"].status = http.StatusInternalServerError
	require.NotEqual(t, http.StatusOK, g.post(grown).Code)
	require.Empty(t, g.backends["narrow"].ownCalls())
	require.NotEmpty(t, g.backends["wide"].ownCalls())
	g.backends["wide"].status = 0
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	for turn := 0; turn < 8; turn++ {
		require.Equal(t, "wide 100000", g.send(grown), "turn %d after the failure", turn)
	}
}

// Nor does adaptation keep the decision's own model when the limit overruns it
// and nothing binds the loop to it: every turn runs on the candidate that holds
// it, whatever the draw and however good narrow's experience. When none does,
// the loop goes on with a lower limit.
func TestLearningLeavesADecisionModelItsOutputLimitOverruns(t *testing.T) {
	const both, quickly = "[{model: narrow}, {model: wide}]", "Review this quickly."
	for _, tt := range []struct{ set, protection, session, refs, extra, prompt string }{
		{"decision", moveUnprotected, "", both, "", moveInstruction},
		{"decision", moveProtected, "", both, "", moveInstruction},
		{"decision", moveProtected, "s1", both, "\n        adaptations: {protection: {mode: observe}}", moveInstruction},
		{"tier", moveUnprotected, "s1", "[{model: wide}]", "", quickly},
		{"global", moveHeld, "", "[{model: wide}]", "", quickly},
		{"global", moveUnprotected, "", "[{model: wide}]", "", quickly},
	} {
		t.Run(fmt.Sprintf("%s/%s/%s/%s", tt.set, tt.protection, tt.session, tt.refs), func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe(tt.set, tt.protection, tt.refs, tt.extra))
			draw := int64(0)
			routerLearningSamplingSeedSource = func() int64 { draw++; return draw }
			for _, decision := range []string{"quick", "work"} {
				g.learn(decision, "narrow", routerLearningOutcomeGoodFit)
				g.learn(decision, "wide", routerLearningOutcomeUnderpowered)
			}
			q := moveRequest{session: tt.session, limit: moveLargeLimit, prompt: tt.prompt + movePadding}
			for turn := 1; turn <= 12; turn++ {
				q.steps = moveSteps(turn)
				require.Equal(t, moveOnWide, g.send(q), "turn %d", turn)
			}
			q.limit = moveWideWindow
			require.Regexp(t, `^(narrow 11|wide 99)\d{4}$`, g.send(q), "no candidate holds it")
		})
	}
}

// A session that protection would bind is not moved off its decision's model:
// it would belong to a model that the decision may not list, and its next turn
// would answer 503.
func TestAProtectedLoopStaysWithItsDecisionsModel(t *testing.T) {
	for _, protection := range []string{moveProtected, moveHeld, "{enabled: true, scope: session}"} {
		t.Run(protection, func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("tier", protection, "[{model: wide}]", ""))
			g.learn("quick", "narrow", routerLearningOutcomeGoodFit)
			g.learn("quick", "wide", routerLearningOutcomeUnderpowered)
			q := moveRequest{session: "s1", limit: moveLargeLimit, prompt: "Review this quickly." + movePadding}
			for turn := 1; turn <= 3; turn++ {
				q.steps = moveSteps(turn)
				require.Contains(t, g.send(q), moveLowered, "turn %d", turn)
			}
			q.limit, q.steps = moveSmallLimit, moveSteps(4)
			require.Equal(t, "narrow 8192", g.send(q))
		})
	}
}

// A loop protection binds to narrow keeps it: a turn whose limit overruns it
// gets what the window holds there. One whose prompt leaves no room for an
// answer is refused with the client's own 400, which it can act on, never with a
// 503, and the loop goes on once the prompt fits again.
func TestAToolLoopStaysOnTheModelItIsBoundTo(t *testing.T) {
	for _, protection := range []string{moveProtected, moveHeld} {
		for format, refusal := range map[llmprotocol.WireFormat]string{
			llmprotocol.OpenAIChatV1: moveOpenAIRefusal, llmprotocol.OpenAIResponsesV1: moveOpenAIRefusal, llmprotocol.AnthropicMessagesV1: moveMessagesRefusal,
		} {
			t.Run(fmt.Sprintf("%s/%s", protection, format), func(t *testing.T) {
				g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("tier", protection, "[{model: wide}]", ""))
				// The tier's cold wide model is known already, so quick keeps its own.
				g.learn("quick", "wide", routerLearningOutcomeUnderpowered)
				g.learn("quick", "narrow", routerLearningOutcomeGoodFit)
				q := moveRequest{format: format, session: "s1", limit: moveSmallLimit, prompt: "Review this quickly." + movePadding}
				require.Equal(t, "narrow 8192", g.send(q))
				q.limit = moveLargeLimit
				for turn := 1; turn <= 3; turn++ {
					q.steps = moveSteps(turn)
					require.Contains(t, g.send(q), moveLowered, "turn %d", turn)
				}
				q.steps = append(moveSteps(3), step{tool: "Bash", command: "cat all.go", output: strings.Repeat(" b", 119_000)})
				require.Equal(t, refusal, g.send(q))
				q.limit, q.steps = moveSmallLimit, moveSteps(4)
				require.Equal(t, "narrow 8192", g.send(q))
			})
		}
	}
}

// Adaptation may propose another model than both the decision's own and the one
// protection binds the loop to. The bound model stays a candidate, or the turn
// would fail with a 503 that an agent retries as sent.
func TestABoundModelStaysACandidateBesideAnotherProposal(t *testing.T) {
	g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("decision", moveProtected, "[{model: wide}, {model: narrow}, {model: other}]", ""))
	g.learn("work", "wide", routerLearningOutcomeUnderpowered)
	g.learn("work", "other", routerLearningOutcomeGoodFit)
	q := moveRequest{session: "s1", limit: moveSmallLimit, prompt: moveInstruction + movePadding}
	require.Equal(t, "narrow 8192", g.send(q), "the cold model is explored")
	q.limit = moveLargeLimit
	for turn := 1; turn <= 3; turn++ {
		q.steps = moveSteps(turn)
		require.Contains(t, g.send(q), moveLowered, "turn %d", turn)
	}
}

// At the next instruction, or when the client releases the hold, the session is
// free to leave narrow, and its loop then stays on wide.
func TestASessionLeavesTheNarrowModelAtItsNextInstruction(t *testing.T) {
	for _, release := range []bool{false, true} {
		t.Run(fmt.Sprintf("release=%t", release), func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("tier", "{enabled: true, release: {enabled: true}, tuning: {min_turns_before_switch: 0}}", "[{model: wide}]", ""))
			g.learn("quick", "wide", routerLearningOutcomeUnderpowered)
			g.learn("quick", "narrow", routerLearningOutcomeGoodFit)
			require.Equal(t, "narrow 8192", g.send(moveRequest{session: "s1", limit: moveSmallLimit, prompt: "Review this quickly." + movePadding}))
			q := moveRequest{session: "s1", limit: moveLargeLimit, prompt: moveInstruction + movePadding, release: release}
			for turn := 0; turn <= 4; turn++ {
				q.steps = moveSteps(turn)
				require.Equal(t, moveOnWide, g.send(q), "turn %d", turn)
				q.release = false
			}
		})
	}
}

// A handoff to a model that the turn's output limit overruns waits: the loop
// stays where it is served, nothing is noted, and it is handed over on the
// first turn whose limit fits.
func TestAHandoffWaitsUntilItsModelHoldsTheOutputLimit(t *testing.T) {
	steps := append([]step{edit(), edit(), bash("go test ./...")}, moveSteps(5)...)
	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(format), func(t *testing.T) {
			g := newMoveGateway(t, moveNarrowWindow, moveHandoffRecipe("wide", "narrow"), "plan")
			q := moveRequest{format: format, session: "s1", limit: moveLargeLimit, prompt: "Plan and make the cache migration." + movePadding}
			for turn := 0; turn <= 6; turn++ {
				q.steps = steps[:turn]
				require.Equal(t, moveOnWide, g.send(q), "turn %d", turn)
			}
			q.limit, q.steps = moveSmallLimit, steps[:7]
			require.Equal(t, "narrow 8192", g.send(q), "the handoff goes ahead")
			q.steps = steps[:8]
			require.Equal(t, "narrow 8192", g.send(q), "and the loop stays there")
			q.limit = moveLargeLimit
			require.Contains(t, g.send(q), "narrow 112", "a loop on the handoff's model stays there with a lower limit")
			require.Equal(t, 1, g.decider.calls(), "no turn is decided anew")
		})
	}
}

// The way back is a move too: a loop whose handoff model keeps failing returns
// only to a model that holds the turn.
func TestAStuckHandoffReturnsOnlyToAModelThatHoldsTheOutputLimit(t *testing.T) {
	failed := step{tool: "Bash", command: "pytest", output: "==== 2 failed, 10 passed in 0.12s ===="}
	steps := []step{edit(), edit(), bash("make"), failed, failed, failed}
	g := newMoveGateway(t, moveNarrowWindow, moveHandoffRecipe("narrow", "wide"), "plan")
	q := moveRequest{format: llmprotocol.AnthropicMessagesV1, session: "s1", prompt: "Plan it." + movePadding}
	for turn, want := range []struct {
		limit  int
		served string
	}{
		{moveSmallLimit, "narrow 8192"},
		{moveSmallLimit, "narrow 8192"},
		{moveSmallLimit, "narrow 8192"},
		{moveSmallLimit, "wide 8192"}, // handed over
		{moveLargeLimit, moveOnWide},
		{moveLargeLimit, moveOnWide},    // stuck, but narrow holds no such turn
		{moveSmallLimit, "narrow 8192"}, // returned
	} {
		q.limit, q.steps = want.limit, steps[:turn]
		require.Equal(t, want.served, g.send(q), "turn %d", turn)
	}
}

// Sessions of several users and recipes at once, their turns answered in any
// order, never reach narrow, and share no state that would move one of them.
func TestLearningMovesNoConcurrentSessionToAnOverrunModel(t *testing.T) {
	for _, protection := range []string{moveUnprotected, moveHeld} {
		g := newMoveGateway(t, moveNarrowWindow, moveLearningRecipe("tier", protection, "[{model: wide}]", ""))
		var sessions sync.WaitGroup
		for n := range 8 {
			sessions.Add(1)
			go func() {
				defer sessions.Done()
				q := moveRequest{
					model: []string{"vllm-sr/auto", "vllm-sr/other"}[n%2], user: fmt.Sprintf("user-%d", n%4), session: fmt.Sprintf("s%d", n/4),
					limit: moveLargeLimit, prompt: moveInstruction + movePadding,
				}
				for turn := 0; turn <= 5; turn++ {
					q.steps = moveSteps(turn)
					if reply := g.post(q); reply.Code != http.StatusOK {
						t.Errorf("session %d turn %d: %d %s", n, turn, reply.Code, reply.Body)
					}
				}
			}()
		}
		sessions.Wait()
		require.Empty(t, g.backends["narrow"].ownCalls())
		require.Len(t, g.backends["wide"].ownCalls(), 48)
		require.True(t, g.cold("narrow"))
	}
}

// outputLimitOverruns has to be certain. It rules a model out exactly when final
// admission prefers another one, at every edge of the window's band, and never
// where final admission leaves the request to the backend.
func TestOutputLimitOverrunsAsFinalAdmissionJudges(t *testing.T) {
	const window = 32_768
	decode := func(format llmprotocol.WireFormat, body string) *llmprotocol.Request {
		request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, []byte(body))
		require.NoError(t, err)
		return &request
	}
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"exact": {ContextWindowSize: window, Tokenizer: "o200k_base"}, "proxy": {ContextWindowSize: window}, "unknown": {},
		"responses": {ContextWindowSize: window, Tokenizer: "o200k_base", APIFormat: config.APIFormatResponses},
	}}}}
	text := decode(llmprotocol.OpenAIChatV1, `{"model":"auto","messages":[{"role":"user","content":"Review this.`+strings.Repeat(" a", 6_000)+`"}]}`)
	count, _, counted := router.contextTokens(&RequestContext{SemanticRequest: text}, nil, "exact")
	require.True(t, counted)
	overrun := 0
	for model, margin := range map[string]float64{"exact": 0.03, "proxy": 0.30, "unknown": 0} {
		edge := int(math.Floor(float64(count) / (1 + margin)))
		for _, room := range []int{-1, 0, 1, edge - 1, edge, edge + 1, count - 1, count, count + 1, 2 * count, window} {
			request := *text
			limit := int64(window - room)
			request.Sampling.MaxOutputTokens = &limit
			ctx := &RequestContext{SemanticRequest: &request}
			admission := dispatchAdmission{Model: model, ContextWindow: router.contextWindowSize(model)}
			if model != "unknown" { // admitProviderBody checks no unknown window
				var err error
				admission, err = router.admitFinalRequest(admission, &request, llmprotocol.OpenAIChatV1, ctx)
				require.NoError(t, err, "the window has room for an answer")
			}
			request.Sampling.MaxOutputTokens = &limit
			crowded := router.crowdsOutputLimit(ctx, admission)
			require.Equal(t, crowded, router.outputLimitOverruns(ctx, nil, model, moveOutputLimit(ctx, nil)), "%s with room for %d of %d tokens", model, room, count)
			if crowded {
				overrun++
			}
		}
	}
	require.Equal(t, 10, overrun)

	const limit = window - 1_000
	asking := func(request *llmprotocol.Request, limit int) *RequestContext {
		view := *request
		view.Sampling.MaxOutputTokens = llmprotocol.Int64(int64(limit))
		return &RequestContext{SemanticRequest: &view}
	}
	media := `{"model":"auto","messages":[{"role":"user","content":[{"type":"text","text":"` + strings.Repeat(" a", 6_000) + `"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}`
	picture := decode(llmprotocol.OpenAIChatV1, media)
	require.False(t, router.outputLimitOverruns(asking(picture, limit), nil, "exact", limit), "media is not counted")
	require.True(t, router.outputLimitOverruns(asking(picture, window), nil, "exact", window), "but a limit as large as the window leaves it no room")

	shortened := decode(llmprotocol.OpenAIResponsesV1, `{"model":"auto","truncation":"auto","input":"`+strings.Repeat(" a", 6_000)+`"}`)
	for room, overruns := range map[int]bool{-1: true, 0: true, 1_000: false} { // a Responses backend shortens the input itself
		ctx := asking(shortened, window-room)
		view := *ctx.SemanticRequest
		admission, err := router.admitFinalRequest(dispatchAdmission{Model: "responses", ContextWindow: window}, &view, llmprotocol.OpenAIResponsesV1, ctx)
		require.NoError(t, err)
		require.Equal(t, overruns, *view.Sampling.MaxOutputTokens < int64(window-room), "room for %d", room)
		require.Equal(t, overruns, router.crowdsOutputLimit(ctx, admission), "room for %d", room)
		require.Equal(t, overruns, router.outputLimitOverruns(ctx, nil, "responses", window-room), "room for %d", room)
	}
	require.True(t, router.outputLimitOverruns(asking(shortened, limit), nil, "exact", limit), "a Chat backend cannot")

	compressing := &config.Decision{Name: "work", Plugins: []config.DecisionPlugin{{
		Type:          config.DecisionPluginContext,
		Configuration: config.MustStructuredPayload(map[string]any{"enabled": true, "compress": map[string]any{"targets": map[string]any{"tool_results": map[string]any{"mode": "extractive"}}}}),
	}}}
	require.NotNil(t, contextCompression(compressing.Plugins))
	require.False(t, router.outputLimitOverruns(asking(text, limit), compressing, "exact", limit), "compression may still make room")
}

// A limit that only the route sets rules a model out where final admission
// refuses the request, and nowhere else: the window has no room for an answer.
func TestALimitOfTheRouteOverrunsWhereFinalAdmissionRefuses(t *testing.T) {
	const limit = 128_000
	setting := &config.Decision{Name: "work", Plugins: []config.DecisionPlugin{{
		Type: config.DecisionPluginRequestParams, Configuration: config.MustStructuredPayload(map[string]any{"default_max_tokens": limit}),
	}}}
	for words, windows := range map[int][2]int{3_000: {3_250, 3_500}, 40_000: {42_700, 43_100}} {
		sent := &RequestContext{SemanticRequest: testNeutralRequest("auto", strings.Repeat(" a", words))}
		refused, taken := 0, 0
		for window := windows[0]; window < windows[1]; window += 10 {
			router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
				"model": {ContextWindowSize: window, Tokenizer: "o200k_base"},
			}}}}
			request := *sent.SemanticRequest
			request.Sampling.MaxOutputTokens = llmprotocol.Int64(limit)
			admission, err := router.admitFinalRequest(dispatchAdmission{Model: "model", ContextWindow: window}, &request, llmprotocol.OpenAIChatV1, sent)
			require.Equal(t, isFinalContextOverflow(err), router.outputLimitOverruns(sent, setting, "model", moveOutputLimit(sent, setting)), "window %d", window)

			dispatched := *sent.SemanticRequest
			dispatched.Sampling.MaxOutputTokens = llmprotocol.Int64(limit)
			ctx := &RequestContext{SemanticRequest: &dispatched, routeOutputLimit: true}
			require.Equal(t, isFinalContextOverflow(err), router.outputLimitOverruns(ctx, setting, "model", moveOutputLimit(ctx, setting)), "window %d, once dispatched", window)
			if err != nil {
				refused++
				require.Equal(t, answerRoom(limit, window), *admission.ReservedOutputTokens, "Replay has what the refusal names")
			} else {
				taken++
			}
		}
		require.Positive(t, refused)
		require.Positive(t, taken)
	}
}
