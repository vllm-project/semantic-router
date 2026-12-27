package extproc

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

const (
	seRecipeID             = "software-engineering"
	seClosedModelsStyle    = "closed-models"
	seEntrypointModel      = "vllm-sr/software-engineering"
	sePrimaryOpusModel     = "anthropic/claude-opus-5.5"
	sePrimaryOpusWireModel = "claude-opus-5-5"
	seMessagesPath         = "/v1/messages"
	seInitialHardPrompt    = "Implement a lock-free ring buffer with per-consumer watermarks and crash recovery."
)

var (
	composedSoftwareEngineeringOnce sync.Once
	composedSoftwareEngineeringYAML []byte
	composedSoftwareEngineeringErr  error
)

const composeWithoutStrongHighScript = `
import sys
sys.path.insert(0, sys.argv[1])
import compose
tree = compose.Recipes()
recipe = tree.routing[sys.argv[2]]
recipe["ladder"] = [
    step for step in recipe["ladder"]
    if not (step.get("model") == "strong" and step.get("effort") == "high")
]
sys.stdout.write(compose.render(tree.compose(sys.argv[2], sys.argv[3])))
`

func runRecipesComposer(args ...string) ([]byte, error) {
	pythonName := cmp.Or(strings.TrimSpace(os.Getenv("RECIPES_PYTHON")), "python3")
	python, err := exec.LookPath(pythonName)
	if err != nil {
		return nil, fmt.Errorf("locate %s for recipes/tools/compose.py: %w", pythonName, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, args...) //nolint:gosec // trusted repository composer invocation in unit tests
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf(
			"compose.py (%v): %w: %s (set RECIPES_PYTHON to a Python interpreter with PyYAML, e.g. .venv-agent/bin/python)",
			args,
			err,
			strings.TrimSpace(string(out)),
		)
	}
	return out, nil
}

func composeSoftwareEngineeringYAML(t *testing.T, removeStrongHigh bool) []byte {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	require.True(t, ok)
	composer := filepath.Join(filepath.Dir(file), "../../../../recipes/tools/compose.py")

	if !removeStrongHigh {
		composedSoftwareEngineeringOnce.Do(func() {
			composedSoftwareEngineeringYAML, composedSoftwareEngineeringErr = runRecipesComposer(
				composer, seRecipeID, "--style", seClosedModelsStyle,
			)
		})
		require.NoError(t, composedSoftwareEngineeringErr)
		return slices.Clone(composedSoftwareEngineeringYAML)
	}

	out, err := runRecipesComposer(
		"-c", composeWithoutStrongHighScript, filepath.Dir(composer), seRecipeID, seClosedModelsStyle,
	)
	require.NoError(t, err)
	return out
}

// bindComposedConfigToStub points every provider backend_ref at the local stub
// server and enables in-memory Replay inspection while leaving all model
// bindings, ladder steps, and routing/protection policy untouched.
func bindComposedConfigToStub(t *testing.T, composed []byte, hostPort string) *config.RouterConfig {
	t.Helper()
	t.Setenv("ANTHROPIC_API_KEY", "stub-anthropic-key")
	t.Setenv("GEMINI_API_KEY", "stub-gemini-key")
	t.Setenv("OPENAI_API_KEY", "stub-openai-key")

	var doc map[string]any
	require.NoError(t, yaml.Unmarshal(composed, &doc))

	providers, _ := doc["providers"].(map[string]any)
	models, _ := providers["models"].([]any)
	for _, rawModel := range models {
		modelMap, _ := rawModel.(map[string]any)
		refs, _ := modelMap["backend_refs"].([]any)
		for _, rawRef := range refs {
			refMap, _ := rawRef.(map[string]any)
			refMap["endpoint"] = hostPort
			refMap["protocol"] = "http"
		}
	}

	globalMap, _ := doc["global"].(map[string]any)
	servicesMap, _ := globalMap["services"].(map[string]any)
	if servicesMap == nil {
		servicesMap = map[string]any{}
		globalMap["services"] = servicesMap
	}
	servicesMap["router_replay"] = map[string]any{"store_backend": "memory"}
	plugins, _ := globalMap["plugins"].([]any)
	globalMap["plugins"] = append(plugins, map[string]any{
		"type":          "router_replay",
		"configuration": map[string]any{"enabled": true},
	})

	encoded, err := yaml.Marshal(doc)
	require.NoError(t, err)
	cfg, err := config.ParseYAMLBytes(encoded)
	require.NoError(t, err)
	return cfg
}

func resetMultiTurnRoutingState(t *testing.T) {
	t.Helper()
	resetAll := func() {
		sessiontelemetry.ResetRouterSessionMemoryForTesting()
		resetHeldFailoversForTesting()
		resetCompactionContinuityForTesting()
	}
	resetAll()
	t.Cleanup(resetAll)
}

// seBackend serves Anthropic Messages requests locally with no live credentials
// and rejects any other upstream path with 404 after recording the call.
type seBackend struct {
	mu     sync.Mutex
	tool   bool
	onWire func(*seRequest)
	calls  []seRequest
}

type seRequest struct {
	path string
	body map[string]any
}

func (b *seBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	req := seRequest{path: r.URL.Path, body: body}
	b.mu.Lock()
	if b.onWire != nil {
		b.onWire(&req)
	}
	b.calls = append(b.calls, req)
	tool := b.tool
	b.mu.Unlock()

	if req.path != seMessagesPath {
		http.NotFound(w, r)
		return
	}
	stop := "end_turn"
	content := any([]map[string]any{{"type": "text", "text": "Done."}})
	if tool {
		stop = "tool_use"
		content = agentToolCall("toolu_read", "Read")["content"]
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"id": "msg-se", "type": "message", "role": "assistant", "model": req.body["model"],
		"content": content, "stop_reason": stop,
		"usage": map[string]int{"input_tokens": 240, "output_tokens": 96},
	})
}

// seReader answers one turn's decision-model questions deterministically and
// records the first script or shared-state error under lock so Router fallback
// cannot mask an invalid fixture.
type seReader struct {
	mu      sync.Mutex
	signals map[string]any
	calls   int
	state   string
	err     error
}

func (d *seReader) Decide(_ context.Context, _ string, req modelservice.Request) (modelservice.Response, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.calls == 0 {
		d.state = req.State
	}
	d.calls++
	if d.err == nil && d.state != req.State {
		d.err = fmt.Errorf("different decision states in one turn")
	}
	reply, err := d.answer(req)
	if d.err == nil {
		d.err = err
	}
	return reply, err
}

func (d *seReader) answer(req modelservice.Request) (modelservice.Response, error) {
	if d.signals == nil {
		return modelservice.Response{}, fmt.Errorf("unexpected decision call on held tool turn")
	}
	answers := make(map[string]modelservice.Answer, len(req.Questions))
	for _, q := range req.Questions {
		switch q.Type {
		case "choice":
			key, _ := d.signals[q.ID].(string)
			probs := make(map[string]float64, len(q.Choices))
			for _, opt := range q.Choices {
				probs[opt.Key] = 0
			}
			if _, ok := probs[key]; !ok || key == "" {
				return modelservice.Response{}, fmt.Errorf("invalid or missing choice %q for %q", key, q.ID)
			}
			probs[key] = 1
			answers[q.ID] = modelservice.Answer{Type: q.Type, Choice: key, Confidence: 1, Probabilities: probs}
		case "noul":
			amount, ok := d.signals[q.ID].(float64)
			if !ok || amount < 0 || amount > 1 {
				return modelservice.Response{}, fmt.Errorf("invalid or missing noul for %q", q.ID)
			}
			answers[q.ID] = modelservice.Answer{Type: q.Type, Noul: amount, Confidence: 1}
		default:
			return modelservice.Response{}, fmt.Errorf("unexpected question %q (%s)", q.ID, q.Type)
		}
	}
	return modelservice.Response{Model: "scripted", Answers: answers}, nil
}

func (d *seReader) check() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.signals != nil && d.calls == 0 {
		return fmt.Errorf("instruction made no decision calls")
	}
	return d.err
}

type seConversation struct {
	id       string
	messages []map[string]any
}

type seTurn struct {
	chat                   *seConversation
	message                map[string]any
	signals                map[string]any
	decision, effort, move string
}

func seScript() []seTurn {
	a, b := &seConversation{id: "A"}, &seConversation{id: "B"}
	id := classification.SystemOneQuestionID
	fresh := map[string]any{
		id("role"): "work", id("complexity"): "hard", id("pace"): "normal",
		id("same-kind"): 0.0, id("role-change"): 0.0,
		id("continuity"): "new", id("feedback"): "neutral", "preset:feedback": "NO_FEEDBACK",
	}
	wrong := map[string]any{
		id("role"): "work", id("complexity"): "hard", id("pace"): "normal",
		id("same-kind"): 0.9, id("role-change"): 0.0,
		id("continuity"): "continues", id("feedback"): "negative-explicit",
		"preset:feedback": "WRONG_ANSWER", "preset:turn_relation": "continue",
	}
	quick := map[string]any{
		id("role"): "ask", id("complexity"): "easy", id("pace"): "faster",
		id("same-kind"): 0.9, id("role-change"): 0.0,
		id("continuity"): "continues", id("feedback"): "neutral",
		"preset:feedback": "NO_FEEDBACK", "preset:turn_relation": "continue",
	}
	// Identical opening prompts isolate the effect of explicit session IDs.
	fix := agentUserText("That's wrong: when the consumer wraps around, the watermark leaks entries. Fix it.")
	return []seTurn{
		{a, agentUserText(seInitialHardPrompt), maps.Clone(fresh), "implement-hard", "low", headers.LadderMoveFresh},
		{a, fix, wrong, "escalate", "high", headers.LadderMoveEffortUp},
		{a, agentToolResult("toolu_read", "package cache"), nil, "escalate", "high", headers.LadderMoveHold},
		{b, agentUserText(seInitialHardPrompt), maps.Clone(fresh), "implement-hard", "low", headers.LadderMoveFresh},
		{a, agentUserText("Just the answer, quickly: which line changed?"), quick, "faster", "low", headers.LadderMoveEffortDown},
	}
}

type seRoute struct{ Decision, Model, Effort, Move, Kind string }

type seDelivery struct {
	Header, Replay      seRoute
	Path, Model, Effort string
}

func (s seTurn) want() seDelivery {
	kind := headers.TurnKindInstruction
	if s.signals == nil {
		kind = headers.TurnKindTool
	}
	route := seRoute{s.decision, sePrimaryOpusModel, s.effort, s.move, kind}
	return seDelivery{route, route, seMessagesPath, sePrimaryOpusWireModel, s.effort}
}

func seDeliveryOf(t *testing.T, req seRequest, header, record seRoute) seDelivery {
	t.Helper()
	model, _ := req.body["model"].(string)
	effort, _ := upstreamField(t, req.body, "output_config", "effort").(string)
	return seDelivery{header, record, req.path, model, effort}
}

func diffDelivery(got, want seDelivery) string {
	var diffs []string
	check := func(name, g, w string) {
		if g != w {
			diffs = append(diffs, fmt.Sprintf("%s=%q (want %q)", name, g, w))
		}
	}
	check("upstream.path", got.Path, want.Path)
	check("upstream.model", got.Model, want.Model)
	check("output_config.effort", got.Effort, want.Effort)
	if got.Header != want.Header {
		diffs = append(diffs, fmt.Sprintf("header=%+v (want %+v)", got.Header, want.Header))
	}
	if got.Replay != want.Replay {
		diffs = append(diffs, fmt.Sprintf("replay=%+v (want %+v)", got.Replay, want.Replay))
	}
	return strings.Join(diffs, "; ")
}

func runSE(t *testing.T, composed []byte, script []seTurn, wireHooks ...func(turn int, req *seRequest)) (int, seDelivery, error) {
	t.Helper()
	resetMultiTurnRoutingState(t)
	backend := &seBackend{}
	server := httptest.NewServer(backend)
	t.Cleanup(server.Close)

	cfg := bindComposedConfigToStub(t, composed, strings.TrimPrefix(server.URL, "http://"))
	router := newLooperRouter(t, cfg)
	opts := routing.DefaultOptions
	opts.ExecutesFallback = true
	h := &servedModelHarness{
		router:  router,
		engine:  routing.NewEngine(router, opts),
		set:     router.upstreamSet(),
		backend: &servedModelBackend{},
	}

	readTool := map[string]any{
		"name": "Read",
		"input_schema": map[string]any{
			"type":       "object",
			"properties": map[string]any{"path": map[string]any{"type": "string"}},
		},
	}

	for i, turn := range script {
		n := i + 1
		chat := turn.chat
		step := turn.decision
		if turn.signals == nil {
			step = "tool-turn"
		}
		label := fmt.Sprintf("turn %d (session %q, step %q)", n, chat.id, step)

		reader := &seReader{signals: turn.signals}
		router.Classifier.SetDecisionDecider(reader)

		// Emit a real tool_use block on the turn preceding a scripted tool result.
		askTool := n < len(script) && script[n].signals == nil
		backend.mu.Lock()
		backend.tool = askTool
		backend.onWire = func(req *seRequest) {
			for _, hook := range wireHooks {
				hook(n, req)
			}
		}
		backend.calls = nil
		backend.mu.Unlock()

		chat.messages = append(chat.messages, turn.message)
		payload := map[string]any{"model": seEntrypointModel, "max_tokens": 1024, "messages": chat.messages}
		if askTool || turn.signals == nil {
			payload["tools"] = []map[string]any{readTool}
		}

		raw, err := json.Marshal(payload)
		require.NoError(t, err, label)
		call := h.send(t, seMessagesPath, string(raw), routing.HeaderField{
			Name:  headers.XClaudeCodeSessionID,
			Value: "se-session-" + chat.id,
		})
		require.Equal(t, http.StatusOK, call.status, "%s: %s", label, call.body)

		backend.mu.Lock()
		calls := slices.Clone(backend.calls)
		backend.mu.Unlock()
		require.Len(t, calls, 1, label)

		var reply struct {
			Content []any `json:"content"`
		}
		require.NoError(t, json.Unmarshal(call.body, &reply), label)
		require.NotEmpty(t, reply.Content, label)
		chat.messages = append(chat.messages, map[string]any{"role": "assistant", "content": reply.Content})

		get := call.header.Get
		require.Equal(t, seRecipeID, get(headers.VSRSelectedRecipe), label)

		got := seDeliveryOf(
			t,
			calls[0],
			seRoute{
				get(headers.VSRSelectedDecision),
				get(headers.VSRSelectedModel),
				get(headers.VSRSelectedReasoningEffort),
				get(headers.VSRLadderMove),
				get(headers.VSRTurnKind),
			},
			seRoute{
				call.record.Decision,
				call.record.SelectedModel,
				call.record.ReasoningEffort,
				call.record.LadderMove,
				call.record.TurnKind,
			},
		)
		if err := reader.check(); err != nil {
			return n, got, fmt.Errorf("%s: %w", label, err)
		}
		if want := turn.want(); got != want {
			return n, got, fmt.Errorf("%s: %s", label, diffDelivery(got, want))
		}
	}
	return len(script), seDelivery{}, nil
}

// Composed from the shipped Software Engineering recipe and Closed Models pack,
// a session starts hard implementation on Opus at low effort, raises effort on
// Opus when told the answer was wrong, holds that decision across its tool loop
// without calling the decision model, stays isolated from an interleaved fresh
// session with the same opening prompt, and steps back down to low on faster.
func TestSoftwareEngineeringClosedModelsMultiTurnRouting(t *testing.T) {
	n, _, err := runSE(t, composeSoftwareEngineeringYAML(t, false), seScript())
	require.NoError(t, err)
	require.Equal(t, 5, n)
}

// Removing the high-effort strong step from the recipe's ladder still selects
// escalate on turn 2 (which stateless Preview probes check), but fails the
// multi-turn check on turn 2 because upstream delivery skips Opus@high.
func TestSoftwareEngineeringMultiTurnFailsWhenHighEffortStepIsRemoved(t *testing.T) {
	n, got, err := runSE(t, composeSoftwareEngineeringYAML(t, true), seScript())
	require.ErrorContains(t, err, `turn 2 (session "A", step "escalate")`)
	require.Equal(t, 2, n)
	require.Equal(t, "escalate", got.Header.Decision)
	require.Equal(t, "escalate", got.Replay.Decision)
	require.NotEmpty(t, got.Model)
	require.True(t, got.Model != sePrimaryOpusWireModel || got.Effort != "high")
}

// Writing effort outside Anthropic Messages' output_config.effort fails the
// wire check even when response headers and Replay both report high.
func TestSoftwareEngineeringMultiTurnRejectsMisplacedWireEffortField(t *testing.T) {
	n, got, err := runSE(t, composeSoftwareEngineeringYAML(t, false), seScript(), func(turn int, req *seRequest) {
		if turn == 2 {
			delete(req.body, "output_config")
			req.body["reasoning_effort"] = "high"
		}
	})
	require.ErrorContains(t, err, `turn 2 (session "A", step "escalate")`)
	require.ErrorContains(t, err, `output_config.effort="" (want "high")`)
	require.Equal(t, 2, n)
	require.Equal(t, "high", got.Header.Effort)
	require.Equal(t, "high", got.Replay.Effort)
	require.Empty(t, got.Effort)
}

// An invalid scripted option fails the turn even when the matched decision does
// not read that signal and Router fallback would otherwise route as expected.
func TestSoftwareEngineeringMultiTurnReportsDeciderScriptError(t *testing.T) {
	script := seScript()
	script[1].signals[classification.SystemOneQuestionID("role")] = "invalid-role-option"
	n, got, err := runSE(t, composeSoftwareEngineeringYAML(t, false), script)
	require.ErrorContains(t, err, `turn 2 (session "A", step "escalate")`)
	require.ErrorContains(t, err, `"systemone:role"`)
	require.Equal(t, 2, n)
	require.Equal(t, "escalate", got.Header.Decision)
}
