package extproc

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// matrixConfig has one decision and one model for each kind of provider, as an
// operator who serves coding agents sets them up: the losses the shipped
// recipes accept, a tool loop held on its decision, and prompt caching on for
// the Claude model (recipes/tools/compose.py).
const matrixConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: claude}
  models:
MODELS
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: agent, default: true}
recipes:
  - name: agent
    signals:
      keywords:
KEYWORDS
    decisions:
DECISIONS
global:
  router:
    allow_lossy_translation: [tools.defer_loading, tool_result.is_error, "messages[].role", content.file, reasoning.signature, tools.web_search]
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true}
  services:
    router_replay: {store_backend: memory}
  plugins:
    - type: router_replay
      configuration: {enabled: true}
`

// matrixBackend is a kind of provider, by what it demands.
type matrixBackend struct {
	model, title string
	family       agentmatrix.Family
	settings     string // of its entry in providers.models
	provider     string
	// paced says that it takes another effort in the middle of a conversation. Its
	// decision has the effort low, and it has a second one, on-<model>-harder.
	paced bool
}

// blind reports a provider whose model reads no pictures.
func (backend matrixBackend) blind() bool {
	chat, ok := backend.family.(agentmatrix.Chat)
	return ok && chat.Blind
}

var matrixBackends = []matrixBackend{
	{
		"claude", "Claude",
		agentmatrix.Claude{},
		"api_format: messages, prompt_cache: {automatic: true}, reasoning: {family: claude-effort-adaptive}, " +
			"capabilities: [chat, tools, reasoning, reasoning_continuity, mid_conversation_effort], sealed_reasoning: [chat, responses]", "anthropic", true,
	},
	{
		"gpt", "GPT (Responses)",
		agentmatrix.Responses{Pins: true},
		"api_format: responses, reasoning: {family: gpt-6-astra}, reasoning_efforts: [low, medium, high, xhigh, max], " +
			"capabilities: [chat, tools, reasoning, reasoning_continuity, additional_tools, mid_conversation_effort], sealed_reasoning: [messages, chat]", "openai", true,
	},
	{"gpt-chat", "GPT (Chat)", agentmatrix.OpenAIChat(), "api_format: openai", "openai", false},
	{"gemini", "Gemini", agentmatrix.Gemini(agentmatrix.SignedCall), "api_format: openai", "gemini", false},
	{"gemini-id", "Gemini behind a gateway", agentmatrix.Gemini(agentmatrix.SignedID), "api_format: openai", "openai-compatible", false},
	{"open", "Open model", agentmatrix.OpenModel(), "api_format: openai, capabilities: [chat, tools, reasoning], reasoning_efforts: [none, low, high, max], sealed_reasoning: [responses]", "deepseek", false},
	{"mistral", "Mistral", agentmatrix.Mistral(), "api_format: openai, system_messages: anywhere, reasoning_efforts: [low, medium, high]", "mistral", false},
}

// matrixSiblings are other models of two of the vendors. They only begin a
// session: a model cannot read the reasoning of a sibling either.
var matrixSiblings = []matrixBackend{
	{"other-claude", "another Claude", agentmatrix.Claude{Thinks: true}, strings.Replace(matrixBackends[0].settings, "claude-effort-adaptive", "claude-effort-always-on", 1), "anthropic", true},
	{"other-gpt", "another GPT", agentmatrix.Responses{Pins: true}, matrixBackends[1].settings, "openai", true},
}

func matrixDocument(address string) string {
	var models, keywords, decisions strings.Builder
	decide := func(name, model, effort string) {
		fmt.Fprintf(&keywords, "        - {name: on-%s, operator: OR, keywords: [%q], case_sensitive: true}\n", name, "ON "+name+":")
		fmt.Fprintf(&decisions, "      - {name: on-%s, priority: 200, rules: {operator: AND, conditions: [{type: keyword, name: on-%s}]}, modelRefs: [{model: %s%s}]}\n",
			name, name, model, effort)
	}
	for _, backend := range slices.Concat(matrixBackends, matrixSiblings) {
		// A model that says what it can has to say that it reads pictures.
		settings := backend.settings
		if !backend.blind() {
			settings = strings.Replace(settings, "[chat, tools,", "[chat, tools, vision,", 1)
		}
		fmt.Fprintf(&models, "    - {name: %s, %s, backend_refs: [{name: fake-%s, endpoint: %q, protocol: http, provider: %s}]}\n",
			backend.model, settings, backend.model, address, backend.provider)
		if !backend.paced {
			decide(backend.model, backend.model, "")
			continue
		}
		decide(backend.model, backend.model, ", use_reasoning: true, reasoning_effort: low")
		decide(backend.model+"-harder", backend.model, ", use_reasoning: true, reasoning_effort: high")
	}
	return strings.NewReplacer("MODELS\n", models.String(), "KEYWORDS\n", keywords.String(), "DECISIONS\n", decisions.String()).Replace(matrixConfig)
}

// matrixEvents are what happens in a session.
var matrixEvents = []matrixEvent{
	{name: "one instruction", run: func(t *testing.T, cell *matrixCell) { cell.loop(t, cell.backend, 1) }},
	{name: "parallel calls", run: func(t *testing.T, cell *matrixCell) { cell.loop(t, cell.backend, 2) }},
	{name: "follow-up", run: func(t *testing.T, cell *matrixCell) {
		cell.loop(t, cell.backend, 1)
		cell.loop(t, cell.backend, 1)
	}},
	{
		name: "instructions inside",
		fits: func(harness matrixHarness, _ matrixBackend) bool { return harness.reminds },
		between: func(cell *matrixCell) {
			cell.agent.history.remind(fmt.Sprintf("Instruction %d: commands that start with \"cat\" need no approval.", cell.replies))
		},
		run: func(t *testing.T, cell *matrixCell) { cell.loop(t, cell.backend, 1) },
	},
	{
		// Only Anthropic's API has a place for a new tool that leaves the prompt
		// before it as it was. Any other gets a longer list of tools.
		name: "a tool arrives",
		fits: func(harness matrixHarness, backend matrixBackend) bool {
			return harness.late.name != "" && backend.provider == "anthropic"
		},
		between: func(cell *matrixCell) {
			if cell.agent.shell != cell.agent.late {
				cell.agent.offer()
			}
		},
		run: func(t *testing.T, cell *matrixCell) {
			cell.loop(t, cell.backend, 1)
			cell.loop(t, cell.backend, 1) // which calls it
		},
	},
	{
		// On any other API a tool found stands in front of the conversation.
		name: "a search finds a tool",
		fits: func(harness matrixHarness, backend matrixBackend) bool {
			return harness.search.name != "" && (backend.model == "claude" || backend.model == "gpt")
		},
		between: func(cell *matrixCell) {
			if cell.agent.shell == cell.agent.search {
				cell.agent.find()
			}
		},
		run: func(t *testing.T, cell *matrixCell) {
			cell.agent.shell = cell.agent.search
			cell.loop(t, cell.backend, 1)
			cell.loop(t, cell.backend, 1) // which calls it
		},
	},
	{
		// The harness sends it again with every later request.
		name: "a tool brings a picture",
		between: func(cell *matrixCell) {
			if cell.replies == 2 {
				cell.agent.history.picture()
			}
		},
		run: func(t *testing.T, cell *matrixCell) {
			cell.loop(t, cell.backend, 1)
			cell.loop(t, cell.backend, 1)
		},
	},
	{
		name: "the effort changes",
		fits: func(_ matrixHarness, backend matrixBackend) bool { return backend.paced },
		run: func(t *testing.T, cell *matrixCell) {
			cell.loop(t, cell.backend, 1)
			cell.harder = true
			cell.loop(t, cell.backend, 1)
			cell.harder = false
			cell.loop(t, cell.backend, 1)
		},
	},
	{name: "another model takes over", handover: true, run: func(t *testing.T, cell *matrixCell) {
		cell.loop(t, cell.from, 1)
		cell.faults = nil // those of the other model have cells of their own
		cell.loop(t, cell.backend, 1)
	}},
}

type matrixEvent struct {
	name string
	// handover has the session begin on each other model in turn.
	handover bool
	// fits says which harnesses and providers have the event, nil for all.
	fits func(harness matrixHarness, backend matrixBackend) bool
	// between is what the harness does before a step of the loop, once the
	// results of the calls are in.
	between func(cell *matrixCell)
	run     func(t *testing.T, cell *matrixCell)
}

// matrixPlace is a cell's place in the matrix.
type matrixPlace struct {
	harness       matrixHarness
	event         matrixEvent
	backend, from matrixBackend
	stream        bool
}

// String is the cell's name, by which the known gaps point at it.
func (place matrixPlace) String() string {
	names := []string{place.harness.name, place.event.name, place.backend.model}
	if place.event.handover {
		names = append(names, "from "+place.from.model)
	}
	return strings.Join(append(names, map[bool]string{true: "streamed", false: "whole"}[place.stream]), "/")
}

func matrixPlaces() []matrixPlace {
	var places []matrixPlace
	for _, harness := range matrixHarnesses {
		for _, event := range matrixEvents {
			for _, backend := range matrixBackends {
				if event.fits != nil && !event.fits(harness, backend) {
					continue
				}
				for _, from := range slices.Concat(matrixBackends, matrixSiblings) {
					if event.handover != (from.model == backend.model) {
						places = append(places, matrixPlace{harness, event, backend, from, true}, matrixPlace{harness, event, backend, from, false})
					}
				}
			}
		}
	}
	return places
}

// matrixProviders serves every backend of the matrix.
func matrixProviders(t *testing.T) (*agentmatrix.Providers, *httptest.Server) {
	t.Helper()
	providers := &agentmatrix.Providers{Models: map[string]agentmatrix.Family{}}
	for _, backend := range slices.Concat(matrixBackends, matrixSiblings) {
		providers.Models[backend.model] = backend.family
	}
	server := httptest.NewServer(providers)
	t.Cleanup(server.Close)
	return providers, server
}

func newMatrixCell(t *testing.T, place matrixPlace, number int, recordings []harnessRecording, providers *agentmatrix.Providers) *matrixCell {
	t.Helper()
	cell := &matrixCell{
		matrixPlace: place, before: map[string]agentmatrix.Request{},
		agent: newMatrixAgent(t, place.harness, recordings, fmt.Sprintf("00000000-0000-4000-9000-%012x", number), place.stream),
	}
	cell.session, cell.mark = providers.Session(fmt.Sprintf("%d", number))
	return cell
}

// TestAgentMatrix runs sessions of the agent harnesses through the Router, on
// every kind of provider and through what happens in a session, and checks the
// matrix's rules at every step. What breaks one is a known gap (matrixGaps) or
// a failure.
func TestAgentMatrix(t *testing.T) {
	providers, server := matrixProviders(t)
	resetReasoningSigners(t)
	resetToolCallIDsForTesting()
	h := newServedModelHarness(t, func(string) string { return matrixDocument(strings.TrimPrefix(server.URL, "http://")) })
	recordings := loadHarnessRecordings(t)
	t.Run("cells", func(t *testing.T) {
		for number, place := range matrixPlaces() {
			t.Run(place.String(), func(t *testing.T) {
				t.Parallel()
				cell := newMatrixCell(t, place, number, recordings, providers)
				cell.session.Quiet() // so that somebody has to ask for what the person sees
				cell.exchange = func(t *testing.T, body []byte) servedCall {
					call := h.exchange(t, cell.agent.path, string(body), cell.agent.headers...)
					call.record, _ = h.router.findRouterReplayRecord(call.header.Get("x-vsr-replay-id"))
					return call
				}
				place.event.run(t, cell)
				checkMatrixGaps(t, cell)
			})
		}
	})
}

// TestAgentMatrixWithoutTheRouter runs the harnesses on the providers whose
// API they speak, with nothing in between. A rule broken here is a mistake of
// the matrix.
func TestAgentMatrixWithoutTheRouter(t *testing.T) {
	providers, server := matrixProviders(t)
	recordings := loadHarnessRecordings(t)
	speaks := map[string][]string{"Claude Code": {"claude"}, "Codex": {"gpt"}, "OpenCode": {"gpt-chat", "gemini-id", "gemini", "open"}}
	for number, place := range matrixPlaces() {
		if place.event.handover || !slices.Contains(speaks[place.harness.name], place.backend.model) ||
			place.event.name == "a tool brings a picture" && place.backend.blind() {
			continue
		}
		t.Run(place.String(), func(t *testing.T) {
			cell := newMatrixCell(t, place, number, recordings, providers)
			cell.direct = true
			cell.exchange = func(t *testing.T, body []byte) servedCall {
				body = bytes.Replace(body, []byte(`"vllm-sr/auto"`), []byte(`"`+place.backend.model+`"`), 1)
				request, err := http.NewRequest(http.MethodPost, server.URL+cell.agent.path, bytes.NewReader(body))
				require.NoError(t, err)
				for _, field := range cell.agent.headers {
					request.Header.Add(field.Name, field.Value)
				}
				response, err := http.DefaultClient.Do(request)
				require.NoError(t, err)
				defer response.Body.Close()
				answer, err := io.ReadAll(response.Body)
				require.NoError(t, err)
				return servedCall{status: response.StatusCode, header: routing.Header{}, body: answer}
			}
			place.event.run(t, cell)
			for _, fault := range cell.faults {
				t.Errorf("%s: %s", fault.rule, fault.says)
			}
		})
	}
}
