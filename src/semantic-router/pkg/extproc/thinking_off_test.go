package extproc

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// What Claude Code sends for a person who has turned thinking off, to a Claude that
// takes no effort and to one that does.
const (
	thinkingOff          = `"thinking":{"type":"disabled"}`
	thinkingOffAndEffort = thinkingOff + `,"output_config":{"effort":"high"}`
)

// thinksAll is what a client reads that wanted no thinking and gets some.
const thinksAll = `action=approximated;reason="no way is known to turn the model's thinking off";field="`

var tracedReasoning = regexp.MustCompile(`reasoning=\w+`)

// An effort beside thinking off is for all else that a Claude writes, so a Messages
// backend gets it. Any other gets the request for thinking off alone, in whatever way
// its API has for that, and what the Router says of it is the same too.
func TestAnEffortBesideThinkingOff(t *testing.T) {
	model := func(name, settings string, more ...func(string) string) []func(string) string {
		family := regexp.MustCompile(`(\{name: ` + name + `, api_format: \w+, )(reasoning: \{family: [^}]*\}, )?`)
		return append(more, func(cfg string) string { return family.ReplaceAllString(cfg, "${1}"+settings) })
	}
	behind := func(provider string) func(string) string {
		return func(cfg string) string {
			return strings.NewReplacer("provider: deepseek", "provider: "+provider, "provider: openai", "provider: "+provider).Replace(cfg)
		}
	}
	declared := replacing(t, "  - name: agent\n", "  - name: agent\n    candidate_requirements: {capabilities: declared}\n")
	for _, tc := range []struct {
		name, ref string
		edits     []func(string) string
		effort    string // that goes along
		decided   bool   // but for the policy always, which has the decision's reasoning
		thinks    bool   // all the same, and the client is told
	}{
		{"a Claude that thinks by its decision", "claude, use_reasoning: true, reasoning_effort: medium", nil, "high", true, false},
		{"a Claude that doesn't", "claude, use_reasoning: false", nil, "high", true, false},
		{"a Claude that always thinks", "always, use_reasoning: true, reasoning_effort: medium", nil, "high", true, true},
		{"a Claude that nothing is known of", "claude", model("claude", ""), "high", false, false},
		{"a Claude that takes medium at most", "claude", model("claude", "reasoning_efforts: [low, medium], "), "medium", false, false},
		{"a Claude that isn't said to reason", "claude", model("claude", "capabilities: [chat], ", declared), "high", false, false},
		{"a GPT", "gpt, use_reasoning: true", nil, "", false, false},
		{"a GPT that always thinks", "gpt, use_reasoning: true, reasoning_effort: medium", model("gpt", "reasoning: {family: gpt-6-astra}, reasoning_efforts: [low, medium, high, xhigh, max], "), "", false, true},
		{"an open model on the Responses API", "gpt, use_reasoning: true", model("gpt", "reasoning: {family: qwen3.8}, ", behind("vllm")), "", false, false},
		{"an open model", "open, use_reasoning: true", model("open", "reasoning: {family: qwen3.8}, ", behind("vllm")), "", false, false},
		{"an open model that isn't said to reason", "open, use_reasoning: true", model("open", "capabilities: [chat], reasoning: {family: qwen3.8}, ", behind("vllm"), declared), "", false, false},
		{"a model behind OpenRouter", "open, use_reasoning: true", model("open", "reasoning: {family: qwen3.8}, ", behind("openrouter")), "", false, false},
		{"DeepSeek", "open, use_reasoning: true", model("open", "reasoning: {family: deepseek-v3.2}, "), "", false, false},
		{"a model that takes the effort none", "open", model("open", "reasoning_efforts: [none, low, high], "), "", false, false},
		{"a model that has no such effort", "open", model("open", "reasoning_efforts: [low, medium, high], "), "", false, true},
	} {
		for _, policy := range []string{"always", "when_client_unset", "never"} {
			eachWay(t, tc.name+", "+policy, func(t *testing.T, stream bool) {
				v := newViewer(t, "{model: "+tc.ref+"}", append(slices.Clone(tc.edits), replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy),
					replacing(t, "router: {", "router: {headers: {debug: any}, "))...)
				v.headers = []routing.HeaderField{{Name: headers.VSRDebug, Value: "true"}}
				says := func(call servedCall) (reasoning, effort string) {
					record, found := v.h.router.findRouterReplayRecord(call.header.Get("x-vsr-replay-id"))
					require.True(t, found)
					return fmt.Sprintf("%s, recorded %q, warnings %q", tracedReasoning.FindString(call.header.Get("x-vsr-trace")), record.ReasoningMode, call.header.Get("x-vsr-warnings")),
						fmt.Sprintf("%s by the %s, %s", record.ReasoningEffort, record.ReasoningEffortSource, call.header.Get("x-vsr-selected-reasoning-effort"))
				}
				alone, _, call := v.ask(t, messagesAPI, thinkingOff, stream)
				reasoning, effort := says(call)
				want := string(alone.Body)
				if tc.effort != "" && (!tc.decided || policy != "always") {
					want, _ = sjson.Set(want, "output_config.effort", tc.effort)
					effort = tc.effort + " by the client, " + tc.effort
					if tc.effort != "high" && policy == "always" {
						effort = tc.effort + " by the route, " + tc.effort // which could have set one, and the model's list has changed the client's
					}
				}

				got, _, call := v.ask(t, messagesAPI, thinkingOffAndEffort, stream)
				require.JSONEq(t, want, string(got.Body))
				saysReasoning, saysEffort := says(call)
				require.Equal(t, reasoning, saysReasoning)
				require.Equal(t, effort, saysEffort)
				if gjson.GetBytes(got.Body, "thinking.type").Str == "adaptive" {
					require.Contains(t, reasoning, `reasoning=on, recorded "on"`)
				} else {
					require.Contains(t, reasoning, "reasoning=off, ")
					require.NotContains(t, reasoning, `recorded "on"`)
				}
				require.Equal(t, tc.thinks && (!tc.decided || policy != "always"), strings.Contains(call.header.Get("x-vsr-warnings"), thinksAll+`thinking.type"`))
				if tc.effort != "" {
					require.Empty(t, got.Refusals)
				}
			})
		}
	}
}

// A model asked for by its own name gets what the client wrote, and one that always
// thinks as much of it as it can do.
func TestAnEffortBesideThinkingOffToAModelByItsName(t *testing.T) {
	for model, thinking := range map[string]string{"claude": "disabled", "always": "adaptive"} {
		v := newViewer(t, "{model: gpt}")
		body := `{"model":"` + model + `","max_tokens":4096,` + thinkingOffAndEffort + `,"messages":[{"role":"user","content":"` + v.mark + ` Read the notes."}]}`
		call := v.h.exchange(t, "/v1/messages", body)
		require.Equal(t, http.StatusOK, call.status, string(call.body))
		got := v.session.Take()[0].Body
		require.JSONEq(t, `{"type":"`+thinking+`"}`, gjson.GetBytes(got, "thinking").Raw)
		require.JSONEq(t, `{"effort":"high"}`, gjson.GetBytes(got, "output_config").Raw)
	}
}

// So does one that takes the request because the first has too little room for it, and
// it is reported by what it gets.
func TestAModelWithMoreRoomGetsAnEffortBesideThinkingOff(t *testing.T) {
	long := fmt.Sprintf(`,"system":%q`, strings.Repeat("Read a file before you change it. ", 40))
	for first, takes := range map[string]struct{ model, thinking, effort string }{
		"gpt":    {"claude", `{"type":"disabled"}`, "high"},
		"claude": {"gpt", "", "none"},
	} {
		for _, policy := range []string{"when_client_unset", "never"} {
			eachWay(t, "after "+first+", "+policy, func(t *testing.T, stream bool) {
				v := newViewer(t, "{model: "+first+", use_reasoning: true}, {model: "+takes.model+", use_reasoning: true}", replacing(t, "{name: "+first+",", "{name: "+first+", context_window_size: 4200,"),
					replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy), replacing(t, "router: {", "router: {headers: {debug: any}, "))
				v.headers = []routing.HeaderField{{Name: headers.VSRDebug, Value: "true"}}
				got, _, call := v.ask(t, messagesAPI, thinkingOffAndEffort+long, stream)
				require.Equal(t, takes.model, got.Model)
				require.Equal(t, takes.thinking, gjson.GetBytes(got.Body, "thinking").Raw)
				require.Equal(t, takes.effort, gjson.GetBytes(got.Body, "output_config.effort").Str+gjson.GetBytes(got.Body, "reasoning.effort").Str)
				require.Equal(t, "reasoning=off", tracedReasoning.FindString(call.header.Get("x-vsr-trace")))
			})
		}
	}
}

// A Claude that always thinks refuses to be told not to. A client of any API that wants
// no thinking gets as little as there is, or the effort that it asks for itself.
func TestAClaudeThatAlwaysThinks(t *testing.T) {
	for _, tc := range []struct {
		client              llmprotocol.WireFormat
		asks, effort, field string
	}{
		{messagesAPI, thinkingOff, "low", "thinking.type"},
		{messagesAPI, thinkingOffAndEffort, "high", "thinking.type"},
		{responsesAPI, `"reasoning":{"effort":"none"}`, "low", "reasoning.effort"},
		{chatAPI, `"reasoning_effort":"none"`, "low", "reasoning_effort"},
	} {
		for _, policy := range []string{"when_client_unset", "never"} {
			eachWay(t, fmt.Sprintf("%s {%s}, %s", tc.client, tc.asks, policy), func(t *testing.T, stream bool) {
				v := newViewer(t, "{model: always, use_reasoning: true}", replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy))
				v.session.Strict()
				got, _, call := v.ask(t, tc.client, tc.asks, stream)
				require.Contains(t, []string{"adaptive", ""}, gjson.GetBytes(got.Body, "thinking.type").Str, "which are the same")
				require.Equal(t, tc.effort, gjson.GetBytes(got.Body, "output_config.effort").Str)
				require.Contains(t, call.header.Get("x-vsr-warnings"), thinksAll+tc.field+`"`)
			})
		}
	}
}

// A client can turn thinking off inside its conversation, as Codex does. It is told of a
// model that thinks all the same, whether that takes an effort there or not.
func TestThinkingTurnedOffInAConversation(t *testing.T) {
	const body = `{"model":"vllm-sr/auto","store":false,"input":[{"role":"user","content":"easy 1"},{"role":"assistant","content":"Done."},
		{"type":"configuration_update","reasoning":{"effort":"none"}},{"role":"user","content":"easy 2"}]}`
	const inPlace = "capabilities: [chat, reasoning, mid_conversation_effort], "
	for settings, thinks := range map[string]bool{
		"reasoning_efforts: [low, high], ": true, inPlace + "reasoning_efforts: [low, high], ": true,
		"reasoning_efforts: [none, high], ": false, inPlace + "reasoning_efforts: [none, high], ": false,
	} {
		response, ctx := sendThroughPlugins(t, effortRouter(t, "responses", settings), "/v1/responses", body)
		require.Equal(t, map[bool]string{true: "low", false: "none"}[thinks], regexp.MustCompile("low|none").FindString(spelledWire(forwardedJSON(t, response))), settings)
		require.Equal(t, thinks, hasDiagnosticField(ctx.ProtocolDiagnostics, "reasoning.effort"), settings)
	}
}

// Which efforts go with an off is each Claude's own: Opus 5 takes high at most, Sonnet 5
// any. Whether one always thinks is only known of a family. So where the configuration
// says nothing the refusal is Anthropic's, and the client reads it in Anthropic's words.
func TestAnthropicRefusesAnOffItself(t *testing.T) {
	for _, tc := range []struct{ model, asks, says string }{
		{"claude", strings.Replace(thinkingOffAndEffort, "high", "xhigh", 1), "output_config.effort 'xhigh' is not supported when thinking is disabled on this model"},
		{"always", thinkingOffAndEffort, `"thinking.type.disabled" is not supported for this model. Use "thinking.type.adaptive" and to minimize thinking, set "output_config.effort" to "low".`},
	} {
		v := newViewer(t, "{model: "+tc.model+"}", replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: never"), replacing(t, "reasoning: {family: claude-effort-always-on}, ", ""))
		v.session.Strict()
		call := v.h.exchange(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":4096,`+tc.asks+`,"messages":[{"role":"user","content":"`+v.mark+` Read the notes."}]}`)
		require.Equal(t, http.StatusBadRequest, call.status)
		require.Equal(t, tc.says, gjson.GetBytes(call.body, "error.message").Str)
		require.Len(t, v.session.Take(), 1)
	}
}

// Claude Code goes through a session that way, on every model that can turn its
// thinking off or has an effort for it.
func TestClaudeCodeWithItsThinkingOff(t *testing.T) {
	providers, server := matrixProviders(t)
	h := newServedModelHarness(t, func(string) string { return matrixDocument(strings.TrimPrefix(server.URL, "http://")) },
		replacing(t, "defaults: {model: claude}", "defaults: {model: claude, reasoning_effort_policy: never}"))
	recordings, sessions := loadHarnessRecordings(t), 0
	for _, backend := range matrixBackends {
		if slices.Contains([]string{"gpt-chat", "gemini", "gemini-id"}, backend.model) {
			continue // The configuration has no way for them.
		}
		backend.paced = false // since the effort is the client's
		eachWay(t, backend.title, func(t *testing.T, stream bool) {
			sessions++
			looked := 0
			look := func(cell *matrixCell) {
				looked++
				request := cell.before[backend.model]
				if backend.model == "claude" {
					require.JSONEq(t, `{`+thinkingOffAndEffort+`}`, fmt.Sprintf(`{"thinking":%s,"output_config":%s}`,
						gjson.GetBytes(request.Body, "thinking").Raw, gjson.GetBytes(request.Body, "output_config").Raw))
				} else {
					effort := gjson.GetBytes(request.Body, "reasoning.effort").Str + gjson.GetBytes(request.Body, "reasoning_effort").Str
					require.Equal(t, map[string]string{"gpt": "low", "open": "none", "mistral": "low"}[backend.model], effort)
				}
			}
			cell := newMatrixCell(t, matrixPlace{matrixHarnesses[0], matrixEvent{name: "thinking off", between: look}, backend, backend, stream}, sessions, recordings, providers)
			cell.agent.settings["thinking"], cell.agent.settings["output_config"] = []byte(`{"type":"disabled"}`), []byte(`{"effort":"high"}`)
			delete(cell.agent.settings, "context_management") // It is about thinking.
			cell.silent = true
			cell.exchange = func(t *testing.T, body []byte) servedCall {
				return h.send(t, cell.agent.path, string(body), cell.agent.headers...)
			}
			for range 2 {
				cell.loop(t, backend, 1)
				require.Empty(t, cell.faults)
				look(cell)
			}
			require.Equal(t, 6, looked)
		})
	}
}

// Its loop moves on from a Claude that takes the off to one that always thinks, and the
// next instruction goes back.
func TestALoopWithItsThinkingOffMovesOn(t *testing.T) {
	eachWay(t, "Claude Code", func(t *testing.T, stream bool) {
		providers, down := &agentmatrix.Providers{Models: map[string]agentmatrix.Family{"claude": agentmatrix.Claude{}, "other-claude": agentmatrix.Claude{Thinks: true}}}, false
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			body, _ := io.ReadAll(r.Body)
			if down && gjson.GetBytes(body, "model").Str == "claude" {
				w.WriteHeader(http.StatusServiceUnavailable)
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(body))
			providers.ServeHTTP(w, r)
		}))
		t.Cleanup(server.Close)
		resetReasoningSigners(t)
		resetHeldFailoversForTesting()
		t.Cleanup(resetHeldFailoversForTesting)
		h := newServedModelHarness(t, func(string) string { return matrixDocument(strings.TrimPrefix(server.URL, "http://")) },
			replacing(t, "defaults: {model: claude}", "defaults: {model: claude, reasoning_effort_policy: never}"),
			replacing(t, "  - name: agent\n", "  - name: agent\n    fallback: {enabled: true, max_attempts: 2}\n"),
			replacing(t, "modelRefs: [{model: claude, use_reasoning: true, reasoning_effort: low}]", "modelRefs: [{model: claude, use_reasoning: true, reasoning_effort: low}, {model: other-claude, use_reasoning: true, reasoning_effort: low}]"))
		backend := matrixBackends[0]
		backend.paced = false
		cell := newMatrixCell(t, matrixPlace{matrixHarnesses[0], matrixEvent{}, backend, backend, stream}, 1, loadHarnessRecordings(t), providers)
		cell.session.Strict()
		cell.agent.settings["thinking"], cell.agent.settings["output_config"] = []byte(`{"type":"disabled"}`), []byte(`{"effort":"high"}`)
		delete(cell.agent.settings, "context_management")
		cell.exchange = func(t *testing.T, body []byte) servedCall {
			return h.send(t, cell.agent.path, string(body), cell.agent.headers...)
		}
		got := func(model, thinking string) {
			t.Helper()
			require.Empty(t, cell.faults)
			body := cell.before[model].Body
			require.Equal(t, thinking+" high", gjson.GetBytes(body, "thinking.type").Str+" "+gjson.GetBytes(body, "output_config.effort").Str)
			delete(cell.before, model) // to see the next one
		}
		cell.model, cell.decision, cell.thought = "claude", "claude", map[string]int{}
		cell.words = cell.mark + " ON claude: read the notes."
		cell.agent.history.instruct(cell.words)
		cell.silent = true
		cell.step(t, cell.does(1), false)
		got("claude", "disabled")
		down, cell.model, cell.silent = true, "other-claude", false
		cell.answer(t, cell.does(1))
		got("other-claude", "adaptive")
		down = false
		cell.answer(t, cell.does(0)) // The loop stays where it went.
		got("other-claude", "adaptive")
		cell.silent = true
		cell.loop(t, backend, 1)
		got("claude", "disabled")
	})
}
