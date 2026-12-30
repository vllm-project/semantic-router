package extproc

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

const viewConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: claude, reasoning_effort_policy: always}
  models:
    - {name: claude, api_format: messages, reasoning: {family: claude-effort-adaptive}, backend_refs: [{name: fake-claude, endpoint: BACKEND, protocol: http, provider: anthropic}]}
    - {name: other, api_format: messages, reasoning: {family: claude-effort-adaptive}, backend_refs: [{name: fake-other, endpoint: BACKEND, protocol: http, provider: anthropic}]}
    - {name: plain, api_format: messages, backend_refs: [{name: fake-plain, endpoint: BACKEND, protocol: http, provider: anthropic}]}
    - {name: always, api_format: messages, reasoning: {family: claude-effort-always-on}, backend_refs: [{name: fake-always, endpoint: BACKEND, protocol: http, provider: anthropic}]}
    - {name: gpt, api_format: responses, reasoning: {family: gpt-5.6}, backend_refs: [{name: fake-gpt, endpoint: BACKEND, protocol: http, provider: openai}]}
    - {name: open, api_format: openai, backend_refs: [{name: fake-open, endpoint: BACKEND, protocol: http, provider: deepseek}]}
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: agent, default: true}
recipes:
  - name: agent
    fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [504]}
    decisions:
      - {name: default, priority: 1, rules: {operator: AND, conditions: []}, modelRefs: [MODELS]}
global:
  router: {allow_lossy_translation: [reasoning.signature]}
  services:
    router_replay: {store_backend: memory}
  plugins:
    - {type: router_replay, configuration: {enabled: true}}
`

// thought is what every model of a viewer thinks.
const thought = "The notes come first."

// viewer is a client that asks one question of a model and reads what it is shown
// of its thinking. The models are those of the agent matrix, which show nothing
// unless they are asked in the words of their API.
type viewer struct {
	h       *servedModelHarness
	session *agentmatrix.Session
	mark    string
	headers []routing.HeaderField // of its requests
	// answers comes before the models, and reports whether it answered.
	answers func(w http.ResponseWriter, model string, body []byte) bool
}

// newViewer serves viewConfig with models as its decision's modelRefs.
func newViewer(t *testing.T, models string, edits ...func(string) string) *viewer {
	t.Helper()
	providers := &agentmatrix.Providers{Models: map[string]agentmatrix.Family{
		"claude": agentmatrix.Claude{}, "other": agentmatrix.Claude{}, "plain": agentmatrix.Claude{}, "always": agentmatrix.Claude{Thinks: true}, "gpt": agentmatrix.Responses{}, "open": agentmatrix.OpenModel(),
	}}
	v := &viewer{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		if v.answers == nil || !v.answers(w, gjson.GetBytes(body, "model").Str, body) {
			r.Body = io.NopCloser(strings.NewReader(string(body)))
			providers.ServeHTTP(w, r)
		}
	}))
	t.Cleanup(server.Close)
	t.Cleanup(reasoningDisplayRefusals.Clear) // the next test's backend may listen on the same port
	document := strings.NewReplacer("BACKEND", strings.TrimPrefix(server.URL, "http://"), "MODELS", models).Replace(viewConfig)
	v.h = newServedModelHarness(t, append([]func(string) string{func(string) string { return document }}, edits...)...)
	v.session, v.mark = providers.Session("1")
	v.session.Quiet()
	return v
}

// behindEnvoy has Envoy send the calls instead of the Router.
func (v *viewer) behindEnvoy() *viewer {
	v.h.engine = routing.NewEngine(v.h.router, routing.DefaultOptions)
	return v
}

// ask sends the question with asks, the members in which the client says what it
// wants to see, and returns what the model got and what the client reads.
func (v *viewer) ask(t *testing.T, client llmprotocol.WireFormat, asks string, stream bool) (agentmatrix.Request, *agentmatrix.Reply, servedCall) {
	t.Helper()
	path, question, read := "/v1/chat/completions", `"messages":[{"role":"user","content":%q}]`, agentmatrix.ReadChat
	switch client {
	case llmprotocol.AnthropicMessagesV1:
		path, question, read = "/v1/messages", `"max_tokens":4096,`+question, agentmatrix.ReadMessages
	case llmprotocol.OpenAIResponsesV1:
		path, question, read = "/v1/responses", `"input":%q`, agentmatrix.ReadResponses
	default:
		if stream {
			question = `"stream_options":{"include_usage":true},` + question
		}
	}
	if asks != "" {
		asks += ","
	}
	v.session.Script(agentmatrix.Step{Thinking: thought, Text: "Done."})
	call := v.h.exchange(t, path, fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,%s`+question+`}`, stream, asks, v.mark+" Read the notes."), v.headers...)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	requests := v.session.Take()
	require.Len(t, requests, 1)
	reply := read(call.body, stream)
	require.Empty(t, reply.Faults)
	require.Equal(t, "Done.", reply.Text)
	return requests[0], reply, call
}

// eachWay runs a test for a streamed reply and for a whole one.
func eachWay(t *testing.T, name string, run func(t *testing.T, stream bool)) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("%s, streamed %t", name, stream), func(t *testing.T) { run(t, stream) })
	}
}

const (
	messagesAPI  = llmprotocol.AnthropicMessagesV1
	responsesAPI = llmprotocol.OpenAIResponsesV1
	chatAPI      = llmprotocol.OpenAIChatV1

	adaptive           = `{"type":"adaptive"}`
	adaptiveSummarized = `{"type":"adaptive","display":"summarized"}`
)

// thinking says in the words of the Messages API what the client wants to see.
func thinking(display string) string {
	return fmt.Sprintf(`"thinking":{"type":"adaptive","display":%q}`, display)
}

// summary says it in the words of the Responses API.
func summary(value string) string { return fmt.Sprintf(`"reasoning":{"summary":%q}`, value) }

// Whichever API a client speaks, the backend is asked in the words of its own, and
// the client sees the thinking where it looks for it. Nobody is asked for what the
// client doesn't want, and there is nothing to warn of.
func TestAClientSeesTheThinkingItAsksFor(t *testing.T) {
	for _, tc := range []struct {
		name        string
		client      llmprotocol.WireFormat
		asks, model string
		sent        string // the summary asked of a GPT, or a Claude's thinking
		seen        bool
	}{
		{"Claude Code on a GPT", messagesAPI, thinking("updates"), "gpt", "auto", true},
		{"a Messages client on a GPT", messagesAPI, thinking("summarized"), "gpt", "auto", true},
		{"a Messages client that wants no thinking", messagesAPI, thinking("omitted"), "gpt", "", false},
		{"a Messages client that says nothing of it", messagesAPI, `"thinking":` + adaptive, "gpt", "", false},
		{"a Messages client on a model that shows all", messagesAPI, thinking("updates"), "open", "", true},
		{"Codex on a Claude", responsesAPI, summary("auto"), "claude", adaptiveSummarized, true},
		{"a short summary", responsesAPI, summary("concise"), "claude", adaptiveSummarized, true},
		{"a long summary", responsesAPI, summary("detailed"), "claude", adaptiveSummarized, true},
		{"a Responses client that wants no summary", responsesAPI, `"reasoning":{"effort":"high"}`, "claude", adaptive, false},
		{"a Chat client on a GPT", chatAPI, `"reasoning_display":"summarized"`, "gpt", "auto", true},
		{"a Chat client that wants no thinking", chatAPI, `"reasoning_display":"omitted"`, "gpt", "", false},
		{"a Chat client on a Claude", chatAPI, `"reasoning_display":"summarized"`, "claude", adaptiveSummarized, true},
		{"in the API's own words, a GPT", responsesAPI, summary("concise"), "gpt", "concise", true},
		{"in the API's own words, a Claude", messagesAPI, thinking("summarized"), "claude", adaptiveSummarized, true},
	} {
		eachWay(t, tc.name, func(t *testing.T, stream bool) {
			got, reply, call := newViewer(t, "{model: "+tc.model+", use_reasoning: true}").ask(t, tc.client, tc.asks, stream)
			sent := gjson.GetBytes(got.Body, "reasoning.summary").Str
			if tc.model == "claude" {
				sent = gjson.GetBytes(got.Body, "thinking").Raw
			}
			require.Equal(t, tc.sent, sent)
			require.Empty(t, got.Refusals)
			require.Equal(t, map[bool]string{true: thought}[tc.seen], reply.Seen)
			require.NotRegexp(t, `reasoning\.summary|display`, call.header.Get("x-vsr-warnings"))
		})
	}
}

// Raw thinking is no summary: what a model shows of itself without being asked
// stays the content of a reasoning item, which Codex hides unless its user wants it.
func TestThinkingNobodyAskedForIsNoSummary(t *testing.T) {
	eachWay(t, "a Chat backend", func(t *testing.T, stream bool) {
		_, reply, _ := newViewer(t, "{model: open}").ask(t, responsesAPI, summary("auto"), stream)
		require.Equal(t, thought, reply.Thinking)
		require.Empty(t, reply.Seen)
	})
	t.Run("a Messages backend", func(t *testing.T) {
		agent := newLoopAgent(t, responsesAPI, withLoopModels("claude-a")) // which shows it always, as a Claude 4.6 does
		reply := agent.instruct(t, "WORK through the files")
		require.Equal(t, "Reading on.", gjson.GetBytes(reply.body, "output.0.content.0.text").Str, string(reply.body))
		require.Equal(t, "[]", gjson.GetBytes(reply.body, "output.0.summary").Raw)
	})
}

// A summary is asked of a model that thinks and keeps it to itself. For any other the
// request stays as it was: above all, no thinking is turned on for it.
func TestOnlyAModelThatThinksIsAskedForASummary(t *testing.T) {
	never := replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: never")
	kept := replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: when_client_unset")
	family := func(name string) func(string) string {
		return replacing(t, "family: claude-effort-adaptive", "family: "+name)
	}
	for _, tc := range []struct {
		name        string
		client      llmprotocol.WireFormat
		asks, model string
		edits       []func(string) string
		member, got string
	}{
		{"a decision that turns a Claude's thinking off", responsesAPI, summary("auto"), "claude, use_reasoning: false", nil, "thinking", `{"type":"disabled"}`},
		{"a decision that turns a GPT's off", messagesAPI, thinking("updates"), "gpt, use_reasoning: false", nil, "reasoning", `{"effort":"none"}`},
		{"a client that turns it off", responsesAPI, `"reasoning":{"effort":"none","summary":"auto"}`, "claude, use_reasoning: true", []func(string) string{kept}, "thinking", `{"type":"disabled"}`},
		{"a client's own effort", responsesAPI, `"reasoning":{"effort":"low","summary":"auto"}`, "claude, use_reasoning: true", []func(string) string{kept}, "thinking", adaptiveSummarized},
		{"a client's own reasoning", responsesAPI, summary("auto"), "claude", []func(string) string{never}, "thinking", adaptiveSummarized},
		{"and a Claude that thinks when told to", responsesAPI, summary("auto"), "claude", []func(string) string{never, family("claude-effort-opt-in")}, "thinking", ``},
		{"which a decision tells", responsesAPI, summary("auto"), "claude, use_reasoning: true", []func(string) string{family("claude-effort-opt-in")}, "thinking", adaptiveSummarized},
		{"a model that shows its thinking on the Messages API", responsesAPI, summary("auto"), "claude, use_reasoning: true", []func(string) string{family("kimi-k3")}, "thinking", adaptive},
		{"a Claude nothing is known of", responsesAPI, summary("auto"), "claude", []func(string) string{replacing(t, "reasoning: {family: claude-effort-adaptive}, ", "")}, "thinking", ``},
		{"a GPT nothing is known of", messagesAPI, thinking("updates"), "gpt", []func(string) string{replacing(t, "reasoning: {family: gpt-5.6}, ", "")}, "reasoning", ``},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, _, call := newViewer(t, "{model: "+tc.model+"}", tc.edits...).ask(t, tc.client, tc.asks, false)
			require.Equal(t, tc.got, gjson.GetBytes(got.Body, tc.member).Raw)
			require.NotRegexp(t, `reasoning\.summary|display`, call.header.Get("x-vsr-warnings"))
		})
	}
}

// Each candidate is asked in the words of its own API for what the client asked, also
// when the one before had its thinking off.
func TestAFallbackIsAskedAnew(t *testing.T) {
	for _, tc := range []struct {
		name   string
		client llmprotocol.WireFormat
		asks   string
		models []string
		member string
		sent   string
	}{
		{"Claude Code goes on with a GPT", messagesAPI, thinking("updates"), []string{"claude, use_reasoning: true", "gpt, use_reasoning: true"}, "reasoning.summary", "auto"},
		{"a Claude that thinks, after one that doesn't", messagesAPI, thinking("summarized"), []string{"claude, use_reasoning: false", "other, use_reasoning: true"}, "thinking.display", "summarized"},
		{"Codex goes on with a Claude", responsesAPI, summary("detailed"), []string{"gpt, use_reasoning: true", "claude, use_reasoning: true"}, "thinking.display", "summarized"},
	} {
		for _, gateway := range []string{"standalone", "behind Envoy"} {
			eachWay(t, tc.name+", "+gateway, func(t *testing.T, stream bool) {
				v := newViewer(t, "{model: "+strings.Join(tc.models, "}, {model: ")+"}")
				if gateway == "behind Envoy" {
					v.behindEnvoy()
				}
				v.answers = func(w http.ResponseWriter, model string, _ []byte) bool {
					if !strings.HasPrefix(tc.models[0], model) {
						return false
					}
					http.Error(w, "The model is not available at the moment.", http.StatusGatewayTimeout)
					return true
				}
				got, reply, _ := v.ask(t, tc.client, tc.asks, stream)
				require.Equal(t, tc.sent, gjson.GetBytes(got.Body, tc.member).Str)
				require.Empty(t, got.Refusals)
				require.Equal(t, thought, reply.Seen)
			})
		}
	}
}

// So is the model that takes a request in place of one with too little room for it, and
// the one after that.
func TestAModelWithMoreRoomIsAskedAnew(t *testing.T) {
	long := fmt.Sprintf("%q", strings.Repeat("Read a file before you change it. ", 40))
	for _, tc := range []struct {
		name, failed, answers string
		client                llmprotocol.WireFormat
		asks                  string
	}{
		{"Codex", "", "claude", responsesAPI, summary("auto") + `,"max_output_tokens":4096,"instructions":` + long},
		{"a Messages client", "", "claude", messagesAPI, thinking("summarized") + `,"system":` + long},
		{"a Messages client, once more", "claude", "other", messagesAPI, thinking("summarized") + `,"system":` + long},
	} {
		eachWay(t, tc.name, func(t *testing.T, stream bool) {
			v := newViewer(t, "{model: gpt, use_reasoning: true}, {model: claude, use_reasoning: true}, {model: other, use_reasoning: true}",
				replacing(t, "{name: gpt,", "{name: gpt, context_window_size: 4200,"))
			v.down(tc.failed)
			got, reply, _ := v.ask(t, tc.client, tc.asks, stream)
			require.Equal(t, tc.answers, got.Model)
			require.Equal(t, "summarized", gjson.GetBytes(got.Body, "thinking.display").Str)
			require.Equal(t, thought, reply.Seen)
		})
	}
}

// Nobody sees what a shadow thinks.
func TestAShadowIsAskedForNoSummary(t *testing.T) {
	router := newViewer(t, "{model: gpt}").h.router
	for _, asked := range []llmprotocol.Request{{ReasoningDisplay: "updates"}, {ReasoningSummary: "auto"}} {
		for model, target := range map[string]llmprotocol.WireFormat{"gpt": responsesAPI, "claude": messagesAPI} {
			for _, shadows := range [][]*shadowTarget{nil, {{logicalModel: model}}} {
				sent, err := router.projectRequestForBackend(&RequestContext{}, asked, model, target, shadows...)
				require.NoError(t, err)
				require.Equal(t, shadows == nil, sent.ReasoningDisplay+sent.ReasoningSummary != "", "%+v on %s", asked, model)
			}
		}
	}
}

// How APIs refuse to give a summary.
var summaryRefusals = map[string]struct {
	model, says string
	status      int
}{
	"OpenAI, an organization it hasn't verified": {
		"gpt", `{"error":{"message":"Your organization must be verified to generate reasoning summaries. Please go to: https://platform.openai.com/settings/organization/general and click on Verify Organization.",` +
			`"type":"invalid_request_error","param":"reasoning.summary","code":"unsupported_value"}}`, http.StatusBadRequest,
	},
	"an API that doesn't know the member": {"gpt", `{"detail":[{"type":"extra_forbidden","loc":["body","reasoning","summary"],"msg":"Extra inputs are not permitted"}]}`, http.StatusUnprocessableEntity},
	"an older Messages API":               {"claude", `{"type":"error","error":{"type":"invalid_request_error","message":"thinking.adaptive.display: Extra inputs are not permitted"}}`, http.StatusBadRequest},
}

// refuses has the models refuse a request that asks for a summary, and returns how
// many they refused. The open model isn't there.
func (v *viewer) refuses(status int, says string) *int {
	refused := new(int)
	v.answers = func(w http.ResponseWriter, model string, body []byte) bool {
		if model == "open" {
			http.Error(w, "The model is not available at the moment.", http.StatusGatewayTimeout)
			return true
		}
		if !gjson.GetBytes(body, "reasoning.summary").Exists() && !gjson.GetBytes(body, "thinking.display").Exists() {
			return false
		}
		*refused++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, says)
		return true
	}
	return refused
}

// wishes are clients that want to see the thinking, and what a loss of it is called
// in their API.
var wishes = []struct {
	client      llmprotocol.WireFormat
	asks, field string
}{
	{messagesAPI, thinking("updates"), "thinking.display"},
	{responsesAPI, summary("auto"), "reasoning.summary"},
	{chatAPI, `"reasoning_display":"summarized"`, "reasoning_display"},
}

// A backend that gives no summary answers all the same: it gets the request again at
// once without that, as a fallback too, and no request asks it from then on. The
// client is told what it doesn't see.
func TestARefusedSummaryEndsNothing(t *testing.T) {
	for name, refusal := range summaryRefusals {
		for _, wish := range wishes {
			if refusal.model == "gpt" && wish.client == responsesAPI || refusal.model == "claude" && wish.client == messagesAPI {
				continue // in the API's own words, so the refusal is the client's
			}
			for _, failed := range []string{"", "{model: open}, "} {
				t.Run(fmt.Sprintf("%s, %s, after %q", name, wish.field, failed), func(t *testing.T) {
					v := newViewer(t, failed+"{model: "+refusal.model+", use_reasoning: true}")
					refused := v.refuses(refusal.status, refusal.says)
					for range 2 {
						_, reply, call := v.ask(t, wish.client, wish.asks, false)
						require.Empty(t, reply.Seen)
						require.Equal(t, 1, *refused)
						require.Equal(t, 1, strings.Count(call.header.Get("x-vsr-warnings"),
							`action=dropped;reason="the backend refuses to give a summary of its reasoning";field="`+wish.field+`"`), call.header.Get("x-vsr-warnings"))
					}
				})
			}
		}
	}
}

// Behind Envoy the client has the refusal before the Router can read it, and a
// candidate's call is spent. The next request asks for nothing.
func TestARefusedSummaryBehindEnvoy(t *testing.T) {
	for name, refusal := range summaryRefusals {
		for _, failed := range []string{"", "{model: open}, "} {
			t.Run(fmt.Sprintf("%s, after %q", name, failed), func(t *testing.T) {
				v := newViewer(t, failed+"{model: "+refusal.model+", use_reasoning: true}").behindEnvoy()
				refused := v.refuses(refusal.status, refusal.says)
				first := v.h.exchange(t, "/v1/chat/completions", chatBody(v.mark+" Read the notes.", `,"reasoning_display":"summarized"`))
				require.NotEqual(t, http.StatusOK, first.status)
				_, reply, _ := v.ask(t, chatAPI, `"reasoning_display":"summarized"`, false)
				require.Empty(t, reply.Seen)
				require.Equal(t, 1, *refused)
			})
		}
	}
}

// The refusal of what a client asks in the API's own words is the client's to read. It
// says nothing of the others, nor theirs of it.
func TestARefusedSummaryOfTheClientsIsItsOwn(t *testing.T) {
	refusal := summaryRefusals["OpenAI, an organization it hasn't verified"]
	v := newViewer(t, "{model: gpt, use_reasoning: true}")
	refused := v.refuses(refusal.status, refusal.says)
	own := func() {
		call := v.h.exchange(t, "/v1/responses", `{"model":"vllm-sr/auto","input":"`+v.mark+` Read the notes.",`+summary("auto")+`}`)
		require.Equal(t, http.StatusBadRequest, call.status)
		require.Contains(t, string(call.body), "must be verified")
	}
	own()
	v.ask(t, messagesAPI, thinking("updates"), false)
	require.Equal(t, 2, *refused, "a client of another API is still asked for")
	own()
	v.ask(t, messagesAPI, thinking("updates"), false)
	require.Equal(t, 3, *refused, "its own words go on as they are")
}

// A backend that refuses the request without the summary too ends it there.
func TestASummaryIsRefusedOnce(t *testing.T) {
	refusal := summaryRefusals["OpenAI, an organization it hasn't verified"]
	v, calls := newViewer(t, "{model: gpt, use_reasoning: true}"), 0
	v.answers = func(w http.ResponseWriter, _ string, _ []byte) bool {
		calls++
		http.Error(w, refusal.says, refusal.status)
		return true
	}
	call := v.h.exchange(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":4096,"messages":[{"role":"user","content":"Read the notes."}],`+thinking("updates")+`}`)
	require.Equal(t, http.StatusBadRequest, call.status)
	require.Equal(t, 2, calls)
}

// Another refusal is the client's, and the backend is asked again.
func TestAnotherRefusalLeavesTheSummary(t *testing.T) {
	v := newViewer(t, "{model: gpt, use_reasoning: true}")
	refused := v.refuses(http.StatusBadRequest, `{"error":{"message":"Invalid schema for function 'write_summary'.","type":"invalid_request_error","param":"tools[0].parameters"}}`)
	call := v.h.exchange(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":4096,"messages":[{"role":"user","content":"`+v.mark+` Read the notes."}],`+thinking("updates")+`}`)
	require.Equal(t, http.StatusBadRequest, call.status)
	require.Equal(t, 1, *refused)
	v.answers = nil
	_, reply, _ := v.ask(t, messagesAPI, thinking("updates"), false)
	require.Equal(t, thought, reply.Seen)
}
