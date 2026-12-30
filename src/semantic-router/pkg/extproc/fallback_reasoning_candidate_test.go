package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"testing"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// thinkingFamily switches thinking on and off and defaults to on, like the
// built-in catalog's Qwen3.8 and GLM families.
var thinkingFamily = config.ReasoningFamilyConfig{
	Type:                config.ReasoningFamilyTypeReasoningEffort,
	Parameter:           "reasoning_effort",
	ActivationParameter: "enable_thinking",
	Levels:              []string{"low", "medium", "high"},
	Default:             "high",
	Modes:               []string{"enabled", "disabled"},
	DefaultMode:         "enabled",
}

// withThinkingCandidate makes candidate the decision's second model with
// reasoning on at effort, and takes the primary's fallback snapshot the way
// the body phase takes it before the first call.
func withThinkingCandidate(t *testing.T, router *OpenAIRouter, ctx *RequestContext, candidate, effort string) {
	t.Helper()
	cfg := router.Config
	cfg.ReasoningFamilies = map[string]config.ReasoningFamilyConfig{"thinking": thinkingFamily}
	params := cfg.ModelConfig[candidate]
	params.ReasoningFamily = "thinking"
	cfg.ModelConfig[candidate] = params
	if candidate == "model-fallback-1" {
		cfg.ProviderProfiles["prof-vllm"] = config.ProviderProfile{Type: "vllm", BaseURL: "http://127.0.0.1:8002"}
		cfg.VLLMEndpoints[1].ProviderProfileName = "prof-vllm"
	}
	on := true
	ctx.VSREligibleModelRefs = []config.ModelRef{
		{Model: "model-primary"},
		{Model: candidate, ModelReasoningControl: config.ModelReasoningControl{UseReasoning: &on, ReasoningEffort: effort}},
	}
	ctx.VSRSelectedDecision = &config.Decision{Name: ctx.VSRSelectedDecisionName, ModelRefs: ctx.VSREligibleModelRefs}
	snapshot, err := cloneSemanticRequestForReplay(ctx.SemanticRequest)
	require.NoError(t, err)
	ctx.FallbackRequest = snapshot
}

func streamRequested(ctx *RequestContext) {
	ctx.ExpectStreamingResponse = true
	ctx.SemanticRequest.Stream = true
}

func messagesClient(ctx *RequestContext) {
	ctx.SourceFormat = llmprotocol.AnthropicMessagesV1
	ctx.SemanticRequest.Trusted.SourceFormat = llmprotocol.AnthropicMessagesV1
}

func thinkingKwargs(t *testing.T, body []byte) map[string]interface{} {
	t.Helper()
	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(body, &request))
	kwargs, ok := request["chat_template_kwargs"].(map[string]interface{})
	require.True(t, ok, "no chat_template_kwargs in %s", body)
	return kwargs
}

// A second model with reasoning on answers after the primary's 503 in the
// native gateway, whether the client streams or not and whichever protocol it
// speaks: the candidate's call carries its backend's own reasoning control.
func TestNativeFallbackSendsACandidateWithReasoningOn(t *testing.T) {
	for _, client := range []string{"chat", "messages"} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%v", client, stream), func(t *testing.T) {
				session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
				ctx := session.ctx
				if client == "messages" {
					messagesClient(ctx)
				}
				if stream {
					streamRequested(ctx)
				}
				withThinkingCandidate(t, session.router, ctx, "model-fallback-1", "medium")

				step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
				require.NoError(t, err)
				require.NotNil(t, step.Call, "the candidate with reasoning on was skipped")
				require.Equal(t, "model-fallback-1", step.Call.Route)
				kwargs := thinkingKwargs(t, step.Call.Request.Body)
				require.Equal(t, true, kwargs["enable_thinking"])
				require.Equal(t, "medium", kwargs["reasoning_effort"])
				require.Equal(t, stream, strings.Contains(string(step.Call.Request.Body), `"stream":true`))

				session.fallback.beginResponse(http.StatusOK)
				session.router.finishNativeFallbackResponse(session.ctx, "")
				require.Equal(t, "model-fallback-1", ctx.VSRSelectedModel)
				require.Equal(t, "succeeded", ctx.FallbackRecord.FinalStatus)
				require.Len(t, ctx.FallbackRecord.Attempts, 2)
			})
		}
	}
}

// The response-phase fallback behind Envoy answers with the same candidate,
// buffered or re-encoded as the client's stream.
func TestResponsePhaseFallbackSendsACandidateWithReasoningOn(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%v", stream), func(t *testing.T) {
			router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
			ctx.UpstreamStatusCode = http.StatusServiceUnavailable
			if stream {
				streamRequested(ctx)
			}
			withThinkingCandidate(t, router, ctx, "model-fallback-1", "medium")

			var sent []byte
			router.fallbackCaller = func(_ context.Context, model string, body []byte, _ map[string]string) ([]byte, int, error) {
				require.Equal(t, "model-fallback-1", model)
				sent = append([]byte(nil), body...)
				return []byte(`{"id":"chatcmpl-thinking","object":"chat.completion","created":1700000000,` +
					`"model":"model-fallback-1","choices":[{"index":0,"message":{"role":"assistant",` +
					`"content":"from the second model"},"finish_reason":"stop"}]}`), http.StatusOK, nil
			}

			resp := router.handleUpstreamTransportError([]byte("upstream 503"), ctx)
			require.NotNil(t, sent, "the candidate with reasoning on was never called")
			kwargs := thinkingKwargs(t, sent)
			require.Equal(t, true, kwargs["enable_thinking"])
			require.Equal(t, "medium", kwargs["reasoning_effort"])
			immediate := resp.GetImmediateResponse()
			require.NotNil(t, immediate)
			require.Equal(t, typev3.StatusCode_OK, immediate.GetStatus().GetCode())
			require.Contains(t, string(immediate.GetBody()), "from the second model")
			require.NoError(t, protocolcodec.NewBuiltinEngine().ValidateEncodedResponse(immediate.GetBody(), stream))
			require.Equal(t, "succeeded", ctx.FallbackRecord.FinalStatus)
		})
	}
}

// A Messages backend is the one wire with a reasoning mode: the candidate
// still gets its thinking, adaptive where it has no budget, as the primary.
func TestFallbackCandidateOnMessagesKeepsItsThinking(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-2")
	withThinkingCandidate(t, session.router, session.ctx, "model-fallback-2", "medium")

	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Equal(t, "model-fallback-2", step.Call.Route)
	var request map[string]interface{}
	require.NoError(t, json.Unmarshal(step.Call.Request.Body, &request))
	thinking, ok := request["thinking"].(map[string]interface{})
	require.True(t, ok, "no thinking in %s", step.Call.Request.Body)
	require.Equal(t, "adaptive", thinking["type"])
}

// down has these models answer nothing.
func (v *viewer) down(models ...string) {
	v.fails(http.StatusGatewayTimeout, "The model is not available at the moment.", models...)
}

// tooLong has these models refuse every request for its length, in the words of OpenAI
// and of Anthropic.
func (v *viewer) tooLong(models ...string) {
	v.fails(http.StatusBadRequest, `{"type":"error","error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"prompt is too long: 250000 tokens > 200000 maximum"}}`, models...)
}

func (v *viewer) fails(status int, says string, models ...string) {
	v.answers = func(w http.ResponseWriter, model string, _ []byte) bool {
		if !slices.Contains(models, model) {
			return false
		}
		http.Error(w, says, status)
		return true
	}
}

// says is what the Router reports of the reasoning that a model was asked for.
func (v *viewer) says(t *testing.T, call servedCall) string {
	t.Helper()
	record, found := v.h.router.findRouterReplayRecord(call.header.Get("x-vsr-replay-id"))
	require.True(t, found)
	return fmt.Sprintf("effort %q, trace %q, recorded %q %q by %q, warnings %q", call.header.Get("x-vsr-selected-reasoning-effort"), regexp.MustCompile(`reasoning=[^,]*`).FindString(call.header.Get("x-vsr-trace")),
		record.ReasoningMode, record.ReasoningEffort, record.ReasoningEffortSource, regexp.MustCompile(`fallback;[^,]*(, )?`).ReplaceAllString(call.header.Get("x-vsr-warnings"), ""))
}

// asIfWhole is what a model was asked, without the stream that a model that takes over or
// is tried again is asked for where its client wants a whole answer.
func asIfWhole(t *testing.T, body []byte) string {
	t.Helper()
	for _, member := range []string{"stream", "stream_options"} {
		var err error
		body, err = sjson.DeleteBytes(body, member)
		require.NoError(t, err)
	}
	return string(body)
}

// A model gets the request that it would get as the first: what a decision wrote for
// the one that failed is no wish of the client's. And it is reported as the first, not
// as the one that failed.
func TestAFallbackIsAskedLikeTheFirst(t *testing.T) {
	type wish struct {
		client llmprotocol.WireFormat
		asks   string
	}
	const thinksNot, thinks, thinksMuch = ", use_reasoning: false", ", use_reasoning: true, reasoning_effort: medium", ", use_reasoning: true, reasoning_effort: xhigh"
	anyone := []wish{
		{messagesAPI, ""},
		{messagesAPI, thinking("summarized")},
		{messagesAPI, thinking("omitted") + `,"output_config":{"effort":"max"}`},
		{responsesAPI, summary("auto")},
		{responsesAPI, `"reasoning":{"effort":"low"}`},
		{responsesAPI, `"reasoning":{"effort":"none"}`},
		{chatAPI, `"safety_identifier":"someone"`}, // which no model gets, so the client reads of it whoever answers
		{chatAPI, `"reasoning_effort":"none"`},
		{chatAPI, `"reasoning_budget_tokens":3000`},
		{messagesAPI, `"thinking":{"type":"enabled","budget_tokens":2048}`},
	}
	off := []wish{{messagesAPI, thinkingOff}, {messagesAPI, thinkingOffAndEffort}}
	claudes := []wish{off[0], off[1], {messagesAPI, `"thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}}`}}
	inABudget := []func(string) string{replacing(t, "{name: other, api_format: messages, reasoning: {family: claude-effort-adaptive}",
		"{name: other, api_format: messages, reasoning: {type: reasoning_effort, parameter: effort, levels: [medium], modes: [enabled, disabled], default_mode: enabled}")}
	aSwitch := []func(string) string{replacing(t, "{name: open,", "{name: open, reasoning: {family: qwen3.8},"), replacing(t, "provider: deepseek", "provider: vllm")}
	itsEfforts := []func(string) string{replacing(t, "{name: plain,", "{name: plain, reasoning_efforts: [low, high],")}
	for _, next := range []struct {
		ref   string
		more  []wish // what not every model can do
		edits []func(string) string
	}{
		{"other" + thinksNot, claudes, nil},
		{"other" + thinks, claudes, nil},
		{"always" + thinks, off, nil},
		{"gpt" + thinksNot, off, nil},
		{"gpt" + thinks, off, nil},
		{"open", nil, nil},
		{"other" + thinks, claudes, inABudget},
		{"open" + thinks, off, aSwitch},
		{"plain", claudes, nil},
		{"plain", claudes, itsEfforts},
		{"gpt" + thinks, off, itsEfforts},
	} {
		for _, route := range []struct{ policy, plugins string }{
			{"always", ""},
			{"when_client_unset", ""},
			{"never", ""},
			{"always, reasoning_min_output_tokens: 5000", ""},
			{"always", "plugins: [{type: request_params, configuration: {blocked_params: [reasoning_effort], max_tokens_limit: 2048}}], "},
		} {
			edits := append(slices.Clone(next.edits), replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+route.policy),
				replacing(t, "modelRefs: [", route.plugins+"modelRefs: ["), replacing(t, "{name: other,", "{name: other, capabilities: [chat, thinking_block_binding],"),
				replacing(t, "router: {allow_lossy_translation: [", "router: {headers: {debug: any}, allow_lossy_translation: [reasoning_budget_tokens, "))
			traced := []routing.HeaderField{{Name: headers.VSRDebug, Value: "true"}}
			type answer struct{ asked, says string }
			want, first := map[wish]answer{}, newViewer(t, "{model: "+next.ref+"}", edits...)
			first.headers = traced
			for _, wish := range slices.Concat(anyone, next.more) {
				asked, _, call := first.ask(t, wish.client, wish.asks, false)
				want[wish] = answer{asIfWhole(t, asked.Body), first.says(t, call)}
				require.NotRegexp(t, `"" by "\w`, want[wish].says) // an effort that isn't there comes from nobody
			}
			for _, failed := range []string{"claude" + thinksNot, "claude" + thinksMuch, "gpt" + thinksNot, "gpt" + thinksMuch, "plain"} {
				name, _, _ := strings.Cut(failed, ",")
				if strings.HasPrefix(next.ref, name) {
					continue
				}
				ways := []string{"is down"}
				if name == "plain" || failed == "claude"+thinksMuch {
					ways = append(ways, "is down behind Envoy", "has too little room")
				}
				for _, way := range ways {
					v := newViewer(t, "{model: "+failed+"}, {model: "+next.ref+"}", edits...)
					v.headers = traced
					v.down(name)
					switch way {
					case "is down behind Envoy":
						v.behindEnvoy()
					case "has too little room":
						v.tooLong(name)
					}
					for _, wish := range slices.Concat(anyone, next.more) {
						t.Run(fmt.Sprintf("%s %s, %s {%s}, %s, %s %s", route.policy, route.plugins, wish.client, wish.asks, next.ref, failed, way), func(t *testing.T) {
							asked, _, call := v.ask(t, wish.client, wish.asks, false)
							require.JSONEq(t, want[wish].asked, asIfWhole(t, asked.Body))
							require.Equal(t, want[wish].says, v.says(t, call))
						})
					}
				}
			}
		}
	}
}

// The reply to a chain that nobody answers is the first model's, and so is all that is
// said of it.
func TestAFallbackThatFailsTooIsNotReported(t *testing.T) {
	for _, behindEnvoy := range []bool{false, true} {
		says := func(models string) string {
			v := newViewer(t, models, replacing(t, "router: {", "router: {headers: {debug: any}, "))
			if behindEnvoy {
				v.behindEnvoy()
			}
			v.down("claude", "always", "gpt")
			call := v.h.exchange(t, "/v1/chat/completions", `{"model":"vllm-sr/auto","safety_identifier":"someone","messages":[{"role":"user","content":"Read the notes."}]}`, routing.HeaderField{Name: headers.VSRDebug, Value: "true"})
			require.Equal(t, http.StatusGatewayTimeout, call.status)
			require.Equal(t, "claude", call.header.Get(headers.VSRSelectedModel))
			return v.says(t, call)
		}
		const first = "{model: claude, use_reasoning: true, reasoning_effort: xhigh}"
		require.Equal(t, says(first), says(first+", {model: gpt, use_reasoning: false}"))
		require.Equal(t, says(first), says(first+", {model: always, use_reasoning: true, reasoning_effort: medium}"))
	}
}

// A model can stand in a decision twice, to think at one place and not at the other.
// Each entry counts for itself.
func TestAModelThatIsListedTwiceThinksByItsEntry(t *testing.T) {
	yes, no := true, false
	refs := []config.ModelRef{
		{Model: "gpt", ModelReasoningControl: config.ModelReasoningControl{UseReasoning: &no}},
		{Model: "gpt", ModelReasoningControl: config.ModelReasoningControl{UseReasoning: &yes}},
	}
	for index, says := range []string{"off", "on"} {
		ctx := &RequestContext{VSREligibleModelRefs: refs, VSRSelectedDecision: &config.Decision{ModelRefs: refs}}
		require.Equal(t, says == "on", (&OpenAIRouter{Config: &config.RouterConfig{}}).noteReasoningChoice(ctx, refs[index]))
		require.Equal(t, says, ctx.VSRReasoningMode)
	}
}

// So is a model that is asked once more, and one of another vendor after a refusal, with
// a fallback policy or without: nothing stays of what the request became for the first try.
func TestAModelIsAskedAgainLikeTheFirst(t *testing.T) {
	const failover = "router: {learning: {enabled: true, adaptation: {enabled: false}, protection: {enabled: true, scope: session, session_policy: {enabled: true, failover: {enabled: true}}}}, headers: {debug: any}, "
	const claude = "{model: claude, use_reasoning: true, reasoning_effort: xhigh}"
	for _, tc := range []struct{ after, first, next string }{
		{"a failure", "", "{model: other, use_reasoning: true, reasoning_effort: medium}"}, // a wait each time
		{"a refusal", claude, "{model: gpt, use_reasoning: true, reasoning_effort: medium}"},
		{"a refusal", claude, "{model: other, use_reasoning: false}"},
		{"a refusal", claude, "{model: open}"},
		{"a refusal", claude, "{model: plain}"},
	} {
		for _, policy := range []string{"always", "when_client_unset", "never"} {
			for _, fallback := range []bool{true, false} {
				eachWay(t, fmt.Sprintf("%s after %s, %s, fallback %t", tc.next, tc.after, policy, fallback), func(t *testing.T, stream bool) {
					edits := []func(string) string{
						replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy),
						replacing(t, "fallback: {enabled: true,", fmt.Sprintf("fallback: {enabled: %t,", fallback)),
						replacing(t, "router: {", failover), replacing(t, "  - name: agent\n", "  - name: agent\n    on_refusal: switch_vendor\n"),
						replacing(t, "  plugins:\n", "  plugins:\n    - {type: system_prompt, configuration: {system_prompt: Be brief., mode: insert}}\n"),
					}
					first, v := newViewer(t, tc.next, edits...), newViewer(t, strings.TrimPrefix(tc.first+", "+tc.next, ", "), edits...)
					first.headers = []routing.HeaderField{{Name: headers.VSRDebug, Value: "true"}, {Name: "x-claude-code-session-id", Value: "one"}}
					v.headers = first.headers
					failed := false
					v.answers = func(w http.ResponseWriter, model string, _ []byte) bool {
						if failed {
							return false
						}
						failed = true
						if tc.first == "" {
							http.Error(w, "Not now.", http.StatusServiceUnavailable)
						} else {
							writeAnthropicRefusal(w, stream, false)
						}
						return true
					}
					ask := func(v *viewer) (asked, says string) {
						memories := routerRoutingMemories
						defer func() { routerRoutingMemories = memories }()
						routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)
						sessiontelemetry.ResetRouterSessionMemoryForTesting()
						got, _, call := v.ask(t, messagesAPI, thinking("omitted"), stream)
						require.Equal(t, 1, routerRoutingMemories.order.Len())
						memory, err := sessionpolicy.Decode([]byte(routerRoutingMemories.order.Front().Value.(*sessionMemoEntry).value))
						require.NoError(t, err)
						return asIfWhole(t, got.Body), fmt.Sprintf("%s, remembered %q %q", v.says(t, call), memory.Current.Model, memory.Current.Effort)
					}
					want, wantSays := ask(first)
					got, says := ask(v)
					require.True(t, failed)
					require.JSONEq(t, want, got)
					require.Equal(t, wantSays, says)
				})
			}
		}
	}
}

// What the client loses with the model that answers is counted, whatever it had lost
// with the one that refused.
func TestTheLossesOfAModelAskedAfterARefusalAreCounted(t *testing.T) {
	counted := func() (total float64) {
		series := make(chan prometheus.Metric, 1000)
		metrics.TranslationLossyTotal.Collect(series)
		close(series)
		for one := range series {
			var value dto.Metric
			require.NoError(t, one.Write(&value))
			if strings.Contains(value.String(), "no way is known") {
				total += value.GetCounter().GetValue()
			}
		}
		return total
	}
	v := newViewer(t, "{model: claude, use_reasoning: true}, {model: always, use_reasoning: true}", replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: never"),
		replacing(t, "  - name: agent\n", "  - name: agent\n    on_refusal: switch_vendor\n"))
	v.answers = func(w http.ResponseWriter, model string, _ []byte) bool {
		if model == "claude" {
			writeAnthropicRefusal(w, false, false)
		}
		return model == "claude"
	}
	before := counted()
	_, _, call := v.ask(t, chatAPI, `"reasoning_effort":"none"`, false)
	require.Contains(t, call.header.Get("x-vsr-warnings"), "no way is known")
	require.Equal(t, before+1, counted())
}

// And one that takes the request because the first has too little room for it.
func TestAModelWithMoreRoomIsReportedLikeTheFirst(t *testing.T) {
	asks := fmt.Sprintf(`%s,"output_config":{"effort":"high"},"system":%q`, thinking("omitted"), strings.Repeat("Read a file before you change it. ", 40))
	for _, policy := range []string{"always", "when_client_unset", "never"} {
		for _, next := range []string{"{model: claude, use_reasoning: false}", "{model: claude, use_reasoning: true, reasoning_effort: medium}"} {
			edits := []func(string) string{
				replacing(t, "{name: gpt,", "{name: gpt, context_window_size: 4200,"),
				replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy), replacing(t, "router: {", "router: {headers: {debug: any}, "),
			}
			first, v := newViewer(t, next, edits...), newViewer(t, "{model: gpt, use_reasoning: true}, "+next, edits...)
			traced := []routing.HeaderField{{Name: headers.VSRDebug, Value: "true"}}
			first.headers, v.headers = traced, traced
			want, _, wantCall := first.ask(t, messagesAPI, asks, false)
			got, _, call := v.ask(t, messagesAPI, asks, false)
			require.JSONEq(t, string(want.Body), string(got.Body))
			require.Equal(t, first.says(t, wantCall), v.says(t, call), "%s, %s", policy, next)
		}
	}
}

// A GPT's switch is an effort, which the Responses API has in an object. It refuses the
// member of Chat Completions.
func TestAMessagesClientTurnsAGPTsThinkingOff(t *testing.T) {
	for _, policy := range []string{"always", "when_client_unset", "never"} {
		v := newViewer(t, "{model: gpt, use_reasoning: true}", replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy))
		got, _, _ := v.ask(t, messagesAPI, thinkingOff, false)
		require.JSONEq(t, `{"effort":"none"}`, gjson.GetBytes(got.Body, "reasoning").Raw, policy)
		require.False(t, gjson.GetBytes(got.Body, "reasoning_effort").Exists(), policy)
	}
}
