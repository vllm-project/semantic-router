package extproc

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// A turn that says something and calls a tool, as each API's providers answer
// it, with what they add to every reply: Anthropic its tier, its region and
// null members; OpenAI the phase of a message, empty log probabilities and what
// the request had set;
// vLLM null members, a stop reason of its own and a counter no API defines.
const (
	claudeReply = `{"id":"msg_1","type":"message","role":"assistant","model":"claude","container":null,"context_management":null,"diagnostics":null,` +
		`"content":[{"type":"text","text":"Let me look."},{"type":"tool_use","id":"toolu_1","name":"clock","input":{"zone":"UTC"},"caller":{"type":"direct"}}],` +
		`"stop_details":null,"stop_reason":"tool_use","stop_sequence":null,"usage":` + claudeUsage + `}`
	claudeUsage = `{"input_tokens":10,"cache_creation_input_tokens":5,"cache_read_input_tokens":100,"cache_creation":{"ephemeral_5m_input_tokens":5,"ephemeral_1h_input_tokens":0},` +
		`"output_tokens":20,"output_tokens_details":{"thinking_tokens":0},"inference_geo":"us","service_tier":"standard","speed":"standard"}`
	claudeStream = `event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude","container":null,"diagnostics":null,"content":[],"stop_details":null,"stop_reason":null,"stop_sequence":null,"usage":` + claudeUsage + `}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Let me look."}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"clock","input":{},"caller":{"type":"direct"}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"zone\":\"UTC\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_delta
data: {"type":"message_delta","delta":{"container":null,"stop_details":null,"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":10,"cache_creation_input_tokens":5,"cache_read_input_tokens":100,"output_tokens":20,"output_tokens_details":{"thinking_tokens":0}}}

event: message_stop
data: {"type":"message_stop"}

`

	gptText = `{"type":"message","id":"msg_1","role":"assistant","phase":"commentary","status":"completed","content":[{"type":"output_text","text":"Let me look.","annotations":[],"logprobs":[]}]}`
	gptCall = `{"type":"function_call","id":"fc_1","call_id":"call_1","name":"clock","arguments":"{\"zone\":\"UTC\"}","status":"completed"}`
	// gptEcho is what a response repeats of the request, and what OpenAI adds.
	gptEcho = `"background":false,"billing":{"payer":"developer"},"completed_at":2,"error":null,"incomplete_details":null,"instructions":null,"max_output_tokens":null,` +
		`"max_tool_calls":null,"metadata":{},"parallel_tool_calls":true,"previous_response_id":null,"prompt_cache_key":"session","prompt_cache_retention":"24h",` +
		`"reasoning":{"effort":"low","summary":"auto"},"safety_identifier":null,"service_tier":"default","store":false,"temperature":null,"text":{"format":{"type":"text"},"verbosity":"medium"},` +
		`"tool_choice":"auto","tools":[{"type":"function","name":"clock","parameters":{"type":"object"},"strict":false}],"top_logprobs":0,"top_p":null,"truncation":"disabled","user":null`
	gptUsage = `{"input_tokens":115,"input_tokens_details":{"cached_tokens":100,"cache_write_tokens":5},"output_tokens":20,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":135}`
	gptReply = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt","output":[` + gptText + `,` + gptCall + `],` + gptEcho + `,"usage":` + gptUsage + `}`

	vllmReply = `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"glm","choices":[{"index":0,"message":{"role":"assistant","content":"Let me look.",` +
		`"refusal":null,"annotations":null,"audio":null,"function_call":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"clock","arguments":"{\"zone\":\"UTC\"}"}}],` +
		`"reasoning":null},"logprobs":null,"finish_reason":"tool_calls","stop_reason":151336,"token_ids":null}],"service_tier":null,"system_fingerprint":null,` +
		`"usage":` + vllmUsage + `,"prompt_logprobs":null,"prompt_token_ids":null,"kv_transfer_params":null,"trace":{},"timings":null}`
	vllmUsage = `{"prompt_tokens":115,"completion_tokens":20,"total_tokens":135,"prompt_tokens_details":{"cached_tokens":100,"created_cache_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}}`
	vllmChunk = `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"glm","choices":[{"index":0,"delta":%s,"logprobs":null,"finish_reason":%s,"stop_reason":%s,"token_ids":null}],"usage":null,"trace":{}}

`
)

// citedReply is vllmReply with the sources of its answer, which a client gets
// only with the provider's own bytes.
var citedReply = strings.Replace(vllmReply, `"object":"chat.completion"`, `"object":"chat.completion","citations":["https://example.com/clock"]`, 1)

// gptStream has a delta for each word, and OpenAI's empty logprobs with each.
func gptStream(logprobs string) string {
	item := `"item_id":"msg_1","output_index":0,"content_index":0`
	events := []string{
		`{"type":"response.created","response":{"id":"resp_1","object":"response","created_at":1,"status":"in_progress","model":"gpt","output":[],` + gptEcho + `,"usage":null}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","phase":"commentary","status":"in_progress","content":[]}}`,
		`{"type":"response.content_part.added",` + item + `,"part":{"type":"output_text","text":"","annotations":[],"logprobs":[]}}`,
		`{"type":"response.output_text.delta",` + item + `,"delta":"Let me","logprobs":` + logprobs + `,"obfuscation":"abc"}`,
		`{"type":"response.output_text.delta",` + item + `,"delta":" look.","logprobs":` + logprobs + `,"obfuscation":"de"}`,
		`{"type":"response.output_text.done",` + item + `,"text":"Let me look.","logprobs":` + logprobs + `}`,
		`{"type":"response.content_part.done",` + item + `,"part":{"type":"output_text","text":"Let me look.","annotations":[],"logprobs":[]}}`,
		`{"type":"response.output_item.done","output_index":0,"item":` + gptText + `}`,
		`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"clock","arguments":"","status":"in_progress"}}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":1,"delta":"{\"zone\":\"UTC\"}","obfuscation":"f"}`,
		`{"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":1,"arguments":"{\"zone\":\"UTC\"}"}`,
		`{"type":"response.output_item.done","output_index":1,"item":` + gptCall + `}`,
		`{"type":"response.completed","response":` + gptReply + `}`,
	}
	var stream strings.Builder
	for number, event := range events {
		kind, _, _ := strings.Cut(strings.TrimPrefix(event, `{"type":"`), `"`)
		fmt.Fprintf(&stream, "event: %s\ndata: %s,\"sequence_number\":%d}\n\n", kind, strings.TrimSuffix(event, "}"), number)
	}
	return stream.String()
}

func vllmStream() string {
	return fmt.Sprintf(vllmChunk, `{"role":"assistant","content":""}`, "null", "null") +
		fmt.Sprintf(vllmChunk, `{"content":"Let me look."}`, "null", "null") +
		fmt.Sprintf(vllmChunk, `{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"clock","arguments":"{\"zone\":\"UTC\"}"}}]}`, "null", "null") +
		fmt.Sprintf(vllmChunk, `{}`, `"tool_calls"`, "151336") +
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"glm","choices":[],"usage":` + vllmUsage + `}

data: [DONE]

`
}

var clockRequests = map[llmprotocol.WireFormat]string{
	llmprotocol.OpenAIChatV1: `{"model":"public-model","stream":%t,"max_completion_tokens":100,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"What time is it?"}],` +
		`"tool_choice":"auto","tools":[{"type":"function","function":{"name":"clock","parameters":{"type":"object"}}}]}`,
	llmprotocol.OpenAIResponsesV1: `{"model":"public-model","stream":%t,"store":false,"max_output_tokens":100,"instructions":"Be brief.","input":"What time is it?",` +
		`"tool_choice":"auto","tools":[{"type":"function","name":"clock","parameters":{"type":"object"}}]}`,
	llmprotocol.AnthropicMessagesV1: `{"model":"public-model","stream":%t,"max_tokens":100,"system":"Be brief.","messages":[{"role":"user","content":"What time is it?"}],` +
		`"tool_choice":{"type":"auto"},"tools":[{"name":"clock","input_schema":{"type":"object"}}]}`,
}

// askTheTime is the context of a request in the client's format that has gone
// out in the backend's.
func askTheTime(t *testing.T, client, backend llmprotocol.WireFormat, stream bool) *RequestContext {
	t.Helper()
	ctx := &RequestContext{SourceFormat: client, RequestModel: "public-model", TraceContext: t.Context()}
	_, immediate := (&OpenAIRouter{}).prepareProtocolRequest([]byte(fmt.Sprintf(clockRequests[client], stream)), ctx)
	require.Nil(t, immediate)
	ctx.TargetFormat = backend
	_, err := (&OpenAIRouter{}).encodeDispatchRequest(ctx)
	require.NoError(t, err)
	require.Empty(t, ctx.ProtocolDiagnostics, "a plain request loses nothing")
	return ctx
}

// answer has the Router pass a reply on, and returns what the counter of
// losses gained, by reason, and what the x-vsr-warnings of a buffered reply or
// a held stream says.
func answer(t *testing.T, ctx *RequestContext, reply string, stream bool) (map[string]float64, string) {
	t.Helper()
	before := countedLosses(t)
	var response *ext_proc.ProcessingResponse
	if stream {
		response = (&OpenAIRouter{}).handleSemanticStreamingResponseBody([]byte(reply), true, ctx)
		require.True(t, ctx.StreamingComplete && !ctx.StreamingAborted, "%+v", ctx.ProtocolDiagnostics)
	} else {
		response = (&OpenAIRouter{}).handleNonStreamingResponseBody([]byte(reply), ctx, 0, false)
	}
	require.Contains(t, string(replayClientBody(t, response, reply)), "clock")
	warnings := protocolDiagnosticsHeader(response.GetResponseBody().GetResponse().GetHeaderMutation())
	gained := map[string]float64{}
	for reason, count := range countedLosses(t) {
		if count > before[reason] {
			gained[reason] = count - before[reason]
		}
	}
	return gained, warnings
}

func countedLosses(t *testing.T) map[string]float64 {
	t.Helper()
	collected := make(chan prometheus.Metric, 4096)
	metrics.TranslationLossyTotal.Collect(collected)
	close(collected)
	counts := map[string]float64{}
	for metric := range collected {
		var written dto.Metric
		require.NoError(t, metric.Write(&written))
		for _, label := range written.GetLabel() {
			if label.GetName() == "reason" {
				counts[label.GetValue()] += written.GetCounter().GetValue()
			}
		}
	}
	return counts
}

// A warning means that somebody lost something. Nobody does by a plain question
// and its answer, whichever APIs the client and the backend speak: a member
// that is null or empty was not there, one that only describes the reply has no
// place in another format, and a client of the reply's own gets it as it came.
func TestAReplyThatLostNothingCarriesNoWarning(t *testing.T) {
	for backend, replies := range map[llmprotocol.WireFormat][2]string{
		llmprotocol.AnthropicMessagesV1: {claudeReply, claudeStream},
		llmprotocol.OpenAIResponsesV1:   {gptReply, gptStream("[]")},
		llmprotocol.OpenAIChatV1:        {vllmReply, vllmStream()},
	} {
		for client := range clockRequests {
			for index, reply := range replies {
				stream := index == 1
				t.Run(fmt.Sprintf("%s to %s, stream %t", backend, client, stream), func(t *testing.T) {
					counted, warnings := answer(t, askTheTime(t, client, backend, stream), reply, stream)
					require.Empty(t, counted)
					require.Empty(t, warnings)
				})
			}
		}
	}
}

// What was there and does not reach the client is reported, once a reply,
// however many of a stream's events carry it.
func TestALossIsReportedOnceAReply(t *testing.T) {
	const logprobs = `[{"token":"Let","logprob":-0.1,"bytes":[76,101,116],"top_logprobs":[]}]`
	refused := strings.NewReplacer(`"stop_details":null`, `"stop_details":{"type":"refusal","category":"cyber","explanation":"No."}`)
	cited := `"citations":["https://example.com/clock"],"search_results":[{"title":"Clock","url":"https://example.com/clock"}],"object":"chat.completion`
	for name, test := range map[string]struct {
		client, backend llmprotocol.WireFormat
		reply           string
		stream          bool
		fields          []string
	}{
		"log probabilities": {
			llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1,
			strings.Replace(gptReply, `"logprobs":[]`, `"logprobs":`+logprobs, 1), false,
			[]string{"output.content.logprobs"},
		},
		"log probabilities with every delta": {
			llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, gptStream(logprobs), true, []string{"stream.logprobs"},
		},
		"log probabilities of a whole reply to a client that asked for a stream": {
			llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1,
			strings.Replace(gptReply, `"logprobs":[]`, `"logprobs":`+logprobs, 1), true,
			[]string{"output.content.logprobs"},
		},
		"why a model refused": {
			llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1, refused.Replace(claudeReply), false, []string{"stop_details"},
		},
		"why a model refused, streamed": {
			llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, refused.Replace(claudeStream), true, []string{"stream.delta.stop_details"},
		},
		"the sources of an answer": {
			llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
			strings.Replace(vllmReply, `"object":"chat.completion`, cited, 1), false,
			[]string{"citations", "search_results"},
		},
		"the sources of an answer with every chunk": {
			llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
			strings.ReplaceAll(vllmStream(), `"object":"chat.completion`, cited), true,
			[]string{"stream.citations", "stream.search_results"},
		},
		"a member nobody knows": {
			llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
			strings.Replace(vllmReply, `"trace":{}`, `"trace":{"id":"t1"}`, 1), false,
			[]string{"trace"},
		},
		"a member nobody knows with every chunk": {
			llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1,
			strings.ReplaceAll(vllmStream(), `"trace":{}`, `"trace":{"id":"t1"}`), true,
			[]string{"trace"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := askTheTime(t, test.client, test.backend, test.stream)
			counted, warnings := answer(t, ctx, test.reply, test.stream)
			var total float64
			for _, count := range counted {
				total += count
			}
			require.Equal(t, float64(len(test.fields)), total, "%v", counted)
			for _, field := range test.fields {
				require.True(t, hasDiagnosticField(ctx.ProtocolDiagnostics, field), "%+v", ctx.ProtocolDiagnostics)
				require.Equal(t, !test.stream, strings.Contains(warnings, `;field="`+field+`"`), "x-vsr-warnings: %s", warnings)
			}

			// A client of the reply's own format has it all, but for a Responses
			// object: the Router renders it anew, under an id of its own.
			if test.backend == llmprotocol.OpenAIResponsesV1 {
				return
			}
			own := askTheTime(t, test.backend, test.backend, test.stream)
			counted, warnings = answer(t, own, test.reply, test.stream)
			require.Empty(t, counted)
			require.Empty(t, warnings)
		})
	}
}

// A client of the reply's own format loses what a rendering loses, once the
// Router renders the reply after all: because of what the provider put around
// it, as with OpenRouter, or to write a guard's note into it.
func TestARenderedReplyLosesWhatARenderingLoses(t *testing.T) {
	uncounted := strings.Replace(claudeReply, `,"usage":`+claudeUsage, "", 1)
	note := responseGuardDecision(groundedGuard(config.ResponseGuardAnnotate, true, ""))
	for name, test := range map[string]struct {
		format llmprotocol.WireFormat
		reply  string
		guard  *config.Decision
		lost   string
	}{
		"a held stream with a guard's note": {llmprotocol.OpenAIChatV1, strings.ReplaceAll(vllmStream(), `"trace":{}`, `"citations":["https://example.com/clock"]`), note, "stream.citations"},
		"as it came":                        {llmprotocol.OpenAIChatV1, citedReply, nil, ""},
		"from OpenRouter":                   {llmprotocol.OpenAIChatV1, strings.Replace(citedReply, `"model":"glm"`, `"model":"glm","provider":"Example"`, 1), nil, "citations"},
		"with a guard's note":               {llmprotocol.OpenAIChatV1, citedReply, note, "citations"},
		"without usage":                     {llmprotocol.AnthropicMessagesV1, uncounted, nil, ""},
		"without usage, with zeros for it beside a guard's note": {llmprotocol.AnthropicMessagesV1, uncounted, note, "usage"},
	} {
		t.Run(name, func(t *testing.T) {
			stream := strings.HasPrefix(test.reply, "data: ")
			ctx := askTheTime(t, test.format, test.format, stream)
			ctx.VSRSelectedDecision = test.guard
			if stream {
				ctx.ResponseGuardHold = &responseGuardHold{guarded: true}
			}
			counted, warnings := answer(t, ctx, test.reply, stream)
			if test.lost == "" {
				require.Empty(t, counted)
				require.NotContains(t, warnings, "field=")
				return
			}
			require.Len(t, counted, 1, "%v", counted)
			require.Equal(t, 1, strings.Count(warnings, "field="), "who served a reply is no loss: %s", warnings)
			require.Contains(t, warnings, `;field="`+test.lost+`"`)
		})
	}
}

// Once another reply stands in for one, as the second answer of a structured
// output pass does, nobody misses anything of the first.
func TestAReplyTakesItsLossesWithIt(t *testing.T) {
	ctx := askTheTime(t, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, false)
	for _, reply := range []string{citedReply, vllmReply} {
		_, err := (&OpenAIRouter{}).decodeClientResponse([]byte(reply), ctx)
		require.NoError(t, err)
		require.Equal(t, reply == citedReply, hasDiagnosticField(ctx.replyLosses, "citations"), "%+v", ctx.replyLosses)
		require.Empty(t, ctx.ProtocolDiagnostics, "the Router hasn't rendered it yet")
	}
}

// The reply of several models together is a Chat one of the Router's own. A
// client of another format misses what that format lacks; a Chat client gets the
// stream as it was put together.
func TestAFusedReplyLosesWhatItsClientsFormatLacks(t *testing.T) {
	engine := protocolcodec.NewBuiltinEngine()
	for _, stream := range []bool{false, true} {
		ctx := askTheTime(t, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, stream)
		ctx.ExpectStreamingResponse = stream
		_, body, err := prepareBufferedLooperResponse(engine, &looper.Response{Body: []byte(citedReply), Model: "glm"}, ctx, ctx.SourceFormat)
		require.NoError(t, err)
		require.NotContains(t, string(body), "example.com")
		require.Equal(t, []string{"citations"}, diagnosticFields(ctx.ProtocolDiagnostics), "stream %t", stream)
	}

	ctx := askTheTime(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, true)
	const chunk = `data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"glm","choices":[{"index":0,"delta":%s,"finish_reason":%s}]}` + "\n\n"
	joined := fmt.Sprintf(chunk, `{"role":"assistant","content":"Let me look."}`, "null") + fmt.Sprintf(chunk, "{}", `"stop"`) + "data: [DONE]\n\n"
	_, body, err := prepareNativeLooperStream(engine, &looper.Response{Body: []byte(joined), BufferedBody: []byte(citedReply), Model: "glm"}, ctx)
	require.NoError(t, err)
	require.Contains(t, string(body), "Let me look.")
	require.Empty(t, ctx.ProtocolDiagnostics)
	require.True(t, hasDiagnosticField(ctx.replyLosses, "citations"), "what a guard's note would lose: %+v", ctx.replyLosses)
}

// The Router streams an answer it holds as a whole, such as one with a guard's
// note, and that rendering has losses of its own: Messages wants a count of the
// output, and gets a zero where the provider counted the reasoning alone.
func TestAWholeAnswersStreamReportsItsOwnLosses(t *testing.T) {
	reasoning := int64(3)
	ctx := askTheTime(t, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, true)
	body, err := (&OpenAIRouter{}).encodeClientStream(ctx, llmprotocol.Response{
		Generation: 1, ID: "response_1", Model: "glm", StopReason: llmprotocol.StopEndTurn,
		Output: []llmprotocol.OutputItem{{
			ID: "item_1", Role: llmprotocol.RoleAssistant,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Noon."}},
		}},
		Usage: llmprotocol.Usage{
			State:           llmprotocol.UsageAvailable,
			OutputReasoning: llmprotocol.TokenCount{Value: &reasoning, Provenance: llmprotocol.UsageAuthoritative},
		},
	})
	require.NoError(t, err)
	require.Contains(t, string(body), `"output_tokens":0`)
	require.Equal(t, []string{"usage.output"}, diagnosticFields(ctx.ProtocolDiagnostics))
}

// An answer that is read whole and streamed anew, one of a fallback candidate
// or the second to a stream the provider filtered, reports what its client
// misses of it, and nothing of the reply it stands in for.
func TestAnAnswerStreamedAnewReportsWhatReadingItLost(t *testing.T) {
	setup := func(client llmprotocol.WireFormat, stream bool) (*OpenAIRouter, *RequestContext) {
		router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
		router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
			return []byte(citedReply), http.StatusOK, nil
		}
		ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
		ctx.SourceFormat, ctx.SemanticRequest.Stream, ctx.ExpectStreamingResponse = client, stream, stream
		ctx.replyLosses = llmprotocol.Diagnostics{{Field: "earlier", Action: llmprotocol.DiagnosticDropped, Reason: "earlier"}}
		return router, ctx
	}
	requireLosses := func(t *testing.T, ctx *RequestContext, before map[string]float64, body []byte, want int) {
		t.Helper()
		require.Contains(t, string(body), "Let me look.")
		require.Equal(t, want == 0, strings.Contains(string(body), "example.com"), "%s", body)
		var counted float64
		for reason, count := range countedLosses(t) {
			counted += count - before[reason]
		}
		require.Equal(t, float64(want), counted)
		require.Equal(t, want, droppedFieldCount(ctx.ProtocolDiagnostics, "citations"), "%+v", ctx.ProtocolDiagnostics)
		require.False(t, hasDiagnosticField(slices.Concat(ctx.ProtocolDiagnostics, ctx.replyLosses), "earlier"))
	}
	for _, client := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("a fallback's to %s, stream %t", client, stream), func(t *testing.T) {
				router, ctx := setup(client, stream)
				ctx.UpstreamStatusCode = http.StatusServiceUnavailable
				before := countedLosses(t)
				response := router.handleUpstreamTransportError([]byte("upstream 503"), ctx)
				want := 1
				if client == llmprotocol.OpenAIChatV1 && !stream {
					want = 0 // the candidate's reply, less what vLLM adds for itself
				}
				requireLosses(t, ctx, before, response.GetImmediateResponse().GetBody(), want)
			})
		}
		t.Run(fmt.Sprintf("the second to %s", client), func(t *testing.T) {
			router, ctx := setup(client, true)
			ctx.IsStreamingResponse, ctx.VSRSelectedCandidate = true, &ctx.VSREligibleModelRefs[0]
			before := countedLosses(t)
			response := router.handleSemanticStreamingResponseBody([]byte(fmt.Sprintf(vllmChunk, `{}`, `"content_filter"`, "null")+"data: [DONE]\n\n"), true, ctx)
			requireLosses(t, ctx, before, replayClientBody(t, response, ""), 1)
		})
	}
}
