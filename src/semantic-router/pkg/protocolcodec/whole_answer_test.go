package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// putTogether reads a stream in pieces of size bytes.
func putTogether(t *testing.T, format llmprotocol.WireFormat, stream string, size int) (int, string, error) {
	t.Helper()
	answer := NewBuiltinEngine().WholeAnswer(format)
	for len(stream) > 0 {
		piece := stream[:min(size, len(stream))]
		if _, err := io.WriteString(answer, piece); err != nil {
			return 0, "", err
		}
		stream = stream[len(piece):]
	}
	status, body, err := answer.Whole()
	return status, string(body), err
}

// A provider gives the same reply whole and as a stream, and what is put together from
// the stream is the whole one, to the last member.
func TestAStreamPutTogetherIsTheReplySentWhole(t *testing.T) {
	const tools = `[{"type":"function","function":{"name":"run","parameters":{"type":"object"}}}]`
	requests := map[llmprotocol.WireFormat]string{
		llmprotocol.OpenAIChatV1:        `{"model":"m","messages":[{"role":"user","content":"MARK Go."}],"tools":` + tools + `}`,
		llmprotocol.AnthropicMessagesV1: `{"model":"m","max_tokens":4096,"stream":false,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"MARK Go."}],"tools":[{"name":"run","input_schema":{"type":"object"}}]}`,
		llmprotocol.OpenAIResponsesV1:   `{"model":"m","store":false,"include":["reasoning.encrypted_content"],"reasoning":{"summary":"auto"},"input":"MARK Go.","tools":[{"type":"function","name":"run","parameters":{"type":"object"}}]}`,
	}
	calls := []agentmatrix.Call{{Tool: "run", Arguments: `{"cmd": "cat <a> && ls", "in": {"z": 1, "a": 2}}`}, {Tool: "run", Arguments: `{}`}}
	for name, provider := range map[string]struct {
		format llmprotocol.WireFormat
		family agentmatrix.Family
	}{
		"OpenAI's Chat":          {llmprotocol.OpenAIChatV1, agentmatrix.OpenAIChat()},
		"an open model":          {llmprotocol.OpenAIChatV1, agentmatrix.OpenModel()},
		"Gemini":                 {llmprotocol.OpenAIChatV1, agentmatrix.Gemini(agentmatrix.SignedCall)},
		"Gemini behind another":  {llmprotocol.OpenAIChatV1, agentmatrix.Gemini(agentmatrix.SignedID)},
		"Mistral":                {llmprotocol.OpenAIChatV1, agentmatrix.Mistral()},
		"a Claude":               {llmprotocol.AnthropicMessagesV1, agentmatrix.Claude{}},
		"a GPT on the Responses": {llmprotocol.OpenAIResponsesV1, agentmatrix.Responses{}},
	} {
		for index, step := range []agentmatrix.Step{
			{Text: "Hello <b>& ü</b> \"you\"."},
			{Thinking: "First this,\nthen that.", Text: "Done."},
			{Thinking: "I need two.", Text: "Let me see.", Calls: calls},
			{Calls: calls[:1]},
			{Thinking: "Hidden.", Text: "Done.", Redacts: true},
		} {
			ask := func(edit func([]byte) []byte) *httptest.ResponseRecorder {
				providers := &agentmatrix.Providers{Models: map[string]agentmatrix.Family{"m": provider.family}}
				session, mark := providers.Session("s")
				session.Script(step)
				reply := httptest.NewRecorder()
				body := edit([]byte(strings.Replace(requests[provider.format], "MARK", mark, 1)))
				providers.ServeHTTP(reply, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(string(body))))
				require.Equal(t, http.StatusOK, reply.Code)
				return reply
			}
			whole := ask(func(body []byte) []byte { return body })
			stream := ask(func(body []byte) []byte { return AskForStream(provider.format, body) })
			require.Contains(t, stream.Header().Get("Content-Type"), "text/event-stream")
			for _, size := range []int{1, 7, 1 << 20} {
				status, body, err := putTogether(t, provider.format, stream.Body.String(), size)
				require.NoError(t, err)
				require.Equal(t, http.StatusOK, status)
				// An open model's reply names reasoning that it doesn't have, and its stream doesn't.
				want := strings.Replace(whole.Body.String(), `"reasoning_content":"",`, "", 1)
				require.JSONEq(t, want, body, "%s, step %d", name, index)
				require.NotContains(t, body, `\u00`, "%s, step %d", name, index)
			}
		}
	}
}

// Recorded from real servers: the same question asked for the whole and for a stream.
// What is put together has every member that the server sends whole, but for those that
// it leaves out of its streams.
func TestRealServersStreamsPutTogether(t *testing.T) {
	absent := map[string]bool{}
	pairs := 0
	streams, err := filepath.Glob("testdata/providers/*-stream.sse")
	require.NoError(t, err)
	for _, file := range streams {
		stream, err := os.ReadFile(file)
		require.NoError(t, err)
		format := llmprotocol.OpenAIChatV1
		if strings.Contains(file, "messages") {
			format = llmprotocol.AnthropicMessagesV1
		}
		_, body, err := putTogether(t, format, string(stream), 100)
		require.NoError(t, err, file)
		engine := NewBuiltinEngine()
		read, _, _, wholeErr := engine.DecodeResponse(format, []byte(body))
		streamed, _, streamErr := engine.DecodeResponseStream(format, stream, llmprotocol.StreamContext{Context: t.Context()})
		if streamErr != nil {
			require.Error(t, wholeErr, file)
			continue
		}
		require.NoError(t, wholeErr, "%s: %s", file, body)
		require.Equal(t, said(streamed), said(read), file)

		whole, err := os.ReadFile(strings.Replace(file, "-stream.sse", "-out.json", 1))
		if errors.Is(err, os.ErrNotExist) || !strings.ContainsAny(file, "0123456789") {
			continue // The oldest, of a server without a version, weren't asked for the usage.
		}
		require.NoError(t, err)
		pairs++
		for member := range members("", gjson.ParseBytes(whole)) {
			if !members("", gjson.Parse(body))[member] {
				absent[strings.Split(filepath.Base(file), "-chat-")[0]+": "+member] = true
			}
		}
	}
	require.Greater(t, pairs, 12)
	var left []string
	for member := range absent {
		left = append(left, member)
	}
	sort.Strings(left)
	require.Equal(t, []string{"ollama-0.40.17: .choices.message.tool_calls.index"}, left)
}

// said is what a reply says, whichever way it was read.
func said(response llmprotocol.Response) string {
	var out strings.Builder
	for _, item := range response.Output {
		for _, content := range item.Content {
			// The blank lines between an open model's reasoning and its answer go from a whole reply.
			fmt.Fprintf(&out, "%s %q", content.Kind, strings.TrimSpace(content.Text))
			if content.ToolCall != nil {
				var arguments bytes.Buffer
				_ = json.Compact(&arguments, []byte(content.ToolCall.Arguments))
				fmt.Fprintf(&out, " %s %s %s", content.ToolCall.ID, content.ToolCall.Name, &arguments)
			}
			out.WriteString("\n")
		}
	}
	usage, _ := json.Marshal(response.Usage)
	fmt.Fprintf(&out, "%s %s", response.StopReason, strings.ReplaceAll(string(usage), `"Provenance":""`, `"Provenance":"unknown"`))
	return out.String()
}

// members are the paths of a value's members that say something, without positions.
func members(path string, value gjson.Result) map[string]bool {
	found := map[string]bool{}
	if !value.IsObject() && !value.IsArray() {
		return found
	}
	value.ForEach(func(name, member gjson.Result) bool {
		at := path
		if slices.Contains([]string{"null", `""`, "[]", "{}"}, member.Raw) {
			return true
		}
		if value.IsObject() {
			at += "." + name.String()
			found[at] = true
		}
		for deeper := range members(at, member) {
			found[deeper] = true
		}
		return true
	})
	return found
}

// What a stream has beside the text and the calls is in the reply too, known to the
// Router or not: a gateway's price, log probabilities, a second choice, a vendor's own.
func TestWhatElseAStreamHas(t *testing.T) {
	const chat, messages, responses = llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1
	for name, tc := range map[string]struct {
		format       llmprotocol.WireFormat
		stream, want string
	}{
		"a gateway's price": {chat, `{"id":"","model":"","choices":[]}
			{"id":"1","model":"m","choices":[{"index":0,"delta":{"content":"Hi"}}],"usage":null,"obfuscation":"x7"}
			{"id":"1","model":"","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
			{"id":"1","choices":[],"usage":{"total_tokens":3,"total_cost":0.00012340}}
			[DONE]`, `{"id":"1","model":"m","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop"}],"usage":{"total_tokens":3,"total_cost":0.00012340}}`},
		"log probabilities and a server's own members": {chat, `{"id":"1","system_fingerprint":"fp","service_tier":null,"choices":[{"index":0,"delta":{"content":"a"},"logprobs":{"content":[{"token":"a","logprob":-0.5}]},"token_ids":[7]}]}
			{"id":"1","service_tier":"flex","choices":[{"index":0,"delta":{"content":"b"},"logprobs":{"content":[{"token":"b","logprob":-1}]},"token_ids":[8],"finish_reason":"stop","stop_reason":"."}]}
			{"id":"1","service_tier":null,"choices":[]}
			[DONE]`, `{"id":"1","object":"chat.completion","system_fingerprint":"fp","service_tier":"flex","choices":[{"index":0,"message":{"role":"assistant","content":"ab"},
			"logprobs":{"content":[{"token":"a","logprob":-0.5},{"token":"b","logprob":-1}]},"token_ids":[7,8],"finish_reason":"stop","stop_reason":"."}]}`},
		"two choices, without a [DONE]": {chat, `{"choices":[{"index":1,"delta":{"content":"B"}},{"index":0,"delta":{"content":"A"}}]}
			{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
			{"choices":[{"index":1,"delta":{},"finish_reason":"length"}]}`, `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"A"},"finish_reason":"stop"},{"index":1,"message":{"role":"assistant","content":"B"},"finish_reason":"length"}]}`},
		"calls that come whole, without an index": {chat, `{"choices":[{"index":0,"delta":{"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]}}]}
			{"choices":[{"index":0,"delta":{"tool_calls":[{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\""}}]}}]}
			{"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"arguments":":1}"}}]},"finish_reason":"tool_calls"}]}
			[DONE]`, `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},
			{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]},"finish_reason":"tool_calls"}]}`},
		"OpenRouter's reasoning": {chat, `{"choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":"I ","reasoning_details":[{"type":"reasoning.text","text":"I ","format":"x-1","index":0}]}}]}
			{"choices":[{"index":0,"delta":{"content":"","reasoning":"see","reasoning_details":[{"type":"reasoning.text","text":"see","format":"x-1","index":0}]}}]}
			{"choices":[{"index":0,"delta":{"content":"Yes.","reasoning_details":[{"type":"reasoning.text","signature":"c2ln","format":"x-1","index":0}]},"finish_reason":"stop"}]}
			[DONE]`, `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Yes.","reasoning":"I see",
			"reasoning_details":[{"type":"reasoning.text","text":"I see","signature":"c2ln","format":"x-1","index":0}]},"finish_reason":"stop"}]}`},
		"Mistral's typed text": {chat, `{"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}
			{"choices":[{"index":0,"delta":{"content":"So."}}]}
			{"choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"I "}]}]}}]}
			{"choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"see."}]}]}}]}
			{"choices":[{"index":0,"delta":{"content":"Ye"}}]}
			{"choices":[{"index":0,"delta":{"content":"s."},"finish_reason":"stop"}]}
			[DONE]`, `{"object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"text","text":"So."},{"type":"thinking","thinking":[{"type":"text","text":"I see."}]},{"type":"text","text":"Yes."}]},"finish_reason":"stop"}]}`},
		"citations and audio": {chat, `{"citations":["https://a"],"choices":[{"index":0,"delta":{"content":"A","annotations":[{"type":"url_citation","url_citation":{"url":"https://a"}}],"audio":{"id":"au","data":"QQ","transcript":"A"}}}]}
			{"citations":["https://a"],"choices":[{"index":0,"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://b"}}],"audio":{"data":"Qg","transcript":"b","expires_at":9}},"finish_reason":"stop"}]}
			[DONE]`, `{"object":"chat.completion","citations":["https://a"],"choices":[{"index":0,"message":{"role":"assistant","content":"A","annotations":[{"type":"url_citation","url_citation":{"url":"https://a"}},
			{"type":"url_citation","url_citation":{"url":"https://b"}}],"audio":{"id":"au","data":"QQQg","transcript":"Ab","expires_at":9}},"finish_reason":"stop"}]}`},
		"a Claude's search, citations and what it edited": {messages, `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"c","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":9,"output_tokens":1,"service_tier":"standard"}}}
			{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}
			{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\": "}}
			{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"q\"}"}}
			{"type":"content_block_stop","index":0}
			{"type":"content_block_start","index":1,"content_block":{"type":"text","text":"","citations":[]}}
			{"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://a"}}}
			{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"A."}}
			{"type":"content_block_stop","index":1}
			{"type":"message_delta","delta":{"stop_reason":"stop_sequence","stop_sequence":"END","container":null},"usage":{"input_tokens":null,"output_tokens":5,"total_cost":0.5},"context_management":{"applied_edits":[]}}
			{"type":"message_stop"}`, `{"id":"msg_1","type":"message","role":"assistant","model":"c","content":[{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"q"}},
			{"type":"text","text":"A.","citations":[{"type":"web_search_result_location","url":"https://a"}]}],"stop_reason":"stop_sequence","stop_sequence":"END","container":null,
			"usage":{"input_tokens":9,"output_tokens":5,"service_tier":"standard","total_cost":0.5},"context_management":{"applied_edits":[]}}`},
		"a message without its last event": {messages, `{"type":"message_start","message":{"content":[],"stop_reason":null}}
			{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"A."}}
			{"type":"message_delta","delta":{"stop_reason":"end_turn"}}`, `{"content":[{"type":"text","text":"A."}],"stop_reason":"end_turn"}`},
		"a response whose last event leaves out the items": {
			responses, `{"type":"response.created","response":{"id":"resp_1","status":"in_progress","output":[]}}
			{"type":"response.output_item.done","output_index":1,"item":{"type":"message","id":"msg_1","content":[{"type":"output_text","text":"Hi"}]}}
			{"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}
			{"type":"response.incomplete","response":{"id":"resp_1","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[],"usage":{"total_tokens":7,"total_cost":0.25}}}`,
			`{"id":"resp_1","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"reasoning","id":"rs_1","summary":[]},{"type":"message","id":"msg_1","content":[{"type":"output_text","text":"Hi"}]}],"usage":{"total_tokens":7,"total_cost":0.25}}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			status, body, err := putTogether(t, tc.format, asEvents(tc.stream), 1<<20)
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, status)
			require.JSONEq(t, tc.want, body)
			for _, number := range regexp.MustCompile(`0\.\d+`).FindAllString(tc.want, -1) {
				require.Contains(t, body, number, "a price is what the provider wrote")
			}
		})
	}
}

// The last word of a reply is known when it comes. A connection can stay open after it.
func TestAStreamSaysWhenItsReplyHasEnded(t *testing.T) {
	for format, lines := range map[llmprotocol.WireFormat]string{
		llmprotocol.OpenAIChatV1: `{"choices":[{"index":0,"delta":{"content":"A"},"finish_reason":"stop"}]}
			{"choices":[],"usage":{"total_tokens":3}}
			[DONE]`,
		llmprotocol.AnthropicMessagesV1: `{"type":"message_start","message":{"content":[]}}
			{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}
			{"type":"message_stop"}`,
		llmprotocol.OpenAIResponsesV1: `{"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}
			{"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[]}}`,
	} {
		answer := NewBuiltinEngine().WholeAnswer(format)
		for line := range strings.Lines(lines) {
			require.False(t, answer.Ended(), "%s before %s", format, line)
			_, err := io.WriteString(answer, asEvents(line))
			require.NoError(t, err)
		}
		require.True(t, answer.Ended(), format)
	}
}

// asEvents writes each line as an event of a stream.
func asEvents(lines string) string {
	var stream strings.Builder
	for line := range strings.Lines(lines) {
		stream.WriteString(": keep-alive\n\ndata: " + strings.TrimSpace(line) + "\n\n")
	}
	return stream.String()
}

// An error that a provider writes into its stream has the status that it has for a
// request that doesn't stream. A stream that breaks off is no reply.
func TestAStreamThatFails(t *testing.T) {
	const chat, messages, responses = llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1
	for _, tc := range []struct {
		format       llmprotocol.WireFormat
		stream, want string
		status       int // 0 for one that broke off
	}{
		{chat, `{"choices":[{"index":0,"delta":{"content":"A"}}]}
			{"error":{"message":"out of memory","type":"server_error","code":500}}`, `{"error":{"message":"out of memory","type":"server_error","code":500}}`, 500},
		{chat, `{"error":{"message":"slow down","type":"rate_limit_error","code":"rate_limit_exceeded"}}
			{"choices":[],"usage":{"total_tokens":3}}
			[DONE]`, `{"error":{"message":"slow down","type":"rate_limit_error","code":"rate_limit_exceeded"}}`, 429},
		{chat, `{"object":"error","message":"too long","type":"BadRequestError","code":400}`, `{"error":{"object":"error","message":"too long","type":"BadRequestError","code":400}}`, 400},
		{messages, `{"type":"message_start","message":{"content":[]}}
			{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, `{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}`, 529},
		{responses, `{"type":"response.failed","response":{"id":"resp_1","status":"failed","error":{"code":"server_error","message":"Sorry."}}}`, `{"error":{"code":"server_error","message":"Sorry."}}`, 500},
		{responses, `{"type":"error","code":"invalid_prompt","message":"No."}`, `{"error":{"type":"error","code":"invalid_prompt","message":"No."}}`, 400},
		{chat, `{"choices":[{"index":0,"delta":{"content":"A"}}]}`, "", 0},
		{chat, ``, "", 0},
		{messages, `{"type":"message_start","message":{"content":[],"stop_reason":null}}
			{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}
			{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"A"}}`, "", 0},
		{responses, `{"type":"response.created","response":{"id":"resp_1","status":"in_progress","output":[]}}`, "", 0},
	} {
		status, body, err := putTogether(t, tc.format, asEvents(tc.stream), 1<<20)
		if tc.status == 0 {
			require.ErrorIs(t, err, io.ErrUnexpectedEOF, tc.stream)
			continue
		}
		require.NoError(t, err)
		require.Equal(t, tc.status, status, tc.stream)
		require.JSONEq(t, tc.want, body)
	}
	_, _, err := putTogether(t, chat, "data: no JSON\n\n", 1<<20)
	require.Error(t, err)
	require.Nil(t, NewBuiltinEngine().WholeAnswer(llmprotocol.OpenAIImagesV1))
}

// The request is the same but for how its answer comes.
func TestAskForStream(t *testing.T) {
	require.JSONEq(t, `{"model":"m","n":2,"stream":true,"stream_options":{"include_usage":true}}`, string(AskForStream(llmprotocol.OpenAIChatV1, []byte(`{"model":"m","stream":false,"stream_options":null,"n":2}`))))
	require.JSONEq(t, `{"model":"m","stream":true}`, string(AskForStream(llmprotocol.AnthropicMessagesV1, []byte(`{"model":"m"}`))))
	require.JSONEq(t, `{"model":"m","stream":true}`, string(AskForStream(llmprotocol.OpenAIResponsesV1, []byte(`{"model":"m","stream":false}`))))
}

// A long answer comes in tens of thousands of pieces, and putting them together has to
// cost what they weigh, not that times their number.
func BenchmarkWholeAnswer(b *testing.B) {
	var stream strings.Builder
	for range 20000 {
		stream.WriteString(`data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":" token"},"finish_reason":null}]}` + "\n\n")
	}
	stream.WriteString(`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n")
	b.SetBytes(int64(stream.Len()))
	for b.Loop() {
		answer := NewBuiltinEngine().WholeAnswer(llmprotocol.OpenAIChatV1)
		_, _ = io.WriteString(answer, stream.String())
		if _, body, err := answer.Whole(); err != nil || len(body) < 100000 {
			b.Fatal(err)
		}
	}
}
