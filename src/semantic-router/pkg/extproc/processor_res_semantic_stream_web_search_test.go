package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// searchReply is the answer of a Responses backend that runs its hosted web
// search: the events it streams, and the output it completes with.
type searchReply struct {
	events   strings.Builder
	sequence int
	output   []string // each item as its done event has it
}

func newSearchReply() *searchReply {
	reply := &searchReply{}
	reply.event("response.created", `"response":{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"in_progress","output":[]}`)
	return reply
}

func (reply *searchReply) event(name, format string, args ...any) {
	fmt.Fprintf(&reply.events, "event: %s\ndata: {\"type\":%q,\"sequence_number\":%d,%s}\n\n", name, name, reply.sequence, fmt.Sprintf(format, args...))
	reply.sequence++
}

// start opens the next output item and returns its index.
func (reply *searchReply) start(item string) int {
	index := len(reply.output)
	reply.output = append(reply.output, "")
	reply.event("response.output_item.added", `"output_index":%d,"item":%s`, index, item)
	return index
}

func (reply *searchReply) finish(index int, item string) {
	reply.output[index] = item
	reply.event("response.output_item.done", `"output_index":%d,"item":%s`, index, item)
}

// startSearch opens a search the way OpenAI streams one: without its action,
// and with its progress.
func (reply *searchReply) startSearch(id string) int {
	index := reply.start(fmt.Sprintf(`{"type":"web_search_call","id":%q,"status":"in_progress"}`, id))
	for _, progress := range []string{"in_progress", "searching"} {
		reply.event("response.web_search_call."+progress, `"output_index":%d,"item_id":%q`, index, id)
	}
	return index
}

func (reply *searchReply) startText() int {
	index := reply.start(`{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}`)
	reply.event("response.content_part.added", `"output_index":%d,"item_id":"msg_1","content_index":0,"part":{"type":"output_text","text":"","annotations":[]}`, index)
	return index
}

func (reply *searchReply) finishText(index int) {
	part := fmt.Sprintf(`{"type":"output_text","text":%q,"annotations":[]}`, searchAnswerText)
	reply.event("response.output_text.delta", `"output_index":%d,"item_id":"msg_1","content_index":0,"delta":%q`, index, searchAnswerText)
	reply.event("response.output_text.done", `"output_index":%d,"item_id":"msg_1","content_index":0,"text":%q`, index, searchAnswerText)
	reply.event("response.content_part.done", `"output_index":%d,"item_id":"msg_1","content_index":0,"part":%s`, index, part)
	reply.finish(index, `{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[`+part+`]}`)
}

// items is the output as a JSON array.
func (reply *searchReply) items() string {
	return "[" + strings.Join(reply.output, ",") + "]"
}

// object is the same answer as the backend sends it when it does not stream.
func (reply *searchReply) object() string {
	return `{"id":"resp_1","object":"response","created_at":1,"model":"m","status":"completed","output":` + reply.items() +
		`,"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`
}

func (reply *searchReply) stream() string {
	reply.event("response.completed", `"response":%s`, reply.object())
	return reply.events.String()
}

// kernelReply searches once, lists the source it found, and answers.
func kernelReply() *searchReply {
	reply := newSearchReply()
	reply.finish(reply.startSearch("ws_search_1"), searchCallSources)
	reply.finishText(reply.startText())
	return reply
}

// searchBackendConfig is guardCacheConfig with a Responses backend that runs
// hosted tools, and without its guard unless guarded. That guard holds every
// streamed answer until it has read it.
func searchBackendConfig(t *testing.T, guarded bool) *config.RouterConfig {
	t.Helper()
	replace := func(document, old, replacement string) string {
		require.Equal(t, 1, strings.Count(document, old), old)
		return strings.Replace(document, old, replacement, 1)
	}
	document := replace(guardCacheConfig, "api_format: openai\n", "api_format: responses\n      capabilities: [chat, tools, streaming, server_tools]\n")
	document = replace(document, "provider: vllm\n", "provider: openai-compatible\n")
	if !guarded {
		start, end := strings.Index(document, "          - type: response_guard\n"), strings.Index(document, "entrypoints:\n")
		require.True(t, 0 < start && start < end)
		require.Equal(t, 1, strings.Count(document[start:end], "- type: "), "the guard is the last plugin")
		document = document[:start] + document[end:]
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	return cfg
}

// searchReplyRead is a reply to a client: what it says of itself, its output
// items or content blocks as a JSON array, and what the backend was sent.
type searchReplyRead struct {
	id, content string
	cached      bool
	held        bool // the Router sent nothing before it had the whole answer
	sent        string
}

// sendSearch sends a request of format, which the backend answers with
// upstream when the Router asks it. An answer cut short fails the test.
func sendSearch(t *testing.T, engine routing.Engine, format llmprotocol.WireFormat, method, path, body, contentType, upstream string) searchReplyRead {
	t.Helper()
	request := guardCacheRequest(format, "", false)()
	request.Header[0].Value, request.Header[1].Value, request.Body = method, path, []byte(body)
	plan, err := engine.Plan(t.Context(), request)
	require.NoError(t, err)
	t.Cleanup(func() { plan.Finish(nil) })
	var read searchReplyRead
	out := plan.Immediate
	if out == nil {
		read.sent = string(plan.Call.Request.Body)
		out, err = engine.Respond(t.Context(), plan, &routing.UpstreamResponse{
			Status: http.StatusOK, Header: routing.Header{{Name: "content-type", Value: contentType}}, Body: strings.NewReader(upstream),
		})
		require.NoError(t, err)
		read.held = out.Stream == nil
	}
	read.cached = out.Header.Get(headers.VSRResponsePath) == headers.ResponsePathCache
	reply := drainResponse(t, out)
	require.Equal(t, http.StatusOK, out.Status, reply)

	object := gjson.Parse(reply)
	streamed := strings.HasPrefix(reply, "event: ")
	if format == llmprotocol.AnthropicMessagesV1 {
		if streamed {
			read.id, read.content = readMessagesStream(t, reply)
			return read
		}
		require.Equal(t, "end_turn", object.Get("stop_reason").String(), reply)
		read.id, read.content = object.Get("id").String(), object.Get("content").Raw
		return read
	}
	if streamed {
		events := sseData(t, []byte(reply))
		last, err := json.Marshal(events[len(events)-1])
		require.NoError(t, err)
		require.Equal(t, "response.completed", gjson.GetBytes(last, "type").String(), reply)
		object = gjson.GetBytes(last, "response")
		// Each item's own done event has it as the completed answer lists it.
		var done []string
		for _, event := range events {
			if event["type"] == "response.output_item.done" {
				item, err := json.Marshal(event["item"])
				require.NoError(t, err)
				done = append(done, string(item))
			}
		}
		require.JSONEq(t, object.Get("output").Raw, "["+strings.Join(done, ",")+"]")
	}
	require.Equal(t, "completed", object.Get("status").String(), reply)
	read.id, read.content = object.Get("id").String(), object.Get("output").Raw
	return read
}

// readMessagesStream reads a Messages stream to its end and returns the
// message's ID and its content blocks, each with the input and text its deltas
// add.
func readMessagesStream(t *testing.T, body string) (string, string) {
	t.Helper()
	id, stopReason, open := "", "", false
	var blocks []map[string]any
	events := sseData(t, []byte(body))
	for index, event := range events {
		switch event["type"] {
		case "message_start":
			id = event["message"].(map[string]any)["id"].(string)
		case "content_block_start":
			require.False(t, open, body)
			blocks, open = append(blocks, event["content_block"].(map[string]any)), true
		case "content_block_delta":
			require.True(t, open, body)
			block, delta := blocks[len(blocks)-1], event["delta"].(map[string]any)
			switch delta["type"] {
			case "text_delta":
				block["text"] = block["text"].(string) + delta["text"].(string)
			case "input_json_delta":
				require.Empty(t, block["input"], body)
				var input map[string]any
				require.NoError(t, json.Unmarshal([]byte(delta["partial_json"].(string)), &input))
				block["input"] = input
			default:
				t.Fatalf("unexpected delta in %s", body)
			}
		case "content_block_stop":
			require.True(t, open, body)
			open = false
		case "message_delta":
			stopReason, _ = event["delta"].(map[string]any)["stop_reason"].(string)
		case "message_stop":
			require.Equal(t, len(events)-1, index, body)
			require.Equal(t, "end_turn", stopReason, body)
			content, err := json.Marshal(blocks)
			require.NoError(t, err)
			return id, string(content)
		}
	}
	t.Fatalf("the Messages stream has no end: %s", body)
	return "", ""
}

// The Router answers from the answer it rebuilt of a stream when it repeats it
// from the cache, returns it by its ID, continues it in the next turn or writes
// a note into it, whether or not it held the stream. Each has the hosted search
// as the backend completed it, in the client's own form, as the same answer has
// that does not stream.
func TestRebuiltStreamKeepsTheHostedWebSearch(t *testing.T) {
	const responses, messages = llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1
	const prompt = "__guarded__ which kernel?"
	backend := kernelReply()
	object, stream := backend.object(), backend.stream()
	content := func(format llmprotocol.WireFormat, text string) string {
		if format == responses {
			return strings.Replace(backend.items(), searchAnswerText, text, 1)
		}
		id := llmprotocol.TranslatedAnthropicSearchPrefix + "search_1"
		return fmt.Sprintf(`[{"type":"server_tool_use","id":%[1]q,"name":"web_search","input":{"query":"latest stable Linux kernel"}},`+
			`{"type":"web_search_tool_result","tool_use_id":%[1]q,"content":[{"type":"web_search_result","title":"https://www.kernel.org/","url":"https://www.kernel.org/","encrypted_content":""}]},`+
			`{"type":"text","text":"%[2]s"}]`, id, text)
	}
	const noted = responseGuardNote + `\n\n` + searchAnswerText

	for _, mode := range []string{"extproc", "sessions"} {
		for _, guarded := range []bool{true, false} {
			for _, format := range []llmprotocol.WireFormat{responses, messages} {
				t.Run(fmt.Sprintf("%s/guarded=%t/%s", mode, guarded, format), func(t *testing.T) {
					engineFor := looperAdapters[mode]
					require.NotNil(t, engineFor, "no gateway mode %q", mode)
					engine := engineFor(newParityRouter(t, searchBackendConfig(t, guarded)))
					ask := func(t *testing.T, prompt, previous string, streamed bool) searchReplyRead {
						t.Helper()
						path, body := "/v1/messages", claudeCodeSearchTurn(prompt, streamed)
						if format == responses {
							path = "/v1/responses"
							body = fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"store":true,%s"tools":[{"type":"web_search"}],"input":%q}`, streamed, previous, prompt)
						}
						if streamed {
							return sendSearch(t, engine, format, http.MethodPost, path, body, "text/event-stream", stream)
						}
						return sendSearch(t, engine, format, http.MethodPost, path, body, "application/json", object)
					}
					// The controls: the answer that does not stream, and the
					// stream as the backend sent it.
					buffered := ask(t, prompt+" unstreamed", "", false)
					require.JSONEq(t, content(format, searchAnswerText), buffered.content)
					live := ask(t, prompt, "", true)
					require.False(t, live.cached)
					require.Equal(t, guarded, live.held)
					require.JSONEq(t, content(format, searchAnswerText), live.content)

					t.Run("cached", func(t *testing.T) {
						again := ask(t, prompt, "", true)
						require.True(t, again.cached)
						// Any cached Responses message gets a new ID.
						if id := gjson.Get(again.content, `#(type=="message").id`).String(); id != "" {
							again.content = strings.Replace(again.content, id, "msg_1", 1)
						}
						require.JSONEq(t, content(format, searchAnswerText), again.content)
					})
					if guarded {
						t.Run("noted", func(t *testing.T) {
							answer := ask(t, "__note__ "+prompt, "", true)
							require.False(t, answer.cached)
							require.JSONEq(t, content(format, noted), answer.content)
						})
					}
					if format != responses {
						return
					}
					t.Run("stored", func(t *testing.T) {
						stored := sendSearch(t, engine, format, http.MethodGet, "/v1/responses/"+live.id, "", "", "")
						require.Empty(t, stored.sent)
						require.Equal(t, live.id, stored.id)
						require.JSONEq(t, content(format, searchAnswerText), stored.content)
					})
					t.Run("continued", func(t *testing.T) {
						next := ask(t, prompt+" and before?", fmt.Sprintf(`"previous_response_id":%q,`, live.id), true)
						require.JSONEq(t, searchCallSources, gjson.Get(next.sent, `input.#(type=="web_search_call")`).Raw, next.sent)
					})
				})
			}
		}
	}
}

// anthropicSearchReply is the answer of a Messages backend that searched.
func anthropicSearchReply(stream bool) string {
	recorder := httptest.NewRecorder()
	writeAnthropicSearchAnswer(recorder, httptest.NewRequest(http.MethodPost, "/v1/messages", nil),
		map[string]any{"stream": stream, "tools": []any{map[string]any{"type": "web_search_20250305"}}})
	return recorder.Body.String()
}

// observedAnswer is the answer the Router rebuilds of a stream in format, from
// the events its decoder hands on.
func observedAnswer(t *testing.T, format llmprotocol.WireFormat, stream string) *llmprotocol.Response {
	t.Helper()
	decoder, err := protocolcodec.NewBuiltinEngine().NewStream(format, format, llmprotocol.StreamContext{Context: t.Context(), Source: format, Target: format})
	require.NoError(t, err)
	state := &semanticResponseStreamState{usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable}, items: make(map[int]*semanticStreamItem)}
	_, events, _, err := decoder.Push([]byte(stream))
	require.NoError(t, err)
	state.observe(events)
	_, events, _, err = decoder.Finalize(nil)
	require.NoError(t, err)
	state.observe(events)
	rebuilt, err := state.response()
	require.NoError(t, err)
	return rebuilt
}

// Whatever a search did and however its events mix with those of other items,
// the rebuilt answer has the content of the same answer that does not stream,
// and both read the same to a Responses and to a Messages client. A Messages
// backend's search is compared for a Messages client: the rebuilt answer keeps
// its result apart from its call, and a Responses client gets no sources.
func TestRebuiltWebSearchMatchesTheBufferedAnswer(t *testing.T) {
	search := func(id, status, action string) string {
		return fmt.Sprintf(`{"type":"web_search_call","id":%q,"status":%q%s}`, id, status, action)
	}
	queried := func(query string) string {
		return fmt.Sprintf(`,"action":{"type":"search","query":%q}`, query)
	}
	// one searches as item says, then answers.
	one := func(item string) func(*searchReply) {
		return func(reply *searchReply) {
			reply.finish(reply.startSearch("ws_1"), item)
			reply.finishText(reply.startText())
		}
	}
	responsesReplies := map[string]func(*searchReply){
		"one search":           one(search("ws_1", "completed", queried("kernel"))),
		"several queries":      one(search("ws_1", "completed", `,"action":{"type":"search","queries":["kernel","linux"]}`)),
		"an opened page":       one(search("ws_1", "completed", `,"action":{"type":"open_page","url":"https://www.kernel.org/"}`)),
		"a text found in one":  one(search("ws_1", "completed", `,"action":{"type":"find_in_page","url":"https://www.kernel.org/","pattern":"stable"}`)),
		"a failed search":      one(search("ws_1", "failed", queried("kernel"))),
		"failed with no query": one(search("ws_1", "failed", "")),
		"two searches": func(reply *searchReply) {
			reply.finish(reply.startSearch("ws_1"), search("ws_1", "completed", queried("kernel")))
			reply.finish(reply.startSearch("ws_2"), search("ws_2", "failed", queried("release date")))
			reply.finishText(reply.startText())
		},
		"the second search done first": func(reply *searchReply) {
			first, second := reply.startSearch("ws_1"), reply.startSearch("ws_2")
			reply.finish(second, search("ws_2", "completed", queried("release date")))
			reply.finish(first, search("ws_1", "completed", queried("kernel")))
			reply.finishText(reply.startText())
		},
		"done after the text": func(reply *searchReply) {
			first := reply.startSearch("ws_1")
			reply.finishText(reply.startText())
			reply.finish(first, search("ws_1", "completed", queried("kernel")))
		},
		"after the text": func(reply *searchReply) {
			reply.finishText(reply.startText())
			reply.finish(reply.startSearch("ws_1"), search("ws_1", "completed", queried("kernel")))
		},
		"nothing but a search": func(reply *searchReply) {
			reply.finish(reply.startSearch("ws_1"), search("ws_1", "completed", queried("kernel")))
		},
	}
	type wire struct {
		format         llmprotocol.WireFormat
		object, stream string
		searches       int
		content        map[llmprotocol.WireFormat]string // where each client's encoding has it
	}
	replies := map[string]wire{}
	for name, send := range responsesReplies {
		reply := newSearchReply()
		send(reply)
		object := reply.object()
		replies[name] = wire{
			format: llmprotocol.OpenAIResponsesV1, object: object, stream: reply.stream(), searches: strings.Count(object, "web_search_call"),
			content: map[llmprotocol.WireFormat]string{llmprotocol.OpenAIResponsesV1: "output", llmprotocol.AnthropicMessagesV1: "content"},
		}
	}
	replies["a Messages backend's search"] = wire{
		format: llmprotocol.AnthropicMessagesV1, searches: 2,
		object: anthropicSearchReply(false), stream: anthropicSearchReply(true),
		content: map[llmprotocol.WireFormat]string{llmprotocol.AnthropicMessagesV1: "content"},
	}

	engine := protocolcodec.NewBuiltinEngine()
	for name, reply := range replies {
		t.Run(name, func(t *testing.T) {
			buffered, _, _, err := engine.DecodeResponse(reply.format, []byte(reply.object))
			require.NoError(t, err)
			rebuilt := observedAnswer(t, reply.format, reply.stream)

			searches := func(response *llmprotocol.Response) (found []llmprotocol.Content) {
				for _, item := range response.Output {
					found = append(found, slices.DeleteFunc(slices.Clone(item.Content), func(content llmprotocol.Content) bool {
						return content.Kind != llmprotocol.ContentServerTool
					})...)
				}
				return found
			}
			want, got := searches(&buffered), searches(rebuilt)
			require.Len(t, want, reply.searches)
			require.Len(t, got, reply.searches)
			for index := range want {
				require.JSONEq(t, string(want[index].Raw), string(got[index].Raw))
				require.Equal(t, want[index].ServerToolFormat(), got[index].ServerToolFormat())
			}
			for client, content := range reply.content {
				wanted, err := engine.EncodeResponse(client, buffered, llmprotocol.Envelope{})
				require.NoError(t, err)
				encoded, err := engine.EncodeResponse(client, *rebuilt, llmprotocol.Envelope{})
				require.NoError(t, err, client)
				require.JSONEq(t, gjson.GetBytes(wanted.Body, content).Raw, gjson.GetBytes(encoded.Body, content).Raw, client)
			}
		})
	}
}

// A search stays as it started when its completion has nothing to say of it,
// as an Anthropic block's never does, and an item that never had one is empty.
// What is kept is a copy, in the format it came in.
func TestSemanticStreamKeepsTheLastServerToolContent(t *testing.T) {
	block := func(kind llmprotocol.ContentKind, format llmprotocol.WireFormat, raw string) *llmprotocol.Content {
		return &llmprotocol.Content{Kind: kind, Raw: json.RawMessage(raw), RawFormat: format}
	}
	search := func(raw string) *llmprotocol.Content {
		return block(llmprotocol.ContentServerTool, llmprotocol.OpenAIResponsesV1, raw)
	}
	started, done := search(searchCallStarted), search(searchCallItem)
	use := block(llmprotocol.ContentServerTool, llmprotocol.AnthropicMessagesV1,
		`{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"latest stable Linux kernel"}}`)
	for name, test := range map[string]struct {
		started, done, want *llmprotocol.Content
	}{
		"the completed item":          {started: started, done: done, want: done},
		"started without a status":    {started: search(`{"type":"web_search_call","id":"ws_search_1"}`), done: done, want: done},
		"completed in its own format": {started: started, done: use, want: use},
		"completed without content":   {started: started, want: started},
		"completed without an item":   {started: started, done: search(""), want: started},
		"completed as another kind":   {started: started, done: block(llmprotocol.ContentText, llmprotocol.OpenAIResponsesV1, "[]"), want: started},
		"only in its completion":      {done: done, want: done},
		"never":                       {started: search("")},
	} {
		t.Run(name, func(t *testing.T) {
			// The events own their content: what they held is overwritten
			// once they were read.
			sent := func(content *llmprotocol.Content) *llmprotocol.Content {
				if content == nil {
					return nil
				}
				return block(content.Kind, content.RawFormat, string(content.Raw))
			}
			events := []llmprotocol.Event{
				{Type: llmprotocol.EventOutputItemStarted, Role: llmprotocol.RoleAssistant, Content: sent(test.started)},
				{Type: llmprotocol.EventOutputItemCompleted, Content: sent(test.done)},
				{Type: llmprotocol.EventResponseCompleted},
			}
			state := &semanticResponseStreamState{items: make(map[int]*semanticStreamItem)}
			state.observe(events)
			for _, event := range events {
				if event.Content != nil {
					for index := range event.Content.Raw {
						event.Content.Raw[index] = 'x'
					}
					*event.Content = llmprotocol.Content{}
				}
			}
			response, err := state.response()
			if test.want == nil {
				require.ErrorContains(t, err, "output item is empty")
				return
			}
			require.NoError(t, err)
			require.Equal(t, []llmprotocol.Content{*test.want}, response.Output[0].Content)
		})
	}
}
