package protocolcodec

import (
	"slices"
	"strings"
	"testing"

	"github.com/tidwall/gjson"
)

// chatSent is a chunk as a client got it: its calls' ids, what else its delta
// holds, its finish reason and whether it counts tokens.
type chatSent struct{ calls, rest, finish, usage string }

func chatChunksSent(t *testing.T, sent string) []chatSent {
	t.Helper()
	var chunks []chatSent
	for _, frame := range strings.Split(strings.TrimSpace(sent), "\n\n") {
		data, ok := strings.CutPrefix(frame, "data: ")
		if !ok || data == "[DONE]" {
			chunks = append(chunks, chatSent{rest: frame})
			continue
		}
		if !gjson.Valid(data) {
			t.Fatalf("no JSON: %s", data)
		}
		for _, choice := range gjson.Get(data, "choices").Array() {
			var calls, rest []string
			for _, call := range choice.Get("delta.tool_calls").Array() {
				calls = append(calls, choice.Get("index").Raw+"/"+call.Get("index").Raw+" "+call.Get("id").String())
			}
			choice.Get("delta").ForEach(func(name, _ gjson.Result) bool {
				if name.String() != "tool_calls" {
					rest = append(rest, name.String())
				}
				return true
			})
			slices.Sort(rest)
			chunks = append(chunks, chatSent{strings.Join(calls, ","), strings.Join(rest, ","), choice.Get("finish_reason").String(), gjson.Get(data, "usage").Raw})
		}
	}
	return chunks
}

// Mistral streams all calls of a turn in one chunk, with the finish reason and
// the usage, and a client that reads the first call of a chunk alone never
// makes the others. Each call gets a chunk of its own, as from OpenAI.
func TestChatPublicStreamSendsOneCallPerChunk(t *testing.T) {
	const usage = `{"prompt_tokens":9531,"total_tokens":9634,"completion_tokens":103}`
	call := func(index, id string) string {
		return `{"id":"` + id + `","type":"function","function":{"name":"run_command","arguments":"{\"CommandLine\": \"ls\"}"},"index":` + index + `}`
	}
	chunk := func(finish, delta string, more ...string) string {
		return `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"mistral-large","choices":[{"index":0,"delta":{` + delta +
			`},"finish_reason":` + finish + `}]` + strings.Join(more, "") + "}\n\n"
	}
	two := `"tool_calls":[` + call("0", "a") + "," + call("1", "b") + "]"
	for name, test := range map[string]struct {
		frames []string
		count  bool  // the client asked for usage
		limit  int64 // the output limit the backend got
		want   []chatSent
	}{
		"as Mistral sends them": {
			frames: []string{chunk(`"tool_calls"`, two, `,"usage":`+usage)}, count: true,
			want: []chatSent{{"0/0 a", "", "", "null"}, {"0/1 b", "", "tool_calls", usage}},
		},
		"for a client that asked for no usage": {
			frames: []string{chunk(`"tool_calls"`, two, `,"usage":`+usage)},
			want:   []chatSent{{"0/0 a", "", "", ""}, {"0/1 b", "", "tool_calls", ""}},
		},
		"what else the delta holds goes first": {
			frames: []string{chunk("null", `"role":"assistant","reasoning_content":"Look.",`+strings.Replace(two, "]", ","+call("2", "c")+"]", 1))},
			want:   []chatSent{{"0/0 a", "reasoning_content,role", "", ""}, {"0/1 b", "", "", ""}, {"0/2 c", "", "", ""}},
		},
		"the output limit ends the last": {
			frames: []string{chunk(`"tool_calls"`, two, `,"usage":`+usage)}, count: true, limit: 103,
			want: []chatSent{{"0/0 a", "", "", "null"}, {"0/1 b", "", "length", usage}},
		},
		"a comment and the end after it": {
			frames: []string{chunk("null", two), ": keep-alive\n\n", chunk(`"tool_calls"`, ""), "data: [DONE]\n\n"},
			want:   []chatSent{{"0/0 a", "", "", ""}, {"0/1 b", "", "", ""}, {rest: ": keep-alive"}, {"", "", "tool_calls", ""}, {rest: "data: [DONE]"}},
		},
		"two answers": {
			frames: []string{`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{` + two +
				`},"finish_reason":null},{"index":1,"delta":{` + two + `},"finish_reason":"tool_calls"}]}` + "\n\n"},
			want: []chatSent{{"0/0 a", "", "", ""}, {"1/0 a", "", "", ""}, {"0/1 b", "", "", ""}, {"1/1 b", "", "tool_calls", ""}},
		},
	} {
		t.Run(name, func(t *testing.T) {
			filter := NewChatPublicStreamFilter(1<<20, test.count)
			filter.outputLimit = test.limit
			var sent strings.Builder
			for _, frame := range test.frames {
				out, err := filter.Push([]byte(frame))
				if err != nil {
					t.Fatal(err)
				}
				sent.Write(out)
			}
			out, err := filter.Finalize()
			if err != nil {
				t.Fatal(err)
			}
			sent.Write(out)
			if got := chatChunksSent(t, sent.String()); !slices.Equal(got, test.want) {
				t.Fatalf("sent %q\nwant %q\n%s", got, test.want, sent.String())
			}
		})
	}
}

// With an output limit and the usage in a later chunk, the last call waits for
// it, since that says how the answer ends, and the first doesn't.
func TestChatPublicStreamHoldsTheLastCallAlone(t *testing.T) {
	filter := NewChatPublicStreamFilter(1<<20, true)
	filter.outputLimit = 50
	calls := chatToolFrame(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},{"index":1,"id":"b","type":"function","function":{"name":"f","arguments":"{}"}}`)
	first, err := filter.Push([]byte("data: " + strings.Replace(calls, `"finish_reason":null`, `"finish_reason":"tool_calls"`, 1) + "\n\n"))
	if err != nil {
		t.Fatal(err)
	}
	if got := chatChunksSent(t, string(first)); len(got) != 1 || got[0].calls != "0/0 a" || got[0].finish != "" {
		t.Fatalf("before the usage: %q", got)
	}
	rest, err := filter.Push([]byte(`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":9,"completion_tokens":50,"total_tokens":59}}` + "\n\n"))
	if err != nil {
		t.Fatal(err)
	}
	if got := chatChunksSent(t, string(rest)); len(got) != 1 || got[0].calls != "0/1 b" || got[0].finish != "length" {
		t.Fatalf("after it: %q", got)
	}
}
