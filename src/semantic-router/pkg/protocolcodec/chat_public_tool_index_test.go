package protocolcodec

import (
	"slices"
	"strings"
	"testing"

	"github.com/tidwall/gjson"
)

// Gemini streams a tool call whole and without "index". OpenAI's Python SDK
// raises on such a delta and its JavaScript SDK throws, so a Chat client gets the
// position the Router reads the call under, and every other byte of the call.
func TestChatPublicStreamNumbersCallsWithoutAnIndex(t *testing.T) {
	const signed = `"extra_content":{"google":{"thought_signature":"Eq+/="}}`
	call := func(id, more string) string {
		return `{"id":"` + id + `","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}` + more + `}`
	}
	for name, test := range map[string]struct {
		frames []string
		want   []int64
	}{
		"one call a chunk":         {[]string{chatToolFrame(call("a", ","+signed)), chatToolFrame(call("b", ""))}, []int64{0, 1}},
		"two in a chunk":           {[]string{chatToolFrame(call("a", "") + "," + call("b", ""))}, []int64{0, 1}},
		"an index of null":         {[]string{chatToolFrame(call("a", `,"index":null`))}, []int64{0}},
		"a call that has its own":  {[]string{chatToolFrame(call("a", `,"index":0`) + "," + call("b", ""))}, []int64{0, 1}},
		"a fragment without an id": {[]string{chatToolFrame(call("a", "")), chatToolFrame(`{"function":{"arguments":" "}}`)}, []int64{0, 0}},
	} {
		t.Run(name, func(t *testing.T) {
			filter := NewChatPublicStreamFilter(1<<20, true)
			filter.SetToolCallIDMapper(func(id string) string { return "short-" + id })
			var got []int64
			var sent strings.Builder
			for _, frame := range test.frames {
				out, err := filter.Push([]byte("data: " + frame + "\n\n"))
				if err != nil {
					t.Fatal(err)
				}
				sent.Write(out)
				for _, data := range strings.Split(strings.TrimSpace(string(out)), "\n\n") {
					for _, delta := range gjson.Get(strings.TrimPrefix(data, "data: "), "choices.0.delta.tool_calls").Array() {
						if index := delta.Get("index"); index.Type != gjson.Number {
							t.Fatalf("a call without a number: %s", delta.Raw)
						}
						got = append(got, delta.Get("index").Int())
					}
				}
			}
			if !slices.Equal(got, test.want) {
				t.Fatalf("indexes = %v, want %v: %s", got, test.want, sent.String())
			}
			if strings.Contains(test.frames[0], signed) && !strings.Contains(sent.String(), signed) || !strings.Contains(sent.String(), `"id":"short-a"`) {
				t.Fatalf("the call lost something: %s", sent.String())
			}
		})
	}
}

// A provider that numbers its calls gets its bytes through as they are.
func TestChatPublicStreamKeepsTheBytesOfNumberedCalls(t *testing.T) {
	frame := "data: " + chatToolFrame(`{"index":1, "id":"a","type":"function","function":{"name":"f","arguments":""}}`) + "\n\n"
	frame = strings.Replace(frame, `"finish_reason":null}]`, `"finish_reason":null}],"usage":null`, 1)
	out, err := NewChatPublicStreamFilter(1<<20, true).Push([]byte(frame))
	if err != nil || string(out) != frame {
		t.Fatalf("sent %q for %q, error %v", out, frame, err)
	}
}
