package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func chatChunkDifferentialBodies() []string {
	base := `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}`
	withUsage := `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`
	return []string{
		base,
		withUsage,
		`{"id":"c","choices":[{"index":0,"delta":{"role":"assistant","content":"hi","reasoning":"think"},"finish_reason":null}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":"\u00e9\ud83d\ude00\\n"},"finish_reason":null}]}`,
		`{"id":"c","object":"chat.completion.chunk","extra":1,"choices":[{"index":0,"delta":{"content":"x"},"unknown":{"a":[1,2]}}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":"x"}}],"usage":{"input_tokens":5,"output_tokens":6}}`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}],"choices":[]}`,
		`{"id":"c","ID":"d"}`,
		`{"id":"c","created":"not-a-number"}`,
		`{"id":"c","choices":"not-an-array"}`,
		`{"id":"c",}`,
		`{"id":"c"} {}`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":"\ud800"}}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":42}}]}`,
		`{"id":"c","moderation":null,"prompt_token_ids":[1,2,3],"choices":[]}`,
		`null`,
		`[]`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]} `,
		"",
		`{"id":"c","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null},{"index":1,"delta":{}}]}`,
		`{"id":"c","choices":[{"index":-1,"delta":{}}]}`,
		`{"id":"c","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}],"metrics":{"ttft":1}}`,
	}
}

// chatChunkMutationBodies truncates and extends one clean chunk so the
// differential corpus also covers the scanner's error paths.
func chatChunkMutationBodies() []string {
	const base = `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}`
	bodies := make([]string, 0, len(base)+4)
	for end := 0; end <= len(base); end++ {
		bodies = append(bodies, base[:end])
	}
	for _, suffix := range []string{" ", "x", "{}", "1"} {
		bodies = append(bodies, base+suffix)
	}
	return bodies
}

func assertChatChunkDecodeMatchesReference(t *testing.T, body []byte) {
	t.Helper()
	policy := llmprotocol.DefaultPolicy()
	var reference, got chatChunkWire
	refCanonical, refDropped, referenceErr := decodeProviderJSONCanonical(body, &reference, policy, true, aliasChatUsageCounters)
	gotCanonical, gotDropped, gotErr := decodeChatProviderWire(body, &got, policy)
	if (referenceErr == nil) != (gotErr == nil) {
		t.Fatalf("err mismatch: reference=%v got=%v body=%s", referenceErr, gotErr, body)
	}
	if referenceErr != nil && referenceErr.Error() != gotErr.Error() {
		t.Fatalf("err text mismatch:\nref=%v\ngot=%v", referenceErr, gotErr)
	}
	if !bytes.Equal(refCanonical, gotCanonical) {
		t.Fatalf("canonical mismatch:\nref=%s\ngot=%s", refCanonical, gotCanonical)
	}
	if !reflect.DeepEqual(refDropped, gotDropped) {
		t.Fatalf("dropped mismatch: ref=%v got=%v", refDropped, gotDropped)
	}
	if !reflect.DeepEqual(reference, got) {
		refJSON, _ := json.Marshal(reference)
		gotJSON, _ := json.Marshal(got)
		t.Fatalf("value mismatch:\nref=%s\ngot=%s", refJSON, gotJSON)
	}
}

// TestChatChunkSinglePassMatchesReference is the fast path's differential
// oracle: for every body the fast path must return exactly what the two-pass
// implementation returns (canonical bytes, dropped fields, error and value).
func TestChatChunkSinglePassMatchesReference(t *testing.T) {
	bodies := append(chatChunkDifferentialBodies(), chatChunkMutationBodies()...)
	for index, body := range bodies {
		t.Run(fmt.Sprintf("case-%d", index), func(t *testing.T) {
			assertChatChunkDecodeMatchesReference(t, []byte(body))
		})
	}
}

// FuzzChatChunkSinglePassMatchesReference keeps the same oracle for arbitrary
// bodies, including unknown fields, usage aliases and malformed JSON.
func FuzzChatChunkSinglePassMatchesReference(f *testing.F) {
	for _, body := range chatChunkDifferentialBodies() {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		if len(body) > 64<<10 {
			t.Skip()
		}
		assertChatChunkDecodeMatchesReference(t, body)
	})
}

// TestChatChunkSinglePassDeclinesCasesItCannotHandle pins the fallback
// boundary: these bodies must go through the existing tolerant path.
func TestChatChunkSinglePassDeclinesCasesItCannotHandle(t *testing.T) {
	tests := []struct {
		name string
		body string
	}{
		{name: "unknown field", body: `{"id":"c","extra":1}`},
		{name: "nested unknown field", body: `{"id":"c","choices":[{"index":0,"delta":{"content":"x","vendor":"v"}}]}`},
		{name: "usage alias", body: `{"id":"c","choices":[],"usage":{"input_tokens":5,"output_tokens":6}}`},
		{name: "duplicate key", body: `{"id":"c","id":"d"}`},
		{name: "case-folded duplicate", body: `{"id":"c","ID":"d"}`},
		{name: "trailing data", body: `{"id":"c"} {}`},
		{name: "escaped key", body: `{"\u0069d":"c"}`},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			var chunk chatChunkWire
			if _, _, handled := decodeChatChunkSinglePass([]byte(test.body), &chunk, llmprotocol.DefaultPolicy()); handled {
				t.Fatalf("body unexpectedly took the single pass fast path: %s", test.body)
			}
		})
	}
}

// TestChatChunkSinglePassIsTakenForCleanChunk confirms the benchmark's content
// chunk really takes the fast path (not silently falling back).
func TestChatChunkSinglePassIsTakenForCleanChunk(t *testing.T) {
	body := []byte(`{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}`)
	var chunk chatChunkWire
	_, _, handled := decodeChatChunkSinglePass(body, &chunk, llmprotocol.DefaultPolicy())
	if !handled {
		t.Fatal("the content chunk did not take the single pass fast path")
	}
	if len(chunk.Choices) != 1 || string(chunk.Choices[0].Delta.Content) != `"x"` {
		t.Fatalf("decoded chunk = %+v", chunk)
	}
}
