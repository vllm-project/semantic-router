package protocolcodec

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// An answer whose text block is sent as several deltas is the same answer: a
// client assembles the same blocks, with each citation once and where it was.
func TestEncodeResponseStreamInDeltasKeepsTheBlockWhole(t *testing.T) {
	chat, responses, messages := llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1
	// 300 bytes: five deltas of at most 64 bytes.
	ascii := strings.Repeat("x", 250) + "Paris" + strings.Repeat("x", 45)
	kanji := strings.Repeat("東京", 40)
	// 161 bytes: after the first one, 64 bytes are sixteen whole code points.
	emoji := "a" + strings.Repeat("😀", 40)
	chatReply := func(message string) string {
		return `{"id":"chatcmpl-1","object":"chat.completion","created":1700000000,"model":"model-a","choices":[{"index":0,` +
			`"message":{"role":"assistant",` + message + `},"finish_reason":"stop"}],` +
			`"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`
	}
	urlCitation := func(start, end int) string {
		return fmt.Sprintf(`"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com","title":"Paris","start_index":%d,"end_index":%d}}]`, start, end)
	}
	part := func(text string, start, end int) string {
		return fmt.Sprintf(`{"type":"output_text","text":%q,"annotations":[{"type":"url_citation","url":"https://example.com","title":"Paris","start_index":%d,"end_index":%d}]}`, text, start, end)
	}
	message := func(id string, parts ...string) string {
		return `{"type":"message","id":"` + id + `","role":"assistant","status":"completed","content":[` + strings.Join(parts, ",") + `]}`
	}
	responsesReply := func(items ...string) string {
		return `{"id":"resp_1","object":"response","created_at":1700000000,"model":"model-a","status":"completed","output":[` +
			strings.Join(items, ",") + `],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}`
	}
	messagesReply := func(blocks ...string) string {
		return `{"id":"msg_1","type":"message","role":"assistant","model":"model-a","content":[` + strings.Join(blocks, ",") + `],` +
			`"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":2}}`
	}
	// 300 bytes again, cited twice: "Paris" at 62..67 is cut after 64 bytes.
	twice := strings.Repeat("y", 62) + "Paris" + strings.Repeat("y", 183) + "Tokyo" + strings.Repeat("y", 45)
	twiceCited := fmt.Sprintf(`{"type":"output_text","text":%q,"annotations":[`+
		`{"type":"url_citation","url":"https://example.com/paris","title":"Paris","start_index":62,"end_index":67},`+
		`{"type":"url_citation","url":"https://example.com/tokyo","title":"Tokyo","start_index":250,"end_index":255}]}`, twice)
	citedBlock := `{"type":"text","text":"` + ascii + `",` +
		`"citations":[{"type":"web_search_result_location","url":"https://example.com/a","title":"A","encrypted_index":"a1","cited_text":"Paris"},` +
		`{"type":"web_search_result_location","url":"https://example.com/b","title":"B","encrypted_index":"b2","cited_text":"Paris"}]}`

	for _, tc := range []struct {
		name   string
		format llmprotocol.WireFormat
		reply  string
		// deltas is the text deltas each text block of the answer is sent in.
		deltas []int
		// cited is the citations sent, counted on the wire by this marker.
		cited  int
		marker string
		// emptyCitations gives the answer's text block an empty list of raw
		// citations, which a Messages stream opens the block with.
		emptyCitations bool
	}{
		{
			name: "a Chat answer cited near its end", format: chat,
			reply:  chatReply(fmt.Sprintf(`"content":%q,`, ascii) + urlCitation(250, 255)),
			deltas: []int{5}, cited: 1, marker: `"type":"url_citation"`,
		},
		{
			name: "a Chat answer cited at its start", format: chat,
			reply:  chatReply(fmt.Sprintf(`"content":%q,`, "Paris"+strings.Repeat("x", 295)) + urlCitation(0, 5)),
			deltas: []int{5}, cited: 1, marker: `"type":"url_citation"`,
		},
		{
			// 64 bytes is not a whole number of three-byte code points.
			name: "text of three-byte code points", format: chat,
			reply:  chatReply(fmt.Sprintf(`"content":%q,`, kanji) + urlCitation(70, 72)),
			deltas: []int{4}, cited: 1, marker: `"type":"url_citation"`,
		},
		{
			// After the first byte, 64 bytes end between two code points.
			name: "text of four-byte code points", format: chat,
			reply:  chatReply(fmt.Sprintf(`"content":%q,`, emoji) + urlCitation(39, 41)),
			deltas: []int{3}, cited: 1, marker: `"type":"url_citation"`,
		},
		{
			name: "a Chat answer without citations", format: chat,
			reply:  chatReply(fmt.Sprintf(`"content":%q`, ascii)),
			deltas: []int{5},
		},
		{
			name: "a Chat refusal", format: chat,
			reply:  chatReply(fmt.Sprintf(`"content":null,"refusal":%q`, ascii)),
			deltas: []int{5},
		},
		{
			name: "a Responses answer", format: responses,
			reply:  responsesReply(message("msg_1", part(ascii, 250, 255))),
			deltas: []int{5}, cited: 1, marker: "event: response.output_text.annotation.added\n",
		},
		{
			name: "a Responses answer in two cited parts, one of them short", format: responses,
			reply:  responsesReply(message("msg_1", part(ascii, 250, 255), part("In Paris.", 3, 8))),
			deltas: []int{5, 1}, cited: 2, marker: "event: response.output_text.annotation.added\n",
		},
		{
			name: "a Responses answer in two cited parts, the second one long", format: responses,
			reply:  responsesReply(message("msg_1", part("In Paris.", 3, 8), part(ascii, 250, 255))),
			deltas: []int{1, 5}, cited: 2, marker: "event: response.output_text.annotation.added\n",
		},
		{
			// Both parts are long, and the second has two citations.
			name: "a Responses answer in two long parts, the second one cited twice", format: responses,
			reply:  responsesReply(message("msg_1", part(ascii, 250, 255), twiceCited)),
			deltas: []int{5, 5}, cited: 3, marker: "event: response.output_text.annotation.added\n",
		},
		{
			name: "a Responses answer in two items, the second one long", format: responses,
			reply:  responsesReply(message("msg_1", part("In Paris.", 3, 8)), message("msg_2", part(ascii, 250, 255))),
			deltas: []int{1, 5}, cited: 2, marker: "event: response.output_text.annotation.added\n",
		},
		{
			name: "a Responses refusal", format: responses,
			reply:  responsesReply(message("msg_1", fmt.Sprintf(`{"type":"refusal","refusal":%q}`, ascii))),
			deltas: []int{5},
		},
		{
			name: "a Messages answer with two citations of a search", format: messages,
			reply:  messagesReply(citedBlock),
			deltas: []int{5}, cited: 2, marker: `"type":"citations_delta"`,
		},
		{
			// The text is the third block of the answer, after the search.
			name: "a Messages answer after its search", format: messages,
			reply:  messagesReply(webSearchCall, webSearchResult, citedBlock),
			deltas: []int{5}, cited: 2, marker: `"type":"citations_delta"`,
		},
		{
			name: "a Messages answer with an empty list of citations", format: messages,
			reply:  messagesReply(`{"type":"text","text":"` + ascii + `"}`),
			deltas: []int{5}, marker: `"type":"citations_delta"`, emptyCitations: true,
		},
		{
			name: "a Messages answer without citations", format: messages,
			reply:  messagesReply(`{"type":"text","text":"` + ascii + `"}`),
			deltas: []int{5}, marker: `"type":"citations_delta"`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const limit = 64
			engine := NewBuiltinEngine()
			answer, _, _, err := engine.DecodeResponse(tc.format, []byte(tc.reply))
			if err != nil {
				t.Fatal(err)
			}
			if tc.emptyCitations {
				answer.Output[0].Content[0].Raw = json.RawMessage(`[]`)
			}
			context := llmprotocol.StreamContext{
				Context: t.Context(), Source: tc.format, Target: tc.format, PublicModel: "model-a", ResponseID: answer.ID,
			}
			whole, _, err := engine.EncodeResponseStream(tc.format, answer, context)
			if err != nil {
				t.Fatal(err)
			}
			if opens := bytes.Contains(whole, []byte(`"content_block":{"citations":[]`)); tc.cited == 0 && opens != tc.emptyCitations {
				t.Fatalf("the stream in one delta opens the text block with a list of citations: %t, want %t:\n%s", opens, tc.emptyCitations, whole)
			}
			for index, pieces := range textDeltas(t, engine, tc.format, context, whole) {
				if len(pieces) != 1 {
					t.Fatalf("EncodeResponseStream sends block %d in %d deltas, want one", index, len(pieces))
				}
			}
			// No text here is longer than 300 bytes.
			for _, unbounded := range []int{-1, 0, 300, 1 << 20} {
				same, _, sameErr := engine.EncodeResponseStreamInDeltas(tc.format, answer, context, unbounded)
				if sameErr != nil || !bytes.Equal(same, whole) {
					t.Fatalf("a limit of %d changes the stream (error %v):\n%s\nwant\n%s", unbounded, sameErr, same, whole)
				}
			}

			stream, _, err := engine.EncodeResponseStreamInDeltas(tc.format, answer, context, limit)
			if err != nil {
				t.Fatalf("the answer does not encode in deltas: %v", err)
			}
			if err = engine.ValidateEncodedResponse(stream, true); err != nil {
				t.Fatalf("the stream in deltas is not valid on the wire: %v", err)
			}
			if tc.marker != "" {
				if got := bytes.Count(stream, []byte(tc.marker)); got != tc.cited {
					t.Fatalf("the stream carries %d citations, want %d:\n%s", got, tc.cited, stream)
				}
			}

			// What a client reads: the same answer as from the stream in one delta.
			want, _, err := engine.DecodeResponseStream(tc.format, whole, context)
			if err != nil {
				t.Fatal(err)
			}
			got, _, err := engine.DecodeResponseStream(tc.format, stream, context)
			if err != nil {
				t.Fatalf("the stream in deltas does not decode: %v\n%s", err, stream)
			}
			if !sameAnswer(got, want) {
				t.Fatalf("the stream in deltas decodes to\n%+v\nwant\n%+v", got, want)
			}
			texts := answerTexts(answer)
			if !reflect.DeepEqual(answerTexts(got), texts) {
				t.Fatalf("the stream in deltas decodes to the text blocks\n%+v\nwant\n%+v", answerTexts(got), texts)
			}

			// On the wire the two streams are the same frames until the text
			// of the long block: the block opens as it does in one delta, and
			// what the stream sends before a block's text it still sends there.
			long := ""
			for _, block := range texts {
				if len(block.Text) > limit {
					long = block.Text
					break
				}
			}
			one, first := firstDifferentFrames(whole, stream)
			if !strings.Contains(one, long) || strings.Contains(first, long) || !strings.Contains(first, textDeltaPieces(long, limit)[0]) {
				t.Fatalf("the two streams first differ in a frame that is not the long block's text:\n%s\nin one delta:\n%s", first, one)
			}

			// The deltas themselves: each block in the expected number of pieces,
			// none over the limit, none cutting a code point.
			deltas := textDeltas(t, engine, tc.format, context, stream)
			if len(deltas) != len(tc.deltas) || len(texts) != len(tc.deltas) {
				t.Fatalf("the stream has %d text blocks and the answer %d, want %d", len(deltas), len(texts), len(tc.deltas))
			}
			for index, pieces := range deltas {
				if len(pieces) != tc.deltas[index] {
					t.Fatalf("block %d is sent in %d deltas, want %d: %q", index, len(pieces), tc.deltas[index], pieces)
				}
				for _, piece := range pieces {
					if len(piece) > limit || !utf8.ValidString(piece) {
						t.Fatalf("block %d has a delta of %d bytes (valid UTF-8: %t), limit %d: %q", index, len(piece), utf8.ValidString(piece), limit, piece)
					}
				}
				if joined := strings.Join(pieces, ""); joined != texts[index].Text {
					t.Fatalf("the deltas of block %d add up to\n%q\nwant\n%q", index, joined, texts[index].Text)
				}
			}
		})
	}
}

// EncodeResponseStream itself sends a block as one delta, however long it is;
// only a caller that names a limit gets several.
func TestEncodeResponseStreamSendsALongBlockAsOneDelta(t *testing.T) {
	const limit = 64 * 1024
	chat := llmprotocol.OpenAIChatV1
	engine := NewBuiltinEngine()
	// About as long as one frame holds: 2 KiB under the 1 MiB frame limit.
	text := strings.Repeat("x", 1<<20-2048)
	answer, _, _, err := engine.DecodeResponse(chat, []byte(`{"id":"chatcmpl-1","object":"chat.completion",`+
		`"created":1700000000,"model":"model-a","choices":[{"index":0,"message":{"role":"assistant","content":"`+text+`"},`+
		`"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`))
	if err != nil {
		t.Fatal(err)
	}
	context := llmprotocol.StreamContext{Context: t.Context(), Source: chat, Target: chat, PublicModel: "model-a", ResponseID: answer.ID}
	whole, _, err := engine.EncodeResponseStream(chat, answer, context)
	if err != nil {
		t.Fatal(err)
	}
	if deltas := textDeltas(t, engine, chat, context, whole); len(deltas) != 1 || len(deltas[0]) != 1 || deltas[0][0] != text {
		t.Fatalf("EncodeResponseStream sends the text in deltas of %v bytes, want one of %d", deltaSizes(deltas), len(text))
	}
	split, _, err := engine.EncodeResponseStreamInDeltas(chat, answer, context, limit)
	if err != nil {
		t.Fatal(err)
	}
	deltas := textDeltas(t, engine, chat, context, split)
	if len(deltas) != 1 || len(deltas[0]) != 16 || strings.Join(deltas[0], "") != text {
		t.Fatalf("with a limit of %d the text is sent in deltas of %v bytes, want sixteen that add up to it", limit, deltaSizes(deltas))
	}
	for index, piece := range deltas[0] {
		if want := min(limit, len(text)-index*limit); len(piece) != want {
			t.Fatalf("delta %d has %d bytes, want %d", index, len(piece), want)
		}
	}
}

// A search the other vendor made is translated while the answer is encoded.
// The citations of a block that is sent in several deltas are translated once,
// and the client reads what it reads from the stream in one delta.
func TestEncodeResponseStreamInDeltasTranslatesSearchCitationsOnce(t *testing.T) {
	const limit = 64
	responses, messages := llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1
	// 300 bytes with "Paris" at 254..259, across the last cut.
	text := strings.Repeat("x", 254) + "Paris" + strings.Repeat("x", 41)
	gpt := `{"id":"resp_1","object":"response","created_at":1700000000,"model":"model-a","status":"completed","output":[` +
		`{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"current Go release"}},` +
		`{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"` + text + `",` +
		`"annotations":[{"type":"url_citation","url":"https://go.dev/doc/devel/release","title":"Go","start_index":254,"end_index":259}]}]}],` +
		`"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}`
	claude := `{"id":"msg_1","type":"message","role":"assistant","model":"model-a","content":[` + webSearchCall + `,` + webSearchResult + `,` +
		`{"type":"text","text":"` + text + `","citations":[{"type":"web_search_result_location","url":"https://go.dev/doc/devel/release",` +
		`"title":"Go","encrypted_index":"EqQBCioIBxgC","cited_text":"Paris"}]}],` +
		`"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":2}}`

	for _, tc := range []struct {
		name    string
		backend llmprotocol.WireFormat
		client  llmprotocol.WireFormat
		reply   string
		// marker counts the citations on the wire, and cites is what the one
		// citation gives the client.
		marker string
		cites  string
		// order is the text deltas (t) and the citation (c) as the stream in
		// deltas sends them.
		order []string
	}{
		{
			// The URL citation becomes Anthropic's, which quotes the text it
			// spans: the quote is read from all the deltas.
			name: "a Responses search for a Messages client", backend: responses, client: messages, reply: gpt,
			marker: `"type":"citations_delta"`, cites: `"cited_text":"Paris"`,
			// The quote needs the last piece of text, which is then sent.
			order: []string{"t", "t", "t", "t", "c", "t"},
		},
		{
			// Anthropic's citation has no offsets: it becomes a URL citation
			// that spans the block.
			name: "a Messages search for a Responses client", backend: messages, client: responses, reply: claude,
			marker: "event: response.output_text.annotation.added\n", cites: `"start_index":0,"end_index":300`,
			order: []string{"t", "t", "t", "t", "t", "c"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			engine := NewBuiltinEngine()
			answer, _, _, err := engine.DecodeResponse(tc.backend, []byte(tc.reply))
			if err != nil {
				t.Fatal(err)
			}
			context := llmprotocol.StreamContext{
				Context: t.Context(), Source: tc.backend, Target: tc.client, PublicModel: "model-a", ResponseID: answer.ID,
			}
			whole, _, err := engine.EncodeResponseStream(tc.client, answer, context)
			if err != nil {
				t.Fatal(err)
			}
			stream, _, err := engine.EncodeResponseStreamInDeltas(tc.client, answer, context, limit)
			if err != nil {
				t.Fatalf("the answer does not encode in deltas: %v", err)
			}
			read := llmprotocol.StreamContext{Context: t.Context(), Source: tc.client, Target: tc.client, PublicModel: "model-a", ResponseID: answer.ID}
			var decoded []llmprotocol.Response
			for _, body := range [][]byte{whole, stream} {
				if err = engine.ValidateEncodedResponse(body, true); err != nil {
					t.Fatalf("the stream is not valid on the wire: %v\n%s", err, body)
				}
				if got := bytes.Count(body, []byte(tc.marker)); got != 1 {
					t.Fatalf("the stream carries %d citations, want one:\n%s", got, body)
				}
				if !bytes.Contains(body, []byte(tc.cites)) {
					t.Fatalf("the stream's citation is not %s:\n%s", tc.cites, body)
				}
				response, _, decodeErr := engine.DecodeResponseStream(tc.client, body, read)
				if decodeErr != nil {
					t.Fatalf("the stream does not decode: %v\n%s", decodeErr, body)
				}
				decoded = append(decoded, response)
			}
			if !sameAnswer(decoded[1], decoded[0]) {
				t.Fatalf("the stream in deltas decodes to\n%+v\nwant\n%+v", decoded[1], decoded[0])
			}
			if order := citationOrder(t, stream); !slices.Equal(order, tc.order) {
				t.Fatalf("the text deltas and the citation are sent in the order %v, want %v", order, tc.order)
			}
			if deltas := textDeltas(t, engine, tc.client, read, stream); len(deltas) != 1 || len(deltas[0]) != 5 || strings.Join(deltas[0], "") != text {
				t.Fatalf("the text is sent in deltas of %v bytes, want five that add up to it", deltaSizes(deltas))
			}
		})
	}
}

// citationOrder is the order in which a Responses or Messages stream sends its
// text deltas ("t") and its citations ("c").
func citationOrder(t *testing.T, body []byte) []string {
	t.Helper()
	var order []string
	for _, frame := range strings.Split(string(body), "\n\n") {
		_, data, found := strings.Cut(frame, "data: ")
		if !found {
			continue
		}
		var event struct {
			Type  string `json:"type"`
			Delta json.RawMessage
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatalf("frame %q: %v", frame, err)
		}
		kind := event.Type
		if kind == "content_block_delta" {
			var delta struct {
				Type string `json:"type"`
			}
			if err := json.Unmarshal(event.Delta, &delta); err != nil {
				t.Fatalf("frame %q: %v", frame, err)
			}
			kind = delta.Type
		}
		switch kind {
		case "text_delta", "response.output_text.delta":
			order = append(order, "t")
		case "citations_delta", "response.output_text.annotation.added":
			order = append(order, "c")
		}
	}
	return order
}

// A response whose text deltas are more events than a stream may carry, even
// by a lower bound on their number, is refused before the deltas are built.
func TestEncodeResponseStreamInDeltasRefusesMoreDeltasThanEvents(t *testing.T) {
	chat := llmprotocol.OpenAIChatV1
	policy := llmprotocol.DefaultPolicy()
	policy.Limits.Events = 64
	engine, err := NewEngine(NewBuiltinRegistry(), policy)
	if err != nil {
		t.Fatal(err)
	}
	decode := func(message string) llmprotocol.Response {
		answer, _, _, decodeErr := engine.DecodeResponse(chat, []byte(`{"id":"chatcmpl-1","object":"chat.completion",`+
			`"created":1700000000,"model":"model-a","choices":[{"index":0,"message":{"role":"assistant",`+message+`},`+
			`"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`))
		if decodeErr != nil {
			t.Fatal(decodeErr)
		}
		return answer
	}
	long := decode(`"content":"` + strings.Repeat("x", 64<<10) + `"`)
	context := llmprotocol.StreamContext{Context: t.Context(), Source: chat, Target: chat, PublicModel: "model-a", ResponseID: long.ID}

	// 32 text deltas fit in 64 events. 64 text deltas do not, with the events
	// around them: the stream's own count refuses those.
	split, _, err := engine.EncodeResponseStreamInDeltas(chat, long, context, 2048)
	if err != nil {
		t.Fatal(err)
	}
	if deltas := textDeltas(t, engine, chat, context, split); len(deltas) != 1 || len(deltas[0]) != 32 {
		t.Fatalf("with a limit of 2048 the text is sent in deltas of %v bytes, want 32 deltas", deltaSizes(deltas))
	}
	_, _, err = engine.EncodeResponseStreamInDeltas(chat, long, context, 1024)
	assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "stream_event_limit")

	// At a limit of one byte the long text is 65536 deltas. They are refused
	// without being built: the call allocates far less than one object a
	// delta. The bound counts a refusal as it counts a text, and the blocks
	// after the first.
	refusal := decode(`"content":null,"refusal":"` + strings.Repeat("x", 64<<10) + `"`)
	second := decode(`"content":"short"`)
	second.Output[0].Content = append(second.Output[0].Content, long.Output[0].Content[0])
	for _, tc := range []struct {
		name   string
		answer llmprotocol.Response
	}{{"a text", long}, {"a refusal", refusal}, {"a second block", second}} {
		allocations := testing.AllocsPerRun(1, func() {
			_, _, err = engine.EncodeResponseStreamInDeltas(chat, tc.answer, context, 1)
		})
		assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "stream_event_limit")
		if allocations > 4096 {
			t.Fatalf("%s: refusing 65536 deltas took %.0f allocations", tc.name, allocations)
		}
	}

	// A delta is a whole code point even under a smaller limit, so 60 emoji
	// are 60 deltas, not 240: they fit.
	emoji := decode(`"content":"` + strings.Repeat("😀", 60) + `"`)
	split, _, err = engine.EncodeResponseStreamInDeltas(chat, emoji, context, 1)
	if err != nil {
		t.Fatal(err)
	}
	if deltas := textDeltas(t, engine, chat, context, split); len(deltas) != 1 || len(deltas[0]) != 60 {
		t.Fatalf("with a limit of 1 the emoji are sent in deltas of %v bytes, want 60 deltas", deltaSizes(deltas))
	}
}

// sameAnswer reports whether a client reads the same answer from two streams:
// its identity, its output with the citations, how it stopped and its usage.
func sameAnswer(one, other llmprotocol.Response) bool {
	return one.Error == nil && other.Error == nil &&
		one.ID == other.ID && one.Model == other.Model && one.CreatedAt.Equal(other.CreatedAt) &&
		one.StopReason == other.StopReason && one.SourceStopReason == other.SourceStopReason &&
		one.MatchedStopSequence == other.MatchedStopSequence &&
		reflect.DeepEqual(one.Output, other.Output) && reflect.DeepEqual(one.Usage, other.Usage)
}

// answerTexts is the text and refusal blocks of an answer, with their citations.
func answerTexts(answer llmprotocol.Response) []llmprotocol.Content {
	var texts []llmprotocol.Content
	for _, item := range answer.Output {
		for _, content := range item.Content {
			if content.Kind == llmprotocol.ContentText || content.Kind == llmprotocol.ContentRefusal {
				texts = append(texts, content)
			}
		}
	}
	return texts
}

// firstDifferentFrames is the first frame in which two streams differ, as each
// of them has it.
func firstDifferentFrames(one, other []byte) (string, string) {
	these, those := strings.Split(string(one), "\n\n"), strings.Split(string(other), "\n\n")
	for index := 0; index < len(these) && index < len(those); index++ {
		if these[index] != those[index] {
			return these[index], those[index]
		}
	}
	return "", ""
}

// deltaSizes is the size of each text delta, block by block.
func deltaSizes(deltas [][]string) [][]int {
	sizes := make([][]int, len(deltas))
	for index, pieces := range deltas {
		for _, piece := range pieces {
			sizes[index] = append(sizes[index], len(piece))
		}
	}
	return sizes
}

// textDeltas reads a stream back and returns the text deltas of each block in
// the order they were sent.
func textDeltas(
	t *testing.T, engine *Engine, format llmprotocol.WireFormat, context llmprotocol.StreamContext, body []byte,
) [][]string {
	t.Helper()
	stream, err := engine.NewStream(format, format, context)
	if err != nil {
		t.Fatal(err)
	}
	_, events, _, err := stream.Push(body)
	if err != nil {
		t.Fatal(err)
	}
	_, terminal, _, err := stream.Finalize(nil)
	if err != nil {
		t.Fatal(err)
	}
	var keys []streamContentKey
	pieces := map[streamContentKey][]string{}
	for _, event := range append(events, terminal...) {
		if event.Type != llmprotocol.EventOutputTextDelta || event.Delta == "" {
			continue
		}
		key := contentKey(event)
		if _, seen := pieces[key]; !seen {
			keys = append(keys, key)
		}
		pieces[key] = append(pieces[key], event.Delta)
	}
	deltas := make([][]string, len(keys))
	for index, key := range keys {
		deltas[index] = pieces[key]
	}
	return deltas
}

// The events behind the stream: every piece is a delta of the same block. The
// first carries the block's raw citations, which open a Messages block, and
// the last its URL citations, whose offsets need the whole text.
func TestNeutralTextDeltaEventsSplitOneBlock(t *testing.T) {
	started := llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ResponseID: "resp_1", ItemIndex: 2, ItemID: "msg_1"}
	block := llmprotocol.Content{
		Kind: llmprotocol.ContentText, Text: "abcdefghij",
		Citations: []llmprotocol.Citation{{URL: "https://example.com", Title: "ij", StartIndex: 8, EndIndex: 10}},
		Raw:       json.RawMessage(`[{"type":"web_search_result_location"}]`),
	}
	held := block
	held.Citations, held.Raw = slices.Clone(block.Citations), slices.Clone(block.Raw)
	for _, pieces := range [][]string{{"abcd", "efgh", "ij"}, {"abcde", "fghij"}, {"abcdefghi", "j"}} {
		limit := len(pieces[0])
		events := neutralTextDeltaEvents(started, block, 3, limit)
		if len(events) != len(pieces) {
			t.Fatalf("with a limit of %d the block is sent in %d deltas, want %d", limit, len(events), len(pieces))
		}
		for index, event := range events {
			if event.Type != llmprotocol.EventOutputTextDelta || event.ResponseID != "resp_1" || event.ItemIndex != 2 ||
				event.ItemID != "msg_1" || event.ContentIndex != 3 {
				t.Fatalf("delta %d is not a text delta of the block: %+v", index, event)
			}
			if event.Content == nil || event.Delta != pieces[index] || event.Content.Text != pieces[index] ||
				event.Content.Kind != llmprotocol.ContentText {
				t.Fatalf("delta %d carries %q with content %+v, want %q", index, event.Delta, event.Content, pieces[index])
			}
			var raw json.RawMessage
			var citations []llmprotocol.Citation
			if index == 0 {
				raw = held.Raw
			}
			if index == len(events)-1 {
				citations = held.Citations
			}
			if !reflect.DeepEqual(event.Content.Raw, raw) || !reflect.DeepEqual(event.Content.Citations, citations) {
				t.Fatalf("with a limit of %d delta %d carries the raw citations %s and the citations %+v, want %s and %+v",
					limit, index, event.Content.Raw, event.Content.Citations, raw, citations)
			}
		}
		if !reflect.DeepEqual(block, held) {
			t.Fatalf("the block changed to %+v", block)
		}
	}

	// Within the limit, or without one, the block goes out as it is.
	for _, limit := range []int{0, 10, 11} {
		whole := neutralTextDeltaEvents(started, block, 3, limit)
		if len(whole) != 1 || whole[0].Delta != held.Text || whole[0].Content == nil || !reflect.DeepEqual(*whole[0].Content, held) {
			t.Fatalf("with a limit of %d the block is sent as %+v", limit, whole)
		}
	}
}

func TestTextDeltaPieces(t *testing.T) {
	for _, tc := range []struct {
		text  string
		limit int
		want  []string
	}{
		{"", 4, []string{""}},
		{"abcd", 4, []string{"abcd"}},
		{"abcdef", 4, []string{"abcd", "ef"}},
		{"abcdefgh", 4, []string{"abcd", "efgh"}},
		{"abc", 0, []string{"abc"}},
		{"abc", -1, []string{"abc"}},
		{"東京", 3, []string{"東", "京"}},
		{"東京", 4, []string{"東", "京"}},
		{"東京", 5, []string{"東", "京"}},
		{"a東b", 4, []string{"a東", "b"}},
		{"a東b", 3, []string{"a", "東", "b"}},
		// A code point longer than the limit is a piece of its own, also the
		// last one: no empty piece follows it.
		{"a東b", 2, []string{"a", "東", "b"}},
		{"東京", 1, []string{"東", "京"}},
		// Four-byte code points: a cut steps back up to three bytes.
		{"a😀b", 4, []string{"a", "😀", "b"}},
		{"😀😀", 5, []string{"😀", "😀"}},
		{"😀", 2, []string{"😀"}},
		// Bytes that are no code point still end the loop.
		{"\x80\x80\x80", 2, []string{"\x80", "\x80\x80"}},
	} {
		if got := textDeltaPieces(tc.text, tc.limit); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("textDeltaPieces(%q, %d) = %q, want %q", tc.text, tc.limit, got, tc.want)
		}
	}
}
