package extproc

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// Both backends stream this text and cite each city, on its name. The Chat
// backend counts from the start of the answer. The Responses backend sends a
// text part for each city and counts from the start of the part. Bytes,
// UTF-16 units and code points before the second city all differ in number.
const (
	zurichPart = "Zürich 😀. "
	krakowPart = "Kraków."
	citiesText = zurichPart + krakowPart
)

// citedSource is what a client reads in one URL citation: its fields and the
// words its range selects.
type citedSource struct {
	title, url string
	start, end int64
	words      string
}

var citedCities = []citedSource{
	{title: "Zürich", url: "https://example.com/1", start: 0, end: 6, words: "Zürich"},
	{title: "Kraków", url: "https://example.com/2", start: 10, end: 16, words: "Kraków"},
}

// citedCitiesAfter is citedCities in an answer that head stands in front of.
func citedCitiesAfter(head string) []citedSource {
	moved := slices.Clone(citedCities)
	for index := range moved {
		moved[index].start += int64(utf8.RuneCountInString(head))
		moved[index].end += int64(utf8.RuneCountInString(head))
	}
	return moved
}

const citiesChatStream = `data: {"id":"r1","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"Zür"},"finish_reason":null}]}

data: {"id":"r1","model":"m","choices":[{"index":0,"delta":{"content":"ich 😀. Kraków.","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/1","title":"Zürich","start_index":0,"end_index":6}}]},"finish_reason":null}]}

data: {"id":"r1","model":"m","choices":[{"index":0,"delta":{"annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/2","title":"Kraków","start_index":10,"end_index":16}}]},"finish_reason":"stop"}]}

data: [DONE]

`

// responsesAnnotation is a Responses citation of url, titled title.
func responsesAnnotation(url, title string, start, end int) string {
	return fmt.Sprintf(`{"type":"url_citation","url":%q,"title":%q,"start_index":%d,"end_index":%d}`, url, title, start, end)
}

// The citations of the two parts, each on the first word of its part.
var (
	zurichAnnotation = responsesAnnotation("https://example.com/1", "Zürich", 0, 6)
	krakowAnnotation = responsesAnnotation("https://example.com/2", "Kraków", 0, 6)
)

// responsesMessage writes the stream of a Responses backend that answers with
// one message, whose parts can send their events in any order.
type responsesMessage struct {
	body     strings.Builder
	sequence int
	parts    []*responsesMessagePart
}

type responsesMessagePart struct {
	text        string
	annotations []string
	done        bool
}

func newResponsesMessage() *responsesMessage {
	message := &responsesMessage{}
	message.event("response.created", `"response":{"id":"r1","object":"response","created_at":1,"model":"m","status":"in_progress","output":[]}`)
	message.event("response.output_item.added", `"output_index":0,"item":{"type":"message","id":"msg_1","role":"assistant","status":"in_progress","content":[]}`)
	return message
}

func (message *responsesMessage) event(name, format string, args ...any) {
	fmt.Fprintf(&message.body, "event: %s\ndata: {\"type\":%q,\"sequence_number\":%d,%s}\n\n", name, name, message.sequence, fmt.Sprintf(format, args...))
	message.sequence++
}

func (message *responsesMessage) partEvent(name string, part int, format string, args ...any) {
	message.event(name, `"output_index":0,"item_id":"msg_1","content_index":%d,%s`, part, fmt.Sprintf(format, args...))
}

// open starts the next part, whose first event already lists annotations.
func (message *responsesMessage) open(annotations ...string) {
	message.partEvent("response.content_part.added", len(message.parts), `"part":{"type":"output_text","text":"","annotations":[%s]}`, strings.Join(annotations, ","))
	message.parts = append(message.parts, &responsesMessagePart{})
}

func (message *responsesMessage) text(part int, delta string) {
	message.partEvent("response.output_text.delta", part, `"delta":%q`, delta)
	message.parts[part].text += delta
}

func (message *responsesMessage) cite(part int, annotation string) {
	message.partEvent("response.output_text.annotation.added", part, `"annotation_index":%d,"annotation":%s`, len(message.parts[part].annotations), annotation)
	message.parts[part].annotations = append(message.parts[part].annotations, annotation)
}

func (part *responsesMessagePart) object() string {
	return fmt.Sprintf(`{"type":"output_text","text":%q,"annotations":[%s]}`, part.text, strings.Join(part.annotations, ","))
}

func (message *responsesMessage) finishPart(index int) {
	part := message.parts[index]
	message.partEvent("response.output_text.done", index, `"text":%q`, part.text)
	message.partEvent("response.content_part.done", index, `"part":%s`, part.object())
	part.done = true
}

func (message *responsesMessage) item() string {
	contents := make([]string, len(message.parts))
	for index, part := range message.parts {
		contents[index] = part.object()
	}
	return `{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[` + strings.Join(contents, ",") + `]}`
}

// object is the same answer as a backend sends it when it does not stream.
func (message *responsesMessage) object() string {
	return `{"id":"r1","object":"response","created_at":1,"model":"m","status":"completed","output":[` + message.item() +
		`],"usage":{"input_tokens":2,"output_tokens":4,"total_tokens":6}}`
}

// stream finishes the open parts and the message and returns the whole stream.
func (message *responsesMessage) stream() string {
	for index, part := range message.parts {
		if !part.done {
			message.finishPart(index)
		}
	}
	message.event("response.output_item.done", `"output_index":0,"item":%s`, message.item())
	message.event("response.completed", `"response":%s`, message.object())
	return message.body.String()
}

// citedParts sends each text as a part of its own, then its citations.
func citedParts(texts []string, annotations ...[]string) *responsesMessage {
	message := newResponsesMessage()
	for index, text := range texts {
		message.open()
		message.text(index, text)
		for _, annotation := range annotations[index] {
			message.cite(index, annotation)
		}
		message.finishPart(index)
	}
	return message
}

func citiesResponsesMessage() *responsesMessage {
	return citedParts([]string{zurichPart, krakowPart}, []string{zurichAnnotation}, []string{krakowAnnotation})
}

// wordsAt is the text a citation's range selects, counted in code points.
func wordsAt(t *testing.T, text string, start, end int64) string {
	t.Helper()
	runes := []rune(text)
	require.True(t, 0 <= start && start <= end && end <= int64(len(runes)), "range [%d,%d) is outside the %d code points of %q", start, end, len(runes), text)
	return string(runes[start:end])
}

// readCitation reads an annotation on text as a client of format does: Chat
// nests a citation's fields under url_citation, Responses does not.
func readCitation(t *testing.T, format llmprotocol.WireFormat, text string, annotation gjson.Result) citedSource {
	t.Helper()
	require.Equal(t, "url_citation", annotation.Get("type").String(), annotation.Raw)
	fields := annotation.Get("url_citation")
	require.Equal(t, format == llmprotocol.OpenAIChatV1, fields.Exists(), "a %s citation: %s", format, annotation.Raw)
	if !fields.Exists() {
		fields = annotation
	}
	start, end := fields.Get("start_index"), fields.Get("end_index")
	require.Equal(t, []gjson.Type{gjson.Number, gjson.Number}, []gjson.Type{start.Type, end.Type}, annotation.Raw)
	return citedSource{
		title: fields.Get("title").String(), url: fields.Get("url").String(),
		start: start.Int(), end: end.Int(), words: wordsAt(t, text, start.Int(), end.Int()),
	}
}

// citedAnswer is what a client reads in an answer.
type citedAnswer struct {
	id, text string
	cites    []citedSource
	// The Router answered from its cache or store.
	standalone bool
	// The Router held the whole stream before it sent any of it.
	held     bool
	warnings string
}

// titlesAndURLs is the citations without their places.
func (answer citedAnswer) titlesAndURLs() [][2]string {
	var sources [][2]string
	for _, cite := range answer.cites {
		sources = append(sources, [2]string{cite.title, cite.url})
	}
	return sources
}

var cityTitlesAndURLs = citedAnswer{cites: citedCities}.titlesAndURLs()

// readChatStream reads a Chat stream to its end, where [DONE] stands.
func (answer *citedAnswer) readChatStream(t *testing.T, body string) {
	t.Helper()
	require.Equal(t, 1, strings.Count(body, "data: [DONE]"), body)
	events, done := strings.CutSuffix(body, "data: [DONE]\n\n")
	require.True(t, done, body)
	var annotations []gjson.Result
	finished := false
	for _, line := range strings.Split(events, "\n") {
		data, found := strings.CutPrefix(line, "data: ")
		if !found {
			require.Empty(t, line, body)
			continue
		}
		event := gjson.Parse(data)
		require.True(t, event.Get("choices").IsArray(), "a Chat stream sent %s", data)
		delta := event.Get("choices.0.delta")
		answer.text += delta.Get("content").String()
		annotations = append(annotations, delta.Get("annotations").Array()...)
		finished = finished || event.Get("choices.0.finish_reason").String() == "stop"
	}
	require.True(t, finished, body)
	for _, annotation := range annotations {
		answer.cites = append(answer.cites, readCitation(t, llmprotocol.OpenAIChatV1, answer.text, annotation))
	}
}

// readResponsesStream reads a Responses stream to its end, where the completed
// answer stands. The events before it must add up to the same text and
// citations, part by part.
func (answer *citedAnswer) readResponsesStream(t *testing.T, body string) {
	t.Helper()
	texts, annotations := map[string]string{}, map[string][]gjson.Result{}
	var completed gjson.Result
	for _, line := range strings.Split(body, "\n") {
		data, found := strings.CutPrefix(line, "data: ")
		if !found {
			continue
		}
		require.False(t, completed.Exists(), "after the completed answer came %s", data)
		event := gjson.Parse(data)
		part := event.Get("output_index").Raw + "/" + event.Get("content_index").Raw
		switch event.Get("type").String() {
		case "response.output_text.delta":
			texts[part] += event.Get("delta").String()
		case "response.output_text.annotation.added":
			require.Equal(t, int64(len(annotations[part])), event.Get("annotation_index").Int(), data)
			annotations[part] = append(annotations[part], event.Get("annotation"))
		case "response.completed":
			completed = event.Get("response")
		}
	}
	require.True(t, completed.Exists(), body)
	answer.readObject(t, completed)

	for output, item := range completed.Get("output").Array() {
		for content, whole := range item.Get("content").Array() {
			part := fmt.Sprintf("%d/%d", output, content)
			text := whole.Get("text").String()
			require.Equal(t, text, texts[part], "the text deltas of part %s", part)
			var streamed, listed []citedSource
			for _, annotation := range annotations[part] {
				streamed = append(streamed, readCitation(t, llmprotocol.OpenAIResponsesV1, text, annotation))
			}
			for _, annotation := range whole.Get("annotations").Array() {
				listed = append(listed, readCitation(t, llmprotocol.OpenAIResponsesV1, text, annotation))
			}
			require.Equal(t, listed, streamed, "the annotation events of part %s", part)
			delete(texts, part)
			delete(annotations, part)
		}
	}
	require.Empty(t, texts, "text of parts the completed answer does not have")
	require.Empty(t, annotations, "citations of parts the completed answer does not have")
}

// readObject reads every part of every item of a Responses object, stored or
// at the end of a stream.
func (answer *citedAnswer) readObject(t *testing.T, object gjson.Result) {
	t.Helper()
	require.Equal(t, "response", object.Get("object").String(), object.Raw)
	require.Equal(t, "completed", object.Get("status").String(), object.Raw)
	answer.id = object.Get("id").String()
	require.NotEmpty(t, answer.id, object.Raw)
	for _, item := range object.Get("output").Array() {
		require.Equal(t, "message", item.Get("type").String(), item.Raw)
		for _, part := range item.Get("content").Array() {
			text := part.Get("text").String()
			answer.text += text
			for _, annotation := range part.Get("annotations").Array() {
				answer.cites = append(answer.cites, readCitation(t, llmprotocol.OpenAIResponsesV1, text, annotation))
			}
		}
	}
}

// serveCited sends request, which the backend answers with upstream unless the
// Router answers it itself, and returns the reply and what it says of itself.
func serveCited(t *testing.T, engine routing.Engine, request *routing.Request, contentType, upstream string) (int, string, citedAnswer) {
	t.Helper()
	plan, err := engine.Plan(t.Context(), request)
	require.NoError(t, err)
	t.Cleanup(func() { plan.Finish(nil) })
	out := plan.Immediate
	answer := citedAnswer{standalone: out != nil}
	if out == nil {
		out, err = engine.Respond(t.Context(), plan, &routing.UpstreamResponse{
			Status: 200, Header: routing.Header{{Name: "content-type", Value: contentType}}, Body: strings.NewReader(upstream),
		})
		require.NoError(t, err)
		answer.held = out.Stream == nil
	}
	body := drainResponse(t, out)
	answer.warnings = out.Header.Get(headers.VSRWarnings)
	return out.Status, body, answer
}

// askCited reads the streamed reply to request as a client of format.
func askCited(t *testing.T, engine routing.Engine, format llmprotocol.WireFormat, request *routing.Request, upstream string) citedAnswer {
	t.Helper()
	status, body, answer := serveCited(t, engine, request, "text/event-stream", upstream)
	require.Equal(t, 200, status, body)
	if format == llmprotocol.OpenAIResponsesV1 {
		answer.readResponsesStream(t, body)
	} else {
		answer.readChatStream(t, body)
	}
	return answer
}

// storingRequest is a streamed Responses request that keeps its answer.
func storingRequest(t *testing.T, prompt string) *routing.Request {
	t.Helper()
	request := guardCacheRequest(llmprotocol.OpenAIResponsesV1, prompt, true)()
	body := strings.Replace(string(request.Body), `"store":false`, `"store":true`, 1)
	require.Contains(t, body, `"store":true`)
	request.Body = []byte(body)
	return request
}

// getStored asks for the stored Responses object with id.
func getStored(t *testing.T, engine routing.Engine, id string) (int, string, citedAnswer) {
	t.Helper()
	require.NotEmpty(t, id)
	return serveCited(t, engine, &routing.Request{Header: routing.Header{
		{Name: ":method", Value: "GET"},
		{Name: ":path", Value: "/v1/responses/" + id},
		{Name: ":authority", Value: "router"},
		{Name: ":scheme", Value: "http"},
		{Name: headers.RequestID, Value: "rebuilt-get"},
	}}, "", "")
}

// citedConfig is guardCacheConfig with a backend that speaks apiFormat, and
// without its guard unless guarded. That guard holds every streamed answer.
func citedConfig(t *testing.T, apiFormat string, guarded bool) *config.RouterConfig {
	t.Helper()
	require.Contains(t, guardCacheConfig, "api_format: openai\n")
	document := strings.Replace(guardCacheConfig, "api_format: openai\n", "api_format: "+apiFormat+"\n", 1)
	if !guarded {
		before, rest, found := strings.Cut(document, "          - type: response_guard\n")
		require.True(t, found)
		_, after, found := strings.Cut(rest, "entrypoints:\n")
		require.True(t, found)
		document = before + "entrypoints:\n" + after
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	return cfg
}

// forEachGateway runs test in both gateway modes, and fails without either.
func forEachGateway(t *testing.T, cfg *config.RouterConfig, test func(*testing.T, routing.Engine)) {
	t.Helper()
	for _, mode := range []string{"extproc", "sessions"} {
		t.Run(mode, func(t *testing.T) {
			engineFor := looperAdapters[mode]
			require.NotNil(t, engineFor, "no gateway mode %q", mode)
			test(t, engineFor(newParityRouter(t, cfg)))
		})
	}
}

// The Router answers from the answer it rebuilt of a stream when it repeats it
// from the cache, returns it by its ID or writes a note into it, whether or not
// it held the stream. Each has the URL citations of the stream once, on the
// words they cite. A noted answer has them behind the note, and so have its
// cached and its stored copy.
func TestRebuiltStreamKeepsURLCitations(t *testing.T) {
	const prompt = "__guarded__ which cities?"
	for backend, upstream := range map[string]string{"openai": citiesChatStream, "responses": citiesResponsesMessage().stream()} {
		for _, guarded := range []bool{true, false} {
			cfg := citedConfig(t, backend, guarded)
			for _, client := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1} {
				t.Run(fmt.Sprintf("%s backend/guarded=%t/%s", backend, guarded, client), func(t *testing.T) {
					forEachGateway(t, cfg, func(t *testing.T, engine routing.Engine) {
						request := guardCacheRequest(client, prompt, true)
						// The control: the stream as the backend sent it. Its
						// citations count from their own part for any client.
						live := askCited(t, engine, client, request(), upstream)
						require.False(t, live.standalone)
						require.Equal(t, guarded, live.held)
						require.Equal(t, citiesText, live.text)
						require.Equal(t, cityTitlesAndURLs, live.titlesAndURLs())

						t.Run("cached", func(t *testing.T) {
							cached := askCited(t, engine, client, request(), "")
							require.True(t, cached.standalone)
							require.Equal(t, citiesText, cached.text)
							require.Equal(t, citedCities, cached.cites)
						})
						if !guarded {
							return
						}
						t.Run("noted", func(t *testing.T) {
							request := guardCacheRequest(client, "__note__ "+prompt, true)
							for _, repeated := range []bool{false, true} {
								noted := askCited(t, engine, client, request(), upstream)
								require.Equal(t, repeated, noted.standalone)
								require.Equal(t, guardNoteHead+citiesText, noted.text)
								require.Equal(t, citedCitiesAfter(guardNoteHead), noted.cites)
							}
						})
					})
				})
			}
			t.Run(fmt.Sprintf("%s backend/guarded=%t/stored", backend, guarded), func(t *testing.T) {
				forEachGateway(t, cfg, func(t *testing.T, engine routing.Engine) {
					live := askCited(t, engine, llmprotocol.OpenAIResponsesV1, storingRequest(t, prompt), upstream)
					require.False(t, live.standalone)
					require.Equal(t, citiesText, live.text)
					require.Equal(t, cityTitlesAndURLs, live.titlesAndURLs())
					requireStored(t, engine, live.id, citiesText, citedCities)
					if !guarded {
						return
					}
					noted := askCited(t, engine, llmprotocol.OpenAIResponsesV1, storingRequest(t, "__note__ "+prompt), upstream)
					require.False(t, noted.standalone)
					require.Equal(t, guardNoteHead+citiesText, noted.text)
					require.Equal(t, citedCitiesAfter(guardNoteHead), noted.cites)
					requireStored(t, engine, noted.id, guardNoteHead+citiesText, citedCitiesAfter(guardNoteHead))
				})
			})
		}
	}
}

// requireStored fails unless the stored Responses object with id has text and
// cites.
func requireStored(t *testing.T, engine routing.Engine, id, text string, cites []citedSource) {
	t.Helper()
	status, body, stored := getStored(t, engine, id)
	require.Equal(t, 200, status, body)
	stored.readObject(t, gjson.Parse(body))
	require.True(t, stored.standalone)
	require.Equal(t, id, stored.id)
	require.Equal(t, text, stored.text)
	require.Equal(t, cites, stored.cites)
}

// The limit on citations counts one text block, and the rebuild makes one of
// all parts of a message. This pins what a client gets today on either side of
// it: past the limit, only the answer as the backend streamed it.
func TestRebuiltStreamAtTheCitationLimit(t *testing.T) {
	limit := llmprotocol.DefaultPolicy().Limits.Citations
	many := func(count int) []string {
		annotations := make([]string, count)
		for index := range annotations {
			annotations[index] = responsesAnnotation(fmt.Sprintf("https://example.com/%d", index), "Paris", 0, 5)
		}
		return annotations
	}
	const prompt = "__guarded__ where?"
	for _, test := range []struct {
		first, second int
		rebuilt       bool
	}{
		{first: limit / 2, second: limit / 2, rebuilt: true},
		{first: limit/2 + 1, second: limit / 2, rebuilt: false},
	} {
		t.Run(fmt.Sprintf("%d and %d", test.first, test.second), func(t *testing.T) {
			total := test.first + test.second
			upstream := citedParts([]string{"Paris. ", "Paris."}, many(test.first), many(test.second)).stream()
			forEachGateway(t, citedConfig(t, "responses", true), func(t *testing.T, engine routing.Engine) {
				live := askCited(t, engine, llmprotocol.OpenAIResponsesV1, storingRequest(t, prompt), upstream)
				require.False(t, live.standalone)
				require.Len(t, live.cites, total)

				again := askCited(t, engine, llmprotocol.OpenAIResponsesV1, storingRequest(t, prompt), upstream)
				require.Equal(t, test.rebuilt, again.standalone, "answered from the cache")
				require.Equal(t, "Paris. Paris.", again.text)
				require.Len(t, again.cites, total)

				status, body, stored := getStored(t, engine, live.id)
				if test.rebuilt {
					require.Equal(t, 200, status, body)
					stored.readObject(t, gjson.Parse(body))
					require.Len(t, stored.cites, total)
				} else {
					require.Equal(t, 404, status, body)
				}

				noted := askCited(t, engine, llmprotocol.OpenAIResponsesV1, storingRequest(t, "__note__ "+prompt), upstream)
				require.Contains(t, noted.warnings, "response_guard")
				require.Len(t, noted.cites, total)
				text := "Paris. Paris."
				if test.rebuilt {
					text = guardNoteHead + text
				}
				require.Equal(t, text, noted.text)
			})
		})
	}
}

// rebuild observes events, completes every item and returns the answer.
func rebuild(items int, events ...llmprotocol.Event) (*semanticResponseStreamState, *llmprotocol.Response, error) {
	state := &semanticResponseStreamState{
		responseID: "resp_1", usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable}, items: make(map[int]*semanticStreamItem),
	}
	state.observe(events)
	for item := range items {
		state.observe([]llmprotocol.Event{{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: item}})
	}
	state.observe([]llmprotocol.Event{{Type: llmprotocol.EventResponseCompleted, StopReason: llmprotocol.StopEndTurn}})
	response, err := state.response()
	return state, response, err
}

// protocolCode is the code of a protocol error, or "".
func protocolCode(err error) string {
	var protocolErr *llmprotocol.ProtocolError
	if errors.As(err, &protocolErr) {
		return protocolErr.Code
	}
	return ""
}

// What a Responses backend may send in what order, and what the decoder
// refuses. The rebuilt answer of every order it accepts gives a Chat client
// the message it gets when the same answer does not stream.
func TestRebuiltResponsesPartsMatchTheBufferedAnswer(t *testing.T) {
	const responses, chat = llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1
	at := func(start, end int64, words string) citedSource {
		return citedSource{title: "Kraków", url: "https://example.com/2", start: start, end: end, words: words}
	}
	for name, test := range map[string]struct {
		send    func(*responsesMessage)
		cites   []citedSource
		refused string // the code of the decoder's error
	}{
		"one part after the other": {
			send: func(message *responsesMessage) {
				message.open()
				message.text(0, zurichPart)
				message.cite(0, zurichAnnotation)
				message.finishPart(0)
				message.open()
				message.text(1, krakowPart)
				message.cite(1, krakowAnnotation)
			},
			cites: citedCities,
		},
		"text of two parts mixed": {
			send: func(message *responsesMessage) {
				message.open()
				message.text(0, "Zürich")
				message.open()
				message.text(1, "Kraków")
				message.cite(1, krakowAnnotation)
				message.text(0, " 😀. ")
				message.cite(0, zurichAnnotation)
				message.text(1, ".")
			},
			cites: citedCities,
		},
		"the second part's text first": {
			send: func(message *responsesMessage) {
				message.open()
				message.open()
				message.text(1, krakowPart)
				message.cite(1, krakowAnnotation)
				message.text(0, zurichPart)
				message.cite(0, zurichAnnotation)
			},
			cites: citedCities,
		},
		// Only an empty range fits in a part that has no text yet.
		"a citation before its part's text": {
			send: func(message *responsesMessage) {
				message.open()
				message.text(0, "Zürich")
				message.open()
				message.cite(1, responsesAnnotation("https://example.com/2", "Kraków", 0, 0))
				message.text(0, " 😀. ")
				message.text(1, krakowPart)
			},
			cites: []citedSource{at(10, 10, "")},
		},
		"a range past the text so far": {
			send: func(message *responsesMessage) {
				message.open()
				message.cite(0, krakowAnnotation)
				message.text(0, krakowPart)
			},
			refused: "citation_range",
		},
		// Two annotations with the same fields are two annotations.
		"two equal citations": {
			send: func(message *responsesMessage) {
				message.open()
				message.text(0, zurichPart)
				message.open()
				message.text(1, krakowPart)
				message.cite(1, krakowAnnotation)
				message.cite(1, krakowAnnotation)
			},
			cites: []citedSource{at(10, 16, "Kraków"), at(10, 16, "Kraków")},
		},
		"one annotation sent twice": {
			send: func(message *responsesMessage) {
				message.open()
				message.text(0, krakowPart)
				message.cite(0, krakowAnnotation)
				message.partEvent("response.output_text.annotation.added", 0, `"annotation_index":0,"annotation":%s`, krakowAnnotation)
			},
			refused: "stream_annotation_index",
		},
		"a citation also in the event that opens its part": {
			send: func(message *responsesMessage) {
				message.open(responsesAnnotation("https://example.com/1", "Zürich", 0, 0))
				message.text(0, zurichPart)
				message.open(krakowAnnotation)
				message.text(1, krakowPart)
				message.cite(1, krakowAnnotation)
			},
			cites: []citedSource{at(10, 16, "Kraków")},
		},
		"the second part opened first": {
			send: func(message *responsesMessage) {
				message.partEvent("response.content_part.added", 1, `"part":{"type":"output_text","text":"","annotations":[]}`)
			},
			refused: "stream_content_index_order",
		},
	} {
		t.Run(name, func(t *testing.T) {
			engine := protocolcodec.NewBuiltinEngine()
			decoder, err := engine.NewStream(responses, responses, llmprotocol.StreamContext{Context: t.Context(), Source: responses, Target: responses})
			require.NoError(t, err)
			message := newResponsesMessage()
			test.send(message)
			if test.refused != "" {
				_, _, _, err = decoder.Push([]byte(message.body.String()))
				require.Equal(t, test.refused, protocolCode(err), "%v", err)
				return
			}
			_, events, _, err := decoder.Push([]byte(message.stream()))
			require.NoError(t, err)
			_, last, _, err := decoder.Finalize(nil)
			require.NoError(t, err)
			_, rebuilt, err := rebuild(0, append(events, last...)...)
			require.NoError(t, err)
			encoded, err := engine.EncodeResponse(chat, *rebuilt, llmprotocol.Envelope{})
			require.NoError(t, err)
			got := gjson.GetBytes(encoded.Body, "choices.0.message")

			buffered, err := engine.TranslateResponse(responses, chat, []byte(message.object()), nil)
			require.NoError(t, err)
			require.JSONEq(t, gjson.GetBytes(buffered.Body, "choices.0.message").Raw, got.Raw)

			var cites []citedSource
			for _, annotation := range got.Get("annotations").Array() {
				cites = append(cites, readCitation(t, chat, got.Get("content").String(), annotation))
			}
			require.Equal(t, test.cites, cites)
		})
	}
}

// A citation that ends outside its own part is refused, streamed or not,
// though the part after it would make the joined text long enough. No decoder
// lets one through, and the rebuild does not turn it into a citation of the
// next part.
func TestCitationOutsideItsPartIsRefused(t *testing.T) {
	const responses = llmprotocol.OpenAIResponsesV1
	message := citedParts([]string{"A", "B"}, []string{responsesAnnotation("https://example.com", "AB", 0, 2)}, nil)
	engine := protocolcodec.NewBuiltinEngine()

	_, _, _, err := engine.DecodeResponse(responses, []byte(message.object()))
	require.Equal(t, "citation_range", protocolCode(err), "buffered: %v", err)

	decoder, err := engine.NewStream(responses, responses, llmprotocol.StreamContext{Context: t.Context(), Source: responses, Target: responses})
	require.NoError(t, err)
	_, _, _, err = decoder.Push([]byte(message.stream()))
	require.Equal(t, "citation_range", protocolCode(err), "streamed: %v", err)

	part := func(index int, text string, citations ...llmprotocol.Citation) llmprotocol.Event {
		return llmprotocol.Event{
			Type: llmprotocol.EventOutputTextDelta, ContentIndex: index, Delta: text,
			Content: &llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: citations},
		}
	}
	for _, events := range [][]llmprotocol.Event{
		{part(0, "A", llmprotocol.Citation{URL: "https://example.com", EndIndex: 2}), part(1, "B")},
		{part(0, "A"), part(1, "B", llmprotocol.Citation{URL: "https://example.com", StartIndex: -1, EndIndex: 1})},
	} {
		_, _, err = rebuild(1, events...)
		require.Equal(t, "citation_range", protocolCode(err), "rebuilt: %v", err)
	}
}

// A stream can cite a source for an answer without text. It is an answer all
// the same.
func TestRebuiltStreamOfOnlyACitation(t *testing.T) {
	const stream = `data: {"id":"r1","model":"m","choices":[{"index":0,"delta":{"role":"assistant","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/1","title":"Zürich","start_index":0,"end_index":0}}]},"finish_reason":"stop"}]}

data: [DONE]

`
	want := []citedSource{{title: "Zürich", url: "https://example.com/1"}}
	const chat = llmprotocol.OpenAIChatV1
	forEachGateway(t, citedConfig(t, "openai", true), func(t *testing.T, engine routing.Engine) {
		request := guardCacheRequest(chat, "__guarded__ which cities?", true)
		live := askCited(t, engine, chat, request(), stream)
		require.False(t, live.standalone)
		require.Equal(t, want, live.cites)
		cached := askCited(t, engine, chat, request(), stream)
		require.True(t, cached.standalone)
		require.Empty(t, cached.text)
		require.Equal(t, want, cached.cites)
	})
}

// The rebuild joins the text parts of an item, in the order of their indexes.
// A citation counts code points from the start of its part, so it moves with
// the part, whichever event brings it.
func TestSemanticStreamCitationsMoveWithTheirPart(t *testing.T) {
	const zurich, krakow, lodz = "In Zürich 😀. ", "Dann Kraków. ", "Łódź."
	// cite cites the words of a part's text, which it also takes as its title.
	cite := func(text, words string) llmprotocol.Citation {
		before, _, found := strings.Cut(text, words)
		require.True(t, found, "%q is not in %q", words, text)
		start := int64(len([]rune(before)))
		return llmprotocol.Citation{URL: "https://example.com", Title: words, StartIndex: start, EndIndex: start + int64(len([]rune(words)))}
	}
	started := func(item int, content *llmprotocol.Content) llmprotocol.Event {
		return llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: item, ItemID: fmt.Sprintf("msg_%d", item), Role: llmprotocol.RoleAssistant, Content: content}
	}
	delta := func(item, part int, text string, citations ...llmprotocol.Citation) llmprotocol.Event {
		return llmprotocol.Event{
			Type: llmprotocol.EventOutputTextDelta, ItemIndex: item, ContentIndex: part, Delta: text,
			Content: &llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: citations},
		}
	}
	first := started(0, nil)
	bare := delta(0, 0, zurich)
	bare.Content = nil
	refusal := delta(0, 1, "Not Málaga. ")
	refusal.Content.Kind = llmprotocol.ContentRefusal
	withRaw := func(event llmprotocol.Event) llmprotocol.Event {
		event.Content.Raw = json.RawMessage("[" + serverToolCitation + "]")
		return event
	}

	for name, test := range map[string]struct {
		events []llmprotocol.Event
		texts  []string // of each item
		cites  []string // the words each citation stands on, item by item
		raw    string
	}{
		"no citation": {
			events: []llmprotocol.Event{first, bare, delta(0, 1, krakow)},
			texts:  []string{zurich + krakow},
		},
		"a server tool's": {
			events: []llmprotocol.Event{first, withRaw(delta(0, 0, zurich))},
			texts:  []string{zurich}, raw: "[" + serverToolCitation + "]",
		},
		"a server tool's and a typed one": {
			events: []llmprotocol.Event{first, withRaw(delta(0, 0, zurich, cite(zurich, "Zürich")))},
			texts:  []string{zurich}, cites: []string{"Zürich"}, raw: "[" + serverToolCitation + "]",
		},
		"with the text": {
			events: []llmprotocol.Event{first, delta(0, 0, zurich, cite(zurich, "Zürich"))},
			texts:  []string{zurich}, cites: []string{"Zürich"},
		},
		"after the text": {
			events: []llmprotocol.Event{first, bare, delta(0, 0, "", cite(zurich, "Zürich"))},
			texts:  []string{zurich}, cites: []string{"Zürich"},
		},
		"two in one event": {
			events: []llmprotocol.Event{first, bare, delta(0, 1, krakow, cite(krakow, "Dann"), cite(krakow, "Kraków"))},
			texts:  []string{zurich + krakow}, cites: []string{"Dann", "Kraków"},
		},
		"on the item's start": {
			events: []llmprotocol.Event{
				started(0, &llmprotocol.Content{Kind: llmprotocol.ContentText, Text: zurich, Citations: []llmprotocol.Citation{cite(zurich, "Zürich")}}),
				delta(0, 0, krakow, cite(zurich+krakow, "Kraków")), delta(0, 1, lodz, cite(lodz, "Łódź")),
			},
			texts: []string{zurich + krakow + lodz}, cites: []string{"Zürich", "Kraków", "Łódź"},
		},
		"three parts": {
			events: []llmprotocol.Event{first, bare, delta(0, 1, krakow, cite(krakow, "Kraków")), delta(0, 2, "Łó"), delta(0, 2, "dź."), delta(0, 2, "", cite(lodz, "Łódź"))},
			texts:  []string{zurich + krakow + lodz}, cites: []string{"Kraków", "Łódź"},
		},
		"after the next part": {
			events: []llmprotocol.Event{first, bare, delta(0, 1, krakow), delta(0, 0, "", cite(zurich, "Zürich")), delta(0, 1, "", cite(krakow, "Kraków"))},
			texts:  []string{zurich + krakow}, cites: []string{"Zürich", "Kraków"},
		},
		"mixed and out of order": {
			events: []llmprotocol.Event{
				first, delta(0, 2, "Łó"), delta(0, 1, "", cite(krakow, "Kraków")), bare,
				delta(0, 2, "dź.", cite(lodz, "Łódź")), delta(0, 1, krakow), delta(0, 0, "", cite(zurich, "Zürich")),
			},
			texts: []string{zurich + krakow + lodz}, cites: []string{"Zürich", "Kraków", "Łódź"},
		},
		"a refusal in between": {
			events: []llmprotocol.Event{first, bare, refusal, delta(0, 2, krakow, cite(krakow, "Kraków"))},
			texts:  []string{zurich + krakow}, cites: []string{"Kraków"},
		},
		"two items": {
			events: []llmprotocol.Event{first, started(1, nil), bare, delta(1, 0, krakow, cite(krakow, "Kraków")), delta(0, 0, "", cite(zurich, "Zürich"))},
			texts:  []string{zurich, krakow}, cites: []string{"Zürich", "Kraków"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			state, response, err := rebuild(len(test.texts), test.events...)
			require.NoError(t, err)
			require.NoError(t, llmprotocol.ValidateResponse(*response, llmprotocol.DefaultPolicy().Limits))

			var texts, cites []string
			for _, item := range response.Output {
				for index := range item.Content {
					content := &item.Content[index]
					if content.Kind != llmprotocol.ContentText {
						require.Empty(t, content.Citations)
						continue
					}
					texts = append(texts, content.Text)
					require.Equal(t, test.raw, string(content.Raw))
					for index := range content.Citations {
						citation := &content.Citations[index]
						words := wordsAt(t, content.Text, citation.StartIndex, citation.EndIndex)
						assert.Equal(t, citation.Title, words)
						assert.Equal(t, "https://example.com", citation.URL)
						cites = append(cites, words)
					}
				}
			}
			require.Equal(t, test.texts, texts)
			require.Equal(t, test.cites, cites)

			// Each answer has citations of its own: a caller may move them.
			want, err := json.Marshal(response.Output)
			require.NoError(t, err)
			for _, item := range response.Output {
				for _, content := range item.Content {
					for index := range content.Citations {
						content.Citations[index].StartIndex += 50
					}
				}
			}
			second, err := state.response()
			require.NoError(t, err)
			got, err := json.Marshal(second.Output)
			require.NoError(t, err)
			require.JSONEq(t, string(want), string(got))
		})
	}
}

// The output of a stream that broke off is estimated from the text it got to.
func TestAbortedStreamEstimateReadsEveryTextPart(t *testing.T) {
	const first, second = "The first part of the answer. ", "And the second part, which the stream did not finish"
	state := &semanticResponseStreamState{items: make(map[int]*semanticStreamItem)}
	for _, event := range []llmprotocol.Event{
		{ContentIndex: 0, Delta: first[:10]},
		{ContentIndex: 1, Delta: second[:20]},
		{ContentIndex: 0, Delta: first[10:]},
		{ContentIndex: 1, Delta: second[20:]},
	} {
		event.Type = llmprotocol.EventOutputTextDelta
		state.observe([]llmprotocol.Event{event})
	}
	_, err := state.response()
	require.Error(t, err)
	require.Equal(t, contextcompression.EstimateTokens(first+second), estimateAbortedLooperOutputTokens(state))
}
