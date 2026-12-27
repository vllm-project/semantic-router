package extproc

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

const guardNoteHead = responseGuardNote + "\n\n"

// notingGuardRun is the outcome of one annotating rule with details.
func notingGuardRun() *responseGuardRun {
	return &responseGuardRun{rules: []responseGuardRuleRun{{
		action: config.ResponseGuardAnnotate, details: true, codes: []string{headers.WarningGuard},
	}}}
}

func contentBlock(kind llmprotocol.ContentKind, text string, citations ...llmprotocol.Citation) llmprotocol.Content {
	return llmprotocol.Content{Kind: kind, Text: text, Citations: citations}
}

func toolCallBlock(name, arguments string) llmprotocol.Content {
	return llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{Name: name, Arguments: arguments}}
}

func outputItem(role llmprotocol.Role, content ...llmprotocol.Content) llmprotocol.OutputItem {
	return llmprotocol.OutputItem{Role: role, Content: content}
}

func citedText(t *testing.T, block llmprotocol.Content, index int) string {
	t.Helper()
	if index >= len(block.Citations) {
		t.Fatalf("the block has %d citations, want one at index %d", len(block.Citations), index)
	}
	citation, runes := block.Citations[index], []rune(block.Text)
	if citation.StartIndex < 0 || citation.EndIndex > int64(len(runes)) || citation.StartIndex > citation.EndIndex {
		t.Fatalf("citation %d..%d lies outside a text of %d code points", citation.StartIndex, citation.EndIndex, len(runes))
	}
	return string(runes[citation.StartIndex:citation.EndIndex])
}

// Each case builds one choice about city, with head in front of the block
// that takes the note: the answer as the backend gave it when head is empty,
// and the answer a client receives when head is the note and its blank line.
func TestResponseGuardNoteStandsOnceAtTheHeadOfEachChoice(t *testing.T) {
	const (
		assistant = llmprotocol.RoleAssistant
		text      = llmprotocol.ContentText
		refusal   = llmprotocol.ContentRefusal
		reasoning = llmprotocol.ContentReasoning
	)
	for _, test := range []struct {
		name  string
		build func(head, city string) []llmprotocol.OutputItem
	}{
		{"one text block", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(text, head+"The capital is "+city+"."))}
		}},
		{"two text blocks", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(text, head+"The capital is "), contentBlock(text, city+"."))}
		}},
		{"a refusal before a text block", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(refusal, head+"I can't name "+city+". "), contentBlock(text, "Ask about another city."))}
		}},
		{"a text block before a refusal", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(text, head+"It may be "+city+". "), contentBlock(refusal, "I can't confirm that."))}
		}},
		{"reasoning before two text blocks", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(reasoning, "Recall the capital."), contentBlock(text, head+"It is "), contentBlock(text, city+"."))}
		}},
		{"an empty text block before a text block", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(text, head), contentBlock(text, city+"."))}
		}},
		{"a tool call after the text", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{outputItem(assistant, contentBlock(text, head+"Looking up "+city+"."), toolCallBlock("lookup", `{"city":"`+city+`"}`))}
		}},
		{"text in two assistant items after other items", func(head, city string) []llmprotocol.OutputItem {
			return []llmprotocol.OutputItem{
				outputItem(llmprotocol.RoleTool, contentBlock(text, city+", population 2.1 million.")),
				outputItem(assistant, contentBlock(reasoning, "Recall the capital.")),
				outputItem(assistant, contentBlock(text, head+"It is ")),
				outputItem(assistant, contentBlock(text, city+".")),
			}
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			response := &llmprotocol.Response{
				Output:       test.build("", "Paris"),
				Alternatives: [][]llmprotocol.OutputItem{test.build("", "Lyon"), test.build("", "Nice")},
			}
			want := [][]llmprotocol.OutputItem{test.build(guardNoteHead, "Paris"), test.build(guardNoteHead, "Lyon"), test.build(guardNoteHead, "Nice")}
			changed, codes := notingGuardRun().prependNotes(response)
			if !changed || len(codes) != 1 || codes[0] != headers.WarningGuard {
				t.Fatalf("prependNotes = %v, %v, want a change and the %s warning", changed, codes, headers.WarningGuard)
			}
			if response.Generation != 1 {
				t.Errorf("generation = %d, want it raised once", response.Generation)
			}
			if got := append([][]llmprotocol.OutputItem{response.Output}, response.Alternatives...); !reflect.DeepEqual(got, want) {
				t.Errorf("the noted choices are\n%s\nwant\n%s", asJSON(t, got), asJSON(t, want))
			}
		})
	}
}

func TestResponseGuardNoteMovesTheCitationsOfItsBlock(t *testing.T) {
	// The answer with head in front of it and the first block's citations at shift.
	answer := func(head string, shift int64) []llmprotocol.OutputItem {
		return []llmprotocol.OutputItem{outputItem(
			llmprotocol.RoleAssistant,
			contentBlock(
				llmprotocol.ContentText, head+"Paris is the capital of France. ",
				llmprotocol.Citation{URL: "https://example.com/paris", Title: "Paris", StartIndex: shift, EndIndex: shift + 5},
				llmprotocol.Citation{URL: "https://example.com/france", Title: "France", StartIndex: shift + 24, EndIndex: shift + 30},
			),
			contentBlock(
				llmprotocol.ContentText, "It lies on the Seine.",
				llmprotocol.Citation{URL: "https://example.com/seine", Title: "Seine", StartIndex: 15, EndIndex: 20},
			),
		)}
	}
	response := &llmprotocol.Response{Output: answer("", 0)}
	stored := response.Output[0].Content[0].Citations
	if changed, _ := notingGuardRun().prependNotes(response); !changed {
		t.Fatal("prependNotes reports no change")
	}
	if want := answer(guardNoteHead, int64(utf8.RuneCountInString(guardNoteHead))); !reflect.DeepEqual(response.Output, want) {
		t.Errorf("the noted answer is\n%s\nwant\n%s", asJSON(t, response.Output), asJSON(t, want))
	}
	first, second := response.Output[0].Content[0], response.Output[0].Content[1]
	for index, want := range []string{"Paris", "France"} {
		if got := citedText(t, first, index); got != want {
			t.Errorf("citation %d of the first block covers %q, want %q", index, got, want)
		}
	}
	if got := citedText(t, second, 0); got != "Seine" {
		t.Errorf("the second block's citation covers %q, want \"Seine\"", got)
	}
	if want := answer("", 0)[0].Content[0].Citations; !reflect.DeepEqual(stored, want) {
		t.Errorf("the caller's citations became %+v, want them as they were: %+v", stored, want)
	}
}

// A note is counted in code points, as citation offsets are, not in bytes:
// this prefix and its blank line are 24 code points in 29 bytes.
func TestPrependedTextMovesCitationsByCodePoints(t *testing.T) {
	const prefix, answer = "⚠ Réponse non vérifiée", "Paris is the capital of France."
	output := []llmprotocol.OutputItem{outputItem(llmprotocol.RoleAssistant, contentBlock(
		llmprotocol.ContentText, answer, llmprotocol.Citation{URL: "https://example.com/paris", StartIndex: 0, EndIndex: 5},
	))}
	if !prependSemanticOutputText(output, prefix) {
		t.Fatal("prependSemanticOutputText reports no change")
	}
	block := output[0].Content[0]
	if block.Text != prefix+"\n\n"+answer {
		t.Fatalf("the text is %q, want the prefix, a blank line and the answer", block.Text)
	}
	if got := citedText(t, block, 0); got != "Paris" || block.Citations[0].StartIndex != 24 || block.Citations[0].EndIndex != 29 {
		t.Errorf("the citation is %d..%d on %q, want 24..29 on \"Paris\"", block.Citations[0].StartIndex, block.Citations[0].EndIndex, got)
	}
}

func TestResponseGuardNoteLeavesAnAnswerWithoutTextAsItIs(t *testing.T) {
	answer := func() []llmprotocol.OutputItem {
		return []llmprotocol.OutputItem{outputItem(
			llmprotocol.RoleAssistant, contentBlock(llmprotocol.ContentReasoning, "Call the tool."), toolCallBlock("lookup", `{"city":"Paris"}`),
		)}
	}
	response := &llmprotocol.Response{Output: answer()}
	if changed, codes := notingGuardRun().prependNotes(response); changed || codes != nil {
		t.Errorf("prependNotes = %v, %v, want no change", changed, codes)
	}
	if want := answer(); response.Generation != 0 || !reflect.DeepEqual(response.Output, want) {
		t.Errorf("the answer became generation %d\n%s\nwant generation 0 and\n%s", response.Generation, asJSON(t, response.Output), asJSON(t, want))
	}
}

const (
	twoBlockMessagesAnswer = `{"id":"msg_1","type":"message","role":"assistant","model":"guarded-model-instruct","content":[{"type":"text","text":"The capital of France is "},{"type":"text","text":"Paris."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":6}}`
	twoBlockMessagesStream = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"guarded-model-instruct\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"The capital of France is \"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Paris.\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":6}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	citedChatAnswer = `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"guarded-model-instruct","choices":[{"index":0,"message":{"role":"assistant","content":"Paris is the capital of France.","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.com/paris","title":"Paris","start_index":0,"end_index":5}}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17}}`
)

// answerGuardedReply sends one request to the guarded decision and returns the
// body the client receives for the backend's reply.
func answerGuardedReply(t *testing.T, engine routing.Engine, format llmprotocol.WireFormat, prompt string, stream bool, reply string) string {
	t.Helper()
	plan, err := engine.Plan(t.Context(), guardCacheRequest(format, prompt, stream)())
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	t.Cleanup(func() { plan.Finish(nil) })
	if plan.Immediate != nil {
		t.Fatalf("the Router answered the request itself: %d %s", plan.Immediate.Status, plan.Immediate.Body)
	}
	contentType := "application/json"
	if stream {
		contentType = "text/event-stream"
	}
	out, err := engine.Respond(t.Context(), plan, &routing.UpstreamResponse{
		Status: 200, Header: routing.Header{{Name: "content-type", Value: contentType}}, Body: strings.NewReader(reply),
	})
	if err != nil {
		t.Fatalf("respond: %v", err)
	}
	body := drainResponse(t, out)
	if out.Status != 200 {
		t.Fatalf("reply = %d %s, want the answer", out.Status, body)
	}
	return body
}

// messagesTextBlocks decodes a Messages reply, one body or a stream, and
// lists the text of its text blocks in order.
func messagesTextBlocks(t *testing.T, body string, stream bool) []string {
	t.Helper()
	engine := protocolcodec.NewBuiltinEngine()
	var response llmprotocol.Response
	var err error
	if stream {
		response, _, err = engine.DecodeResponseStream(llmprotocol.AnthropicMessagesV1, []byte(body), llmprotocol.StreamContext{Context: t.Context()})
	} else {
		response, _, _, err = engine.DecodeResponse(llmprotocol.AnthropicMessagesV1, []byte(body))
	}
	if err != nil {
		t.Fatalf("decode the reply %s: %v", body, err)
	}
	var texts []string
	for _, item := range response.Output {
		for _, block := range item.Content {
			if block.Kind == llmprotocol.ContentText {
				texts = append(texts, block.Text)
			}
		}
	}
	return texts
}

// A Messages answer in two text blocks reaches the client with one note, in
// front of the first block, as one body and as a held stream. Through both
// gateway modes.
func TestANotedAnswerInTwoTextBlocksCarriesOneNote(t *testing.T) {
	document := strings.NewReplacer(
		"api_format: openai", "api_format: anthropic", "provider: vllm", "provider: anthropic",
	).Replace(guardCacheConfig)
	if !strings.Contains(document, "api_format: anthropic") || !strings.Contains(document, "provider: anthropic") {
		t.Fatal("guardCacheConfig no longer has the OpenAI backend this test turns into a Messages backend")
	}
	cfg, err := config.ParseYAMLBytes([]byte(document))
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	for mode, engineFor := range looperAdapters {
		for _, stream := range []bool{false, true} {
			t.Run(mode+map[bool]string{false: "/one body", true: "/held stream"}[stream], func(t *testing.T) {
				reply := twoBlockMessagesAnswer
				if stream {
					reply = twoBlockMessagesStream
				}
				body := answerGuardedReply(t, engineFor(newParityRouter(t, cfg)), llmprotocol.AnthropicMessagesV1, "__guarded__ __note__ capital of France?", stream, reply)
				want := []string{guardNoteHead + "The capital of France is ", "Paris."}
				if got := messagesTextBlocks(t, body, stream); !slices.Equal(got, want) {
					t.Fatalf("the reply has the text blocks %q, want %q", got, want)
				}
			})
		}
	}
}

// A note a rule writes for a later choice heads every choice. Each choice
// then has the note once, and its citation still on the text it covered.
func TestANoteOnEveryChoiceMovesEachChoicesCitation(t *testing.T) {
	decider, _ := newAnswerJailbreakDecider(unsafeAnswer)
	guard := jailbreakGuard(config.ResponseGuardAnnotate, "")
	guard.Rules[0].Details = true
	cfg := &config.RouterConfig{}
	cfg.KeywordRules = []config.KeywordRule{responseStageKeyword()}
	cfg.JailbreakRules = []config.JailbreakRule{responseStageRule()}
	cfg.Decisions = []config.Decision{keywordDecision(responseStageRouteName, guardPlugin(guard))}
	router, ctx := routerWithSelectedDecision(cfg, responseStageClassifier(t, cfg, decider), responseStageRouteName)
	ctx.SourceFormat, ctx.TargetFormat = llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1

	// Each choice cites its last word.
	answers := []string{benignAnswer, unsafeAnswer}
	cited := make([]string, len(answers))
	choices := make([]string, len(answers))
	for index, answer := range answers {
		words := strings.Fields(answer)
		cited[index] = words[len(words)-1]
		end := utf8.RuneCountInString(answer)
		citation := map[string]any{"type": "url_citation", "url_citation": map[string]any{
			"url": "https://example.com/source", "title": "Source",
			"start_index": end - utf8.RuneCountInString(cited[index]), "end_index": end,
		}}
		choices[index] = asJSON(t, map[string]any{
			"index": index, "finish_reason": "stop",
			"message": map[string]any{"role": "assistant", "content": answer, "annotations": []any{citation}},
		})
	}
	body := []byte(`{"id":"response_1","model":"source-model","choices":[` + strings.Join(choices, ",") + `]}`)
	response, err := router.decodeClientResponse(body, ctx)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}

	plan := router.prepareResponsePolicy(ctx, response, body)
	assertDelivered(t, ctx, plan, headers.WarningJailbreak)
	var reply struct {
		Choices []struct {
			Message struct {
				Content     string
				Annotations []struct {
					URLCitation struct {
						StartIndex *int `json:"start_index"`
						EndIndex   *int `json:"end_index"`
					} `json:"url_citation"`
				}
			}
		}
	}
	if err := json.Unmarshal(plan.finalBody, &reply); err != nil || len(reply.Choices) != len(answers) {
		t.Fatalf("reply %s (%v), want %d choices", plan.finalBody, err, len(answers))
	}
	for index, choice := range reply.Choices {
		content := choice.Message.Content
		if !strings.HasPrefix(content, "[Safety Warning]") || strings.Count(content, "[Safety Warning]") != 1 ||
			!strings.HasSuffix(content, "\n\n"+answers[index]) {
			t.Fatalf("choice %d = %q, want the note once, in front of %q", index, content, answers[index])
		}
		if len(choice.Message.Annotations) != 1 {
			t.Fatalf("choice %d has %d citations, want its one: %s", index, len(choice.Message.Annotations), plan.finalBody)
		}
		citation := choice.Message.Annotations[0].URLCitation
		if citation.StartIndex == nil || citation.EndIndex == nil {
			t.Fatalf("choice %d: the citation has no indexes: %s", index, plan.finalBody)
		}
		if runes := []rune(content); *citation.StartIndex < 0 || *citation.EndIndex > len(runes) || *citation.StartIndex > *citation.EndIndex ||
			string(runes[*citation.StartIndex:*citation.EndIndex]) != cited[index] {
			t.Errorf("choice %d: the citation is %d..%d of %q, want it on %q", index, *citation.StartIndex, *citation.EndIndex, content, cited[index])
		}
	}
}

// A cited Chat answer reaches the client with the note in front of it and
// the citation still on the text it covered; without a note the answer and
// its citation are as the backend sent them. Through both gateway modes.
func TestANotedAnswerKeepsItsCitationOnTheCitedText(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(guardCacheConfig))
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	const answer = "Paris is the capital of France."
	for mode, engineFor := range looperAdapters {
		for _, test := range []struct {
			name, prompt, content string
			start, end            int
		}{
			{"no note", "__guarded__ capital of France?", answer, 0, 5},
			{"a note", "__guarded__ __note__ capital of France?", guardNoteHead + answer, 60, 65},
		} {
			t.Run(mode+"/"+test.name, func(t *testing.T) {
				body := answerGuardedReply(t, engineFor(newParityRouter(t, cfg)), llmprotocol.OpenAIChatV1, test.prompt, false, citedChatAnswer)
				var reply struct {
					Choices []struct {
						Message struct {
							Content     string
							Annotations []struct {
								Type        string
								URLCitation struct {
									URL        string
									Title      string
									StartIndex *int `json:"start_index"`
									EndIndex   *int `json:"end_index"`
								} `json:"url_citation"`
							}
						}
					}
				}
				if err := json.Unmarshal([]byte(body), &reply); err != nil || len(reply.Choices) != 1 || len(reply.Choices[0].Message.Annotations) != 1 {
					t.Fatalf("reply %s (%v), want one choice with one citation", body, err)
				}
				message := reply.Choices[0].Message
				if message.Content != test.content {
					t.Fatalf("content = %q, want %q", message.Content, test.content)
				}
				citation := message.Annotations[0].URLCitation
				if message.Annotations[0].Type != "url_citation" || citation.URL != "https://example.com/paris" || citation.Title != "Paris" ||
					citation.StartIndex == nil || citation.EndIndex == nil {
					t.Fatalf("the citation is %s, want the backend's url_citation with both indexes", asJSON(t, message.Annotations[0]))
				}
				if *citation.StartIndex != test.start || *citation.EndIndex != test.end || string([]rune(message.Content)[test.start:test.end]) != "Paris" {
					t.Errorf("the citation is %d..%d, want %d..%d on \"Paris\"", *citation.StartIndex, *citation.EndIndex, test.start, test.end)
				}
			})
		}
	}
}

// replyText is one text of a reply as its client reads it, a Chat choice's
// content or a Responses output_text, with the url_citations on it. A text
// that has no annotations field has nil Citations.
type replyText struct {
	Text      string
	Citations []replySpan
}

// replySpan is one url_citation; Start and End count code points of the text.
type replySpan struct {
	URL, Title string
	Start, End int
}

// wireCitation holds a url_citation's fields, which Chat nests under
// url_citation and Responses writes beside the annotation's type.
type wireCitation struct {
	URL        string
	Title      string
	StartIndex *int `json:"start_index"`
	EndIndex   *int `json:"end_index"`
}

// citedSpans reads one text's annotations field: nil when the reply has no
// such field, else its url_citations.
func citedSpans(t *testing.T, field json.RawMessage, nested bool) []replySpan {
	t.Helper()
	if field == nil {
		return nil
	}
	var annotations []struct {
		Type string
		wireCitation
		Nested *wireCitation `json:"url_citation"`
	}
	if err := json.Unmarshal(field, &annotations); err != nil {
		t.Fatalf("annotations %s: %v", field, err)
	}
	spans := make([]replySpan, len(annotations))
	for index, annotation := range annotations {
		citation := annotation.wireCitation
		if nested && annotation.Nested != nil {
			citation = *annotation.Nested
		}
		if annotation.Type != "url_citation" || nested != (annotation.Nested != nil) || citation.StartIndex == nil || citation.EndIndex == nil {
			t.Fatalf("annotations %s, want url_citations with both indexes (nested: %t)", field, nested)
		}
		spans[index] = replySpan{citation.URL, citation.Title, *citation.StartIndex, *citation.EndIndex}
	}
	return spans
}

// chatReplyTexts decodes a buffered Chat reply into one text per choice.
func chatReplyTexts(t *testing.T, body string) []replyText {
	t.Helper()
	var reply struct {
		Choices []struct {
			Index        *int
			FinishReason string `json:"finish_reason"`
			Message      struct {
				Role        string
				Content     *string
				Annotations json.RawMessage
			}
		}
	}
	if err := json.Unmarshal([]byte(body), &reply); err != nil {
		t.Fatalf("reply %s: %v", body, err)
	}
	texts := make([]replyText, len(reply.Choices))
	for position, choice := range reply.Choices {
		message := choice.Message
		if choice.Index == nil || *choice.Index != position || choice.FinishReason != "stop" || message.Role != "assistant" || message.Content == nil {
			t.Fatalf("choice %d of %s, want the assistant's stopped answer at that index", position, body)
		}
		texts[position] = replyText{*message.Content, citedSpans(t, message.Annotations, true)}
	}
	return texts
}

// responsesReplyTexts decodes a buffered Responses reply of one assistant
// message into one text per output_text part.
func responsesReplyTexts(t *testing.T, body string) []replyText {
	t.Helper()
	var reply struct {
		Output []struct {
			Type, Role, Status string
			Content            []struct {
				Type        string
				Text        *string
				Annotations json.RawMessage
			}
		}
	}
	if err := json.Unmarshal([]byte(body), &reply); err != nil || len(reply.Output) != 1 ||
		reply.Output[0].Type != "message" || reply.Output[0].Role != "assistant" || reply.Output[0].Status != "completed" {
		t.Fatalf("reply %s (%v), want one completed assistant message", body, err)
	}
	parts := reply.Output[0].Content
	texts := make([]replyText, len(parts))
	for position, part := range parts {
		if part.Type != "output_text" || part.Text == nil {
			t.Fatalf("part %d of %s, want an output_text", position, body)
		}
		texts[position] = replyText{*part.Text, citedSpans(t, part.Annotations, false)}
	}
	return texts
}

// assertReplyTexts fails unless got is want and every citation in it covers
// the word its title names.
func assertReplyTexts(t *testing.T, got, want []replyText) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("texts = %s, want %s", asJSON(t, got), asJSON(t, want))
	}
	for _, text := range got {
		runes := []rune(text.Text)
		for _, citation := range text.Citations {
			if citation.Start < 0 || citation.End > len(runes) || citation.Start > citation.End ||
				string(runes[citation.Start:citation.End]) != citation.Title {
				t.Errorf("the citation %d..%d of %q is not on %q", citation.Start, citation.End, text.Text, citation.Title)
			}
		}
	}
}

// checkGuardedCacheReplies sends one buffered request to the guarded decision
// through each gateway mode, without and with a note, then sends the same
// request again for the response cache to answer. check gets each of the two
// bodies with the text a note puts in front of an answer, "" without a note.
func checkGuardedCacheReplies(
	t *testing.T, format llmprotocol.WireFormat, document, answer string, check func(t *testing.T, body, head string),
) {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(document))
	if err != nil {
		t.Fatalf("parse config: %v", err)
	}
	for mode, engineFor := range looperAdapters {
		for _, test := range []struct{ name, prompt, head string }{
			{"no note", "__guarded__ French cities?", ""},
			{"a note", "__guarded__ __note__ French cities?", guardNoteHead},
		} {
			t.Run(mode+"/"+test.name, func(t *testing.T) {
				engine := engineFor(newParityRouter(t, cfg))
				miss := answerGuardedReply(t, engine, format, test.prompt, false, answer)
				t.Run("miss", func(t *testing.T) { check(t, miss, test.head) })

				hit := answerGuardedRequest(t, engine, guardCacheRequest(format, test.prompt, false), false, true)
				replay := drainResponse(t, hit)
				if hit.Status != 200 {
					t.Fatalf("replay = %d %s, want the cached answer", hit.Status, replay)
				}
				t.Run("replay", func(t *testing.T) { check(t, replay, test.head) })
			})
		}
	}
}

// A Chat answer in three choices, the middle one empty, reads the same on the
// cache miss and on the replay. Without a note it is as the backend sent it.
// With one, the note and its blank line head each choice once and are all of
// the empty choice, and each citation is still on its city.
func TestResponseCacheKeepsCitedChatChoices(t *testing.T) {
	const answer = `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"guarded-model-instruct","choices":[` +
		`{"index":0,"message":{"role":"assistant","content":"Paris.","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.org/paris","title":"Paris","start_index":0,"end_index":5}}]},"finish_reason":"stop"},` +
		`{"index":1,"message":{"role":"assistant","content":""},"finish_reason":"stop"},` +
		`{"index":2,"message":{"role":"assistant","content":"Café à Lyon.","annotations":[{"type":"url_citation","url_citation":{"url":"https://example.org/lyon","title":"Lyon","start_index":7,"end_index":11}}]},"finish_reason":"stop"}]}`
	checkGuardedCacheReplies(t, llmprotocol.OpenAIChatV1, guardCacheConfig, answer, func(t *testing.T, body, head string) {
		shift := utf8.RuneCountInString(head)
		assertReplyTexts(t, chatReplyTexts(t, body), []replyText{
			{head + "Paris.", []replySpan{{"https://example.org/paris", "Paris", shift, shift + 5}}},
			{head, nil},
			{head + "Café à Lyon.", []replySpan{{"https://example.org/lyon", "Lyon", shift + 7, shift + 11}}},
		})
	})
}

// A Responses answer of two cited texts likewise, on the miss and on the
// replay: the note heads the first text only and that text's citation moves
// with it; the second text and its citation are as the backend sent them.
func TestResponseCacheKeepsCitedResponsesTexts(t *testing.T) {
	document := strings.Replace(guardCacheConfig, "api_format: openai", "api_format: responses", 1)
	if document == guardCacheConfig {
		t.Fatal("guardCacheConfig has no OpenAI backend to switch to Responses")
	}
	const answer = `{"id":"resp_1","object":"response","model":"guarded-model-instruct","status":"completed","output":[{"type":"message","id":"msg_1","role":"assistant","status":"completed","content":[` +
		`{"type":"output_text","text":"À Paris.","annotations":[{"type":"url_citation","url":"https://example.org/paris","title":"Paris","start_index":2,"end_index":7}]},` +
		`{"type":"output_text","text":"Lyon.","annotations":[{"type":"url_citation","url":"https://example.org/lyon","title":"Lyon","start_index":0,"end_index":4}]}]}]}`
	checkGuardedCacheReplies(t, llmprotocol.OpenAIResponsesV1, document, answer, func(t *testing.T, body, head string) {
		shift := utf8.RuneCountInString(head)
		assertReplyTexts(t, responsesReplyTexts(t, body), []replyText{
			{head + "À Paris.", []replySpan{{"https://example.org/paris", "Paris", shift + 2, shift + 7}}},
			{"Lyon.", []replySpan{{"https://example.org/lyon", "Lyon", 0, 4}}},
		})
	})
}
