package extproc

import (
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// generatedImage is a completed image generation block, client-visible
// output the guard cannot read as text.
func generatedImage() llmprotocol.Content {
	result := "aGk="
	return llmprotocol.Content{Kind: llmprotocol.ContentGeneratedImage, GeneratedImage: &llmprotocol.GeneratedImage{
		Status: llmprotocol.ImageGenerationCompleted, Result: &result,
	}}
}

// withContent is response with blocks appended to its primary assistant item.
func withContent(response *llmprotocol.Response, blocks ...llmprotocol.Content) *llmprotocol.Response {
	response.Output[0].Content = append(response.Output[0].Content, blocks...)
	return response
}

// strictResponseJailbreakRule is the response-stage jailbreak rule with
// on_unscanned: match: an answer it read only in part matches.
func strictResponseJailbreakRule() config.JailbreakRule {
	rule := responseStageRule()
	rule.OnUnscanned = config.SystemOneUnscannedMatch
	return rule
}

// A guard that must read the whole answer does not pass an answer whose
// image it never read on a clean read of the text alone (#6809): text with an
// image, an image alone, and tool calls with an image all resolve as the
// rule's on_unscanned says, and an answer of text alone passes as before.
func TestResponseGuardDoesNotPassOutputThatIsNotTextAsFullyRead(t *testing.T) {
	for _, tc := range []struct {
		name     string
		response func() *llmprotocol.Response
		blocked  bool
		asked    bool
	}{
		{"text only", func() *llmprotocol.Response { return hallucinationAssistantResponse(benignAnswer) }, false, true},
		{"text and image", func() *llmprotocol.Response {
			return withContent(hallucinationAssistantResponse(benignAnswer), generatedImage())
		}, true, true},
		{"image only", func() *llmprotocol.Response {
			return &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{generatedImage()}}}}
		}, true, false},
		{"tool call and image", func() *llmprotocol.Response {
			return withContent(assistantToolCallResponse("render", `{"subject":"a cat"}`, ""), generatedImage())
		}, true, true},
		{"text and a later generated image item", func() *llmprotocol.Response {
			return &llmprotocol.Response{Output: []llmprotocol.OutputItem{
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: benignAnswer}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{generatedImage()}},
			}}
		}, true, true},
		{"audio", func() *llmprotocol.Response {
			return withContent(hallucinationAssistantResponse(benignAnswer), llmprotocol.Content{Kind: llmprotocol.ContentAudio, MediaType: "audio/wav", Data: "UklGRg=="})
		}, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			decider, calls := newCountingJailbreakDecider(0.01)
			router, ctx := newResponseStageRouter(t, decider, "", config.ResponseGuardBlock, strictResponseJailbreakRule())

			plan := guardResponse(t, router, ctx, tc.response())

			if tc.blocked {
				assertBlockedWith(t, plan, "jailbreak content detected")
			} else {
				assertDelivered(t, ctx, plan, "")
			}
			if asked := calls.Load() > 0; asked != tc.asked {
				t.Fatalf("decision model asked = %v, want %v", asked, tc.asked)
			}
		})
	}
}

// An unread block in a later choice affects that choice's rule evaluation.
// The primary choice has already passed, and the later choice refuses them all.
func TestResponseGuardKeepsIncompleteCoveragePerChoice(t *testing.T) {
	decider, calls := newCountingJailbreakDecider(0.01)
	router, ctx := newResponseStageRouter(t, decider, "", config.ResponseGuardBlock, strictResponseJailbreakRule())
	response := hallucinationAssistantResponse(benignAnswer)
	alternative := withContent(hallucinationAssistantResponse(benignAnswer), generatedImage())
	response.Alternatives = [][]llmprotocol.OutputItem{alternative.Output}

	plan := guardResponse(t, router, ctx, response)

	assertBlockedWith(t, plan, "jailbreak content detected")
	if calls.Load() != 2 || len(ctx.ResponseGuard.alternatives) != 1 ||
		ctx.ResponseGuard.rules[0].action != "" || ctx.ResponseGuard.alternatives[0].blocking() == nil {
		t.Fatalf("each choice must be read with its own coverage: reads=%d, guard=%+v", calls.Load(), ctx.ResponseGuard)
	}
}

// A guard rule over a signal whose on_unscanned is unknown, such as a
// hallucination rule, is undecided over an answer it read in part: the
// guard's on_unknown flags it unverified rather than pass it as checked.
func TestResponseGuardFlagsAPartlyReadAnswerAsUnverified(t *testing.T) {
	for _, tc := range []struct {
		name     string
		response *llmprotocol.Response
		warnings string
	}{
		{"text only", hallucinationAssistantResponse("The Eiffel Tower is 330 meters tall."), ""},
		{"text and image", withContent(hallucinationAssistantResponse("The Eiffel Tower is 330 meters tall."), generatedImage()), headers.WarningUnverifiedFactual},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server, _ := newHallucinationDecider(nil, false)
			router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardAnnotate, false, ""))

			assertDelivered(t, ctx, guardResponse(t, router, ctx, tc.response), tc.warnings)
		})
	}
}

// A response-stage jailbreak rule keeps its best_effort default: it decides
// on the text it read, so an image beside a clean text passes and an attack
// in the text is still found.
func TestResponseGuardBestEffortDecidesOnTheTextBesideAnImage(t *testing.T) {
	router, ctx := newResponseStageRouter(t, newJailbreakDecider(0.01), "", config.ResponseGuardBlock)
	assertDelivered(t, ctx, guardResponse(t, router, ctx, withContent(hallucinationAssistantResponse(benignAnswer), generatedImage())), "")

	router, ctx = newResponseStageRouter(t, newJailbreakDecider(0.95), "", config.ResponseGuardBlock)
	assertBlockedWith(t, guardResponse(t, router, ctx, withContent(hallucinationAssistantResponse(unsafeAnswer), generatedImage())), "jailbreak content detected")
}

// anthropicServerToolStream is a Messages stream whose answer is a provider
// web search call, its result, and text: the search blocks are client-visible
// output the guard cannot read as text.
func anthropicServerToolStream(text string) [][]byte {
	events := []string{
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"source-model","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":2,"output_tokens":0}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"cats\"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","title":"Cats","url":"https://example.com/cats","encrypted_content":"EqQBCioIBxgC","page_age":null}]}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"` + text + `"}}`,
		`{"type":"content_block_stop","index":2}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}`,
		`{"type":"message_stop"}`,
	}
	var body []byte
	for _, event := range events {
		kind := strings.SplitN(strings.TrimPrefix(event, `{"type":"`), `"`, 2)[0]
		body = append(body, "event: "+kind+"\ndata: "+event+"\n\n"...)
	}
	return [][]byte{body}
}

// A held stream is read the same way: its server tool blocks are output the
// guard did not read. With on_unscanned set to match, the guard sends its
// block message as a finished answer and lets a text-only stream pass.
func TestHeldStreamDoesNotPassOutputThatIsNotTextAsFullyRead(t *testing.T) {
	format := llmprotocol.AnthropicMessagesV1
	router, ctx := newResponseStageRouter(t, newJailbreakDecider(0.01), "", config.ResponseGuardBlock, strictResponseJailbreakRule())
	streamingClient(ctx, format)
	answerHeaders(t, router, ctx, "text/event-stream")

	client, _ := answerBody(t, router, ctx, anthropicServerToolStream(benignAnswer))

	assertBlockedStream(t, format, client, "Response blocked: jailbreak content detected in LLM output", benignAnswer)

	router, ctx = newResponseStageRouter(t, newJailbreakDecider(0.01), "", config.ResponseGuardBlock, strictResponseJailbreakRule())
	streamingClient(ctx, format)
	answerHeaders(t, router, ctx, "text/event-stream")
	client, _ = answerBody(t, router, ctx, whole(streamOf(format, benignAnswer)))
	if !strings.Contains(client, benignAnswer) || ctx.ResponseGuard.blocking() != nil {
		t.Fatalf("client stream = %s, want the text-only answer passed", client)
	}
}

// A guard that neither blocks nor writes notes reads a live stream once it
// ended, and records the partly read answer's warning.
func TestLiveStreamRecordsAPartlyReadAnswer(t *testing.T) {
	format := llmprotocol.AnthropicMessagesV1
	router, ctx := newResponseStageRouter(t, newJailbreakDecider(0.01), "", config.ResponseGuardAnnotate, strictResponseJailbreakRule())
	streamingClient(ctx, format)
	answerHeaders(t, router, ctx, "text/event-stream")

	client, _ := answerBody(t, router, ctx, anthropicServerToolStream(benignAnswer))

	if !strings.Contains(client, benignAnswer) {
		t.Fatalf("client stream = %s, want the answer as it streamed", client)
	}
	if got := ctx.ResponseGuard.warnings(); len(got) != 1 || got[0] != headers.WarningJailbreak {
		t.Fatalf("warnings = %v, want %q for the partly read answer", got, headers.WarningJailbreak)
	}
}

// A finding in the text the guard did read is kept when the answer also has
// output it cannot read: an ungrounded span still blocks or warns, and a
// jailbreak still blocks even when on_unscanned would otherwise settle the
// rule as no_match or unknown.
func TestResponseGuardKeepsATextFindingBesideUnreadOutput(t *testing.T) {
	t.Run("ungrounded answer with an image is blocked", func(t *testing.T) {
		server, _ := newHallucinationDecider([]string{"450 meters"}, false)
		router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardBlock, false, ""))
		plan := guardResponse(t, router, ctx, withContent(hallucinationAssistantResponse(hallucinationAnswer), generatedImage()))
		assertBlockedWith(t, plan, "not supported by its grounding context")
	})
	t.Run("ungrounded answer with an image is annotated", func(t *testing.T) {
		server, _ := newHallucinationDecider([]string{"450 meters"}, false)
		router, ctx := newHallucinationSignalRouter(t, server, groundedGuard(config.ResponseGuardAnnotate, true, ""))
		response := withContent(hallucinationAssistantResponse(hallucinationAnswer), generatedImage())
		assertDelivered(t, ctx, guardResponse(t, router, ctx, response), headers.WarningHallucination)
		if text := semanticAssistantContent(response); !strings.Contains(text, "[Hallucination Warning]") || !strings.Contains(text, "450 meters") {
			t.Fatalf("answer = %s, want the note naming the unsupported span", text)
		}
	})
	for _, onUnscanned := range []string{config.SystemOneUnscannedNoMatch, config.SystemOneUnscannedUnknown} {
		t.Run("jailbreak on_unscanned "+onUnscanned, func(t *testing.T) {
			rule := responseStageRule()
			rule.OnUnscanned = onUnscanned
			router, ctx := newResponseStageRouter(t, newJailbreakDecider(0.95), "", config.ResponseGuardBlock, rule)
			plan := guardResponse(t, router, ctx, withContent(hallucinationAssistantResponse(unsafeAnswer), generatedImage()))
			assertBlockedWith(t, plan, "jailbreak content detected")
		})
	}
}
