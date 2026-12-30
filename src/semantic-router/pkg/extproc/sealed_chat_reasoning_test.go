package extproc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// newSealedChat is an OpenCode session whose providers refuse what the real ones do.
func newSealedChat(t *testing.T, stream bool, edits ...func(string) string) sealedSession {
	t.Helper()
	saved := routerRefusedReasoning
	routerRefusedReasoning = newSessionMemo("refused-reasoning", sessionMemoLimit, sessionMemoBytes)
	t.Cleanup(func() { routerRefusedReasoning = saved })
	s := sealedSession{newStrictSession(t, matrixHarnesses[2], matrixBackends[1], stream, edits...)}
	s.agent.settings["reasoning_display"] = json.RawMessage(`"summarized"`) // or a Claude shows no words
	return s
}

// replies are the replies the client holds.
func (s sealedSession) replies() (replies []map[string]any) {
	for _, message := range s.agent.history.(*openCodeConversation).messages {
		if message["role"] == "assistant" {
			replies = append(replies, message)
		}
	}
	return replies
}

// piConversation sends what Pi does: reasoning_content only when no
// reasoning_details came with it (openai-completions.js in @earendil-works/pi-ai
// 1.12.0).
type piConversation struct{ *openCodeConversation }

func (c piConversation) keep(reply *agentmatrix.Reply) {
	c.openCodeConversation.keep(reply)
	if last := c.messages[len(c.messages)-1]; last["reasoning_details"] != nil {
		delete(last, "reasoning_content")
	}
}

// A Chat client gets a GPT's reasoning and a Claude's where the operator says so,
// and what it got before from everybody else.
func TestWhoCarriesReasoningOnChat(t *testing.T) {
	off := func(cfg string) string {
		return strings.NewReplacer("sealed_reasoning: [messages, chat]", "sealed_reasoning: [messages]", ", sealed_reasoning: [chat, responses]", "").Replace(cfg)
	}
	for _, model := range []string{"gpt", "claude"} {
		for name, edits := range map[string][]func(string) string{"on": nil, "off": {off}} {
			for _, stream := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s, %s, streamed %t", model, name, stream), func(t *testing.T) {
					s, read := newSealedChat(t, stream, edits...), -1
					if edits == nil {
						read = 0
					}
					last := s.loop(t, model, read)
					require.Equal(t, edits == nil && model == "gpt", gjson.GetBytes(last.Body, "include").Exists())
					if edits != nil {
						require.Zero(t, thoughtsIn(last.Prompt))
					}
					require.Len(t, s.replies(), 3)
					for _, reply := range s.replies() {
						require.Equal(t, edits == nil, reply["reasoning_details"] != nil)
						require.NotEmpty(t, reply["reasoning_content"])
					}
				})
			}
		}
	}
}

// A session goes from model to model and back. Each reads what it thought before, and
// an open model the words of the others, which it demands with every reply.
func TestAChatSessionKeepsEachModelsReasoning(t *testing.T) {
	for _, client := range []string{"OpenCode", "Pi"} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, streamed %t", client, stream), func(t *testing.T) {
				s := newSealedChat(t, stream)
				if client == "Pi" {
					s.agent.history = piConversation{s.agent.history.(*openCodeConversation)}
				}
				s.loop(t, "gpt", 0)
				s.loop(t, "claude", -1)
				open := s.loop(t, "open", -1)
				for _, message := range gjson.GetBytes(open.Body, `messages.#(role=="assistant")#`).Array() {
					require.Regexp(t, `^\D*Thought \d+: the notes come first\.$`, message.Get("reasoning_content").Str, "the words of one thought, once")
				}
				for _, other := range []string{"gpt-chat", "other-gpt", "other-claude"} {
					s.loop(t, other, -1)
				}
				s.loop(t, "gpt", 3)
				s.loop(t, "claude", 3)
			})
		}
	}
}

// Nothing else has to be set for it: a Claude's signature isn't lost on the way, for
// which the operator would have to accept a loss.
func TestASealForChatNeedsNothingElse(t *testing.T) {
	for _, stream := range []bool{true, false} {
		s := newSealedChat(t, stream, replacing(t, "content.file, reasoning.signature,", "content.file,"))
		s.loop(t, "claude", 0)
		s.loop(t, "gpt", 0)
		s.loop(t, "claude", 3)
	}
}

func TestAChatSessionOutlivesItsAccount(t *testing.T) {
	s := newSealedChat(t, true)
	s.loop(t, "gpt", 0)
	s.session.Forget()
	s.loop(t, "gpt", 0, 2)
	call, requests, _ := s.send(t, 0)
	require.Len(t, requests, 1)
	require.Contains(t, call.header.Get("x-vsr-warnings"), "thinking_left_out;blocks=3;remembered")
}

func signed(words, signature string) llmprotocol.Content {
	return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: words, Signature: signature, Reasoning: llmprotocol.ReasoningScopeText}
}

// sealedReply is a Claude's reply, whole or streamed, as a client of another API gets
// it, with what the Router seals of it.
func sealedReply(t *testing.T, reply []llmprotocol.Content, format llmprotocol.WireFormat, stream bool) []byte {
	t.Helper()
	client, router := &RequestContext{SourceFormat: format, clientCarries: true}, newSealedChat(t, true).h.router
	engine, sealer := protocolcodec.NewBuiltinEngine(), router.reasoningSealer(client, llmprotocol.AnthropicMessagesV1, "claude")
	response := llmprotocol.Response{
		Generation: 1, ID: "resp_1", Model: "claude", StopReason: llmprotocol.StopEndTurn, Usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
		Output: []llmprotocol.OutputItem{{ID: "item_1", Role: llmprotocol.RoleAssistant, Content: reply}},
	}
	if !stream {
		sealer.sealResponse(&response)
		wire, err := engine.EncodeResponse(format, response, llmprotocol.Envelope{ResponseReencodeRequired: true})
		require.NoError(t, err)
		require.Empty(t, wire.Diagnostics)
		return wire.Body
	}
	named := llmprotocol.StreamContext{Context: t.Context(), PublicModel: "claude", EncryptReasoning: sealer.sealWords}
	events, _, err := engine.EncodeResponseStreamInDeltas(llmprotocol.AnthropicMessagesV1, response, named, 4)
	require.NoError(t, err)
	translated, err := engine.NewStreamWithMutation(llmprotocol.AnthropicMessagesV1, format, named, clientStreamMutationWithIDs(client, llmprotocol.AnthropicMessagesV1, nil, sealer))
	require.NoError(t, err)
	frames, _, _, err := translated.Push(events)
	require.NoError(t, err)
	last, _, _, err := translated.Finalize(nil)
	require.NoError(t, err)
	return bytes.Join(append(frames, last...), nil)
}

// thoughtfulReplies are replies with thoughts in every place.
func thoughtfulReplies() map[string][]llmprotocol.Content {
	said := func(text string) llmprotocol.Content {
		return llmprotocol.Content{Kind: llmprotocol.ContentText, Text: text}
	}
	call := func(id string) llmprotocol.Content {
		return llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: id, Name: "run", Arguments: "{}"}}
	}
	one, two, three := signed("First.", "s1="), signed("", "s2="), signed("Ünd: <b> & \"c\"\n", "s3=")
	redacted := llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: "d1=", Reasoning: llmprotocol.ReasoningScopeRedacted}
	return map[string][]llmprotocol.Content{
		"before everything":       {one, said("I look."), call("c1")},
		"alone":                   {one},
		"before a call":           {one, call("c1"), call("c2")},
		"around the text":         {one, said("Grüße."), two, said("I look."), three, call("c1")},
		"two in a row":            {one, two, said("I look."), three},
		"between the calls":       {said("I look."), one, call("c1"), two, call("c2")},
		"after everything":        {said("I look."), call("c1"), one},
		"before and after a call": {one, call("c1"), two, three},
		"with a redacted one":     {redacted, one, said("I look."), redacted, call("c1")},
	}
}

func thoughtIn(contents []llmprotocol.Content) (words string) {
	for _, content := range contents {
		if content.Kind == llmprotocol.ContentReasoning {
			words += content.Text
		}
	}
	return words
}

// A Chat message has a reply's text, its calls and its reasoning in a place each. The
// model gets them back in the order it wrote them, which its provider checks.
func TestThoughtsGoBackWhereTheyStood(t *testing.T) {
	for name, reply := range thoughtfulReplies() {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, streamed %t", name, stream), func(t *testing.T) {
				message := agentmatrix.Encode(agentmatrix.ReadChat(sealedReply(t, reply, llmprotocol.OpenAIChatV1, stream), stream).Native[0])
				for index, entry := range gjson.Get(message, "reasoning_details.#.index").Array() {
					require.EqualValues(t, index, entry.Int(), "a client may take two entries with one index for one")
				}
				returned := `{"model":"m","messages":[{"role":"user","content":"Go on."},` + message + `,{"role":"user","content":"And?"}]}`
				request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, []byte(returned))
				require.NoError(t, err)
				untouched := agentmatrix.Encode(request.Messages)
				opened := openSealedReasoning(request, "claude", llmprotocol.AnthropicMessagesV1)
				require.Equal(t, agentmatrix.Encode(reply), agentmatrix.Encode(opened.Messages[1].Content))
				require.Greater(t, opened.Generation, request.Generation)

				words := thoughtIn(reply)
				for model, target := range map[string]llmprotocol.WireFormat{"another": llmprotocol.AnthropicMessagesV1, "claude": llmprotocol.OpenAIChatV1} {
					other := openSealedReasoning(request, model, target).Messages[1].Content
					require.Equal(t, words, other[0].Text)
					require.Empty(t, other[0].Signature)
					for _, content := range other[1:] {
						require.NotEqual(t, llmprotocol.ContentReasoning, content.Kind)
					}
				}
				require.Equal(t, untouched, agentmatrix.Encode(request.Messages), "the client's request changed")
			})
		}
	}
}

// A client may shorten a text it returns. No thought gets lost over that, and none
// comes to stand behind the call it led to.
func TestThoughtsKeepTheirOrderInAChangedReply(t *testing.T) {
	said := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: "Grü"}
	call := llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "c1", Name: "run", Arguments: "{}"}}
	order := func(contents []llmprotocol.Content) (order string) {
		for _, content := range contents {
			order += map[llmprotocol.ContentKind]string{llmprotocol.ContentReasoning: "R", llmprotocol.ContentText: "T", llmprotocol.ContentToolCall: "C"}[content.Kind]
		}
		return order
	}
	place := func(text, calls int) []sealedThought {
		return []sealedThought{{Text: text, Calls: calls, Signature: "s"}}
	}
	marked := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: "Yes. No.", Cache: &llmprotocol.CacheDirective{}}
	parts := placeThoughts(place(5, 0), []llmprotocol.Content{marked}, llmprotocol.AnthropicMessagesV1)
	require.Equal(t, "TRT", order(parts))
	require.Nil(t, parts[0].Cache)
	require.NotNil(t, parts[2].Cache, "a mark stays at the end of its text")
	for name, tc := range map[string]struct {
		thoughts []sealedThought
		contents []llmprotocol.Content
		want     string
	}{
		"the text ends before it": {place(9, 0), []llmprotocol.Content{said, call}, "TRC"},
		"inside a character":      {place(3, 0), []llmprotocol.Content{said, call}, "TRC"},
		"no text is left":         {place(9, 0), []llmprotocol.Content{call}, "RC"},
		"a call is gone":          {place(4, 2), []llmprotocol.Content{said, call}, "TCR"},
	} {
		require.Equal(t, tc.want, order(placeThoughts(tc.thoughts, tc.contents, llmprotocol.AnthropicMessagesV1)), name)
	}
}

func TestAChangedThoughtIsLeftOut(t *testing.T) {
	seal := sealThought(sealedThought{Text: 3, Words: "Hm.", Signature: "s1="}, "claude")
	thought, own := openThought(seal, "claude")
	require.True(t, own)
	require.Equal(t, &sealedThought{Text: 3, Words: "Hm.", Signature: "s1="}, thought)
	thought, own = openThought(seal, "another")
	require.False(t, own)
	require.Equal(t, "Hm.", thought.Words)
	for at := range seal {
		for _, changed := range []string{seal[:at], seal[:at] + "~" + seal[at+1:]} {
			_, own := openThought(changed, "claude")
			require.False(t, own, changed)
			require.Empty(t, reasoningSignature(sealedDetail(changed)))
		}
	}
	require.Equal(t, "s1=", reasoningSignature(sealedDetail(seal)), "the record of who signed knows the block by its own signature")
	contents := openReasoningDetails([]llmprotocol.Content{sealedDetail(seal[:len(seal)-1]), {Kind: llmprotocol.ContentText, Text: "Yes."}}, "claude", llmprotocol.AnthropicMessagesV1)
	require.Equal(t, []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Yes."}}, contents)
}

func sealedDetail(seal string) llmprotocol.Content {
	return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: &llmprotocol.ReasoningDetail{
		Type:   llmprotocol.ReasoningDetailEncrypted,
		Format: llmprotocol.OptionalString{Present: true, Value: llmprotocol.ReasoningFormatSealed},
		Data:   llmprotocol.OptionalString{Present: true, Value: seal},
	}}
}

// A client doesn't have to carry more than 1 MB of one reply. The rest goes without its
// signature, in a stream and in one piece.
func TestAChatReplyIsSealedAsFarAsItFits(t *testing.T) {
	long := strings.Repeat("s", 700<<10)
	sealer := &reasoningSealer{model: "claude", format: llmprotocol.ReasoningFormatSealed}
	require.Len(t, sealer.sealDetail(signed("One.", long)), 2)
	for _, signature := range []string{long, "s"} {
		require.Equal(t, []llmprotocol.Content{signed("Two.", "")}, sealer.sealDetail(signed("Two.", signature)), "nothing after a gap")
	}
	event := &llmprotocol.Event{Type: llmprotocol.EventReasoningDelta, Content: &llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: "s"}}
	require.False(t, sealer.sealEvent(event, false))
	require.Equal(t, llmprotocol.Content{Kind: llmprotocol.ContentReasoning}, *event.Content)
}

func TestAGPTsItemComesBackAsItWas(t *testing.T) {
	item := encryptedItem("rs_1", "gAAA=.b")
	pieces := (&reasoningSealer{model: "sol", format: llmprotocol.ReasoningFormatSealed}).sealDetail(item)
	require.Equal(t, []llmprotocol.Content{encryptedItem("", "gAAA=.b")}, openReasoningDetails(pieces, "sol", llmprotocol.OpenAIResponsesV1))
	require.Empty(t, openReasoningDetails(pieces, "astra", llmprotocol.OpenAIResponsesV1), "it showed no words")
}

// A client gets a seal only of what its own API has no place for.
func TestAClientOfTheModelsOwnAPIGetsNoSeal(t *testing.T) {
	router := newSealedChat(t, true, replacing(t, "sealed_reasoning: [messages, chat]", "sealed_reasoning: [messages, chat, responses]")).h.router
	messages, chat, responses := llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1
	for client, sealed := range map[llmprotocol.WireFormat]map[llmprotocol.WireFormat]bool{
		messages:  {messages: false, chat: false, responses: true}, // an open model's thinking is a block as it is
		chat:      {messages: true, chat: false, responses: true},
		responses: {messages: true, chat: true, responses: false},
	} {
		for backend, want := range sealed {
			got := router.reasoningSealer(&RequestContext{SourceFormat: client, clientCarries: true}, backend, "gpt")
			require.Equal(t, want, got != nil, "%s on %s", client, backend)
		}
	}
}

// Anthropic refuses a run of thinking blocks that lacks one. So a redacted block is
// sealed as well, in a stream with its start, and comes back as what it was.
func TestARedactedBlockIsSealed(t *testing.T) {
	redacted := llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: "data", Reasoning: llmprotocol.ReasoningScopeRedacted}
	pieces := (&reasoningSealer{model: "claude", format: llmprotocol.ReasoningFormatSealed}).sealDetail(redacted)
	start := &llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, Content: &redacted}
	require.False(t, (&reasoningSealer{model: "claude", format: llmprotocol.ReasoningFormatSealed}).sealEvent(start, false))
	require.Equal(t, []llmprotocol.Content{*start.Content}, pieces)
	require.Equal(t, []llmprotocol.Content{redacted}, openReasoningDetails(pieces, "claude", llmprotocol.AnthropicMessagesV1))
	require.Empty(t, openReasoningDetails(pieces, "gpt", llmprotocol.OpenAIResponsesV1))

	kept := &semanticResponseStreamState{items: map[int]*semanticStreamItem{}}
	kept.observe([]llmprotocol.Event{*start, {Type: llmprotocol.EventOutputItemCompleted}, {Type: llmprotocol.EventResponseCompleted}})
	response, err := kept.response()
	require.NoError(t, err)
	require.Equal(t, pieces, response.Output[0].Content, "what the Router keeps of the stream")
}

// The Router's own rounds of several models can't carry a provider's typed reasoning
// and refuse a conversation that has some. A seal is none.
func TestASealIsNoReasonToRefuseAConversation(t *testing.T) {
	seal := sealedDetail(sealThought(sealedThought{Signature: "s"}, "claude"))
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{seal}}}}
	require.False(t, carriesReasoningContinuity(request, &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{seal}}}}))
	seal.ReasoningDetail.Format.Value = "anthropic-claude-v1"
	require.True(t, carriesReasoningContinuity(request, nil))
}
