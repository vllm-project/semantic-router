package extproc

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// claude56 is a Claude 5.6 backend: it signs thinking and binds each block to
// the one of its own before it, as probes of Claude-Opus-5-6 and
// Claude-Sonnet-5-6 showed. Leaving out the oldest blocks is fine, and so are
// blocks another model signed.
type claude56 struct {
	model string
	after map[string]string // each block it signed, and the one before it
}

func newClaude56(model string) *claude56 { return &claude56{model: model, after: map[string]string{}} }

// thinkingSentTo are the signatures of the thinking in a Messages request.
func thinkingSentTo(t *testing.T, body []byte) []string {
	t.Helper()
	var request struct {
		Messages []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(body, &request), string(body))
	var found []string
	for _, message := range request.Messages {
		var blocks []struct {
			Type      string `json:"type"`
			Signature string `json:"signature"`
		}
		if json.Unmarshal(message.Content, &blocks) != nil {
			continue
		}
		for _, block := range blocks {
			if block.Type == "thinking" {
				found = append(found, block.Signature)
			}
		}
	}
	return found
}

// check is the API's answer to a history, nil when it takes it.
func (backend *claude56) check(t *testing.T, body []byte) error {
	t.Helper()
	last := ""
	for _, signature := range thinkingSentTo(t, body) {
		before, own := backend.after[signature]
		switch {
		case !own:
			continue
		case last != "" && before == "":
			return fmt.Errorf("400 %s was created as the first thinking block after its prompt, but another one now precedes it", signature)
		case last != "" && before != last:
			return fmt.Errorf("400 the thinking block that preceded %s when it was created is missing from this request", signature)
		}
		last = signature
	}
	return nil
}

// thinkingStep is what Claude Code keeps of one step of a session.
type thinkingStep struct {
	user      string // an instruction, or the result of the call before
	call      string // the reply's tool call
	signature string // the reply's thinking
	text      string
}

// claudeCodeHistory is the Messages request Claude Code sends next. Without thinking it
// is the first request of a resumed session.
func claudeCodeHistory(turns []thinkingStep, next string, thinking bool) string {
	var messages []string
	call := ""
	say := func(text string) {
		if call != "" {
			messages = append(messages, `{"role":"user","content":[{"type":"tool_result","tool_use_id":"`+call+`","content":"`+text+`"}]}`)
			return
		}
		messages = append(messages, `{"role":"user","content":"`+text+`"}`)
	}
	for _, turn := range turns {
		say(turn.user)
		messages = append(messages, `{"role":"assistant","content":[`+turn.blocks(thinking)+`]}`)
		call = turn.call
	}
	say(next)
	return `{"model":"vllm-sr/auto","max_tokens":256,"tools":[{"name":"Bash","input_schema":{"type":"object"}}],"messages":[` + strings.Join(messages, ",") + `]}`
}

func (turn thinkingStep) blocks(thinking bool) string {
	var blocks []string
	if thinking && turn.signature != "" {
		blocks = append(blocks, `{"type":"thinking","thinking":"","signature":"`+turn.signature+`"}`)
	}
	if turn.text != "" {
		blocks = append(blocks, `{"type":"text","text":"`+turn.text+`"}`)
	}
	if turn.call != "" {
		blocks = append(blocks, `{"type":"tool_use","id":"`+turn.call+`","name":"Bash","input":{}}`)
	}
	return strings.Join(blocks, ",")
}

// answer sends body to the backend as the Router does and has it reply with
// turn, which the Router remembers. It returns the thinking the backend got.
func (backend *claude56) answer(t *testing.T, router *OpenAIRouter, body string, turn thinkingStep) []string {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(body))
	require.NoError(t, err)
	ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, backend.model)
	ctx.SemanticRequest, ctx.ProtocolEnvelope = &request, envelope
	sent, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	require.NoError(t, backend.check(t, sent), string(sent))

	got := thinkingSentTo(t, sent)
	if turn.signature != "" {
		before := ""
		for _, signature := range got {
			if _, own := backend.after[signature]; own {
				before = signature
			}
		}
		backend.after[turn.signature] = before
	}
	stop := "end_turn"
	if turn.call != "" {
		stop = "tool_use"
	}
	router.handleNonStreamingResponseBody([]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"`+backend.model+`","content":[`+turn.blocks(true)+
		`],"stop_reason":"`+stop+`","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":5}}`), ctx, 0, false)
	return got
}

// Claude Code leaves the thinking out of the first request of a resumed
// session and has it back in the next, before a block the model wrote without
// it. Claude 5.6 refuses that history. It gets the one it saw, whatever the
// first reply was made of, for as long as the session goes on.
func TestThinkingAResumedSessionHadLeftOutStaysOut(t *testing.T) {
	for name, first := range map[string]thinkingStep{
		"thinking and a call": {user: "Go on.", signature: "sig-3", call: "toolu_3"},
		"a call only":         {user: "Go on.", call: "toolu_3"},
		"text only":           {user: "Go on.", text: "Two files are left."},
	} {
		t.Run(name, func(t *testing.T) {
			resetReasoningSigners(t)
			router, claude := &OpenAIRouter{}, newClaude56("claude-sonnet-5-6")
			turns := []thinkingStep{{user: "Fix it.", signature: "sig-1", call: "toolu_1"}, {user: "ok", signature: "sig-2", text: "Fixed."}}
			require.Empty(t, claude.answer(t, router, claudeCodeHistory(nil, "Fix it.", true), turns[0]))
			require.Equal(t, []string{"sig-1"}, claude.answer(t, router, claudeCodeHistory(turns[:1], "ok", true), turns[1]))

			require.Empty(t, claude.answer(t, router, claudeCodeHistory(turns, first.user, false), first), "the first request after the resume")
			turns = append(turns, first)
			own := []string{}
			for index := range 3 {
				if last := turns[len(turns)-1]; last.signature != "" {
					own = append(own, last.signature)
				}
				step := thinkingStep{user: "ok", signature: fmt.Sprintf("sig-%d", 4+index), call: fmt.Sprintf("toolu_%d", 4+index)}
				got := claude.answer(t, router, claudeCodeHistory(turns, step.user, true), step)
				require.ElementsMatch(t, own, got, "only what the model wrote since")
				turns = append(turns, step)
			}
		})
	}
}

// A session that always sends its thinking gets all of it to the model, and a
// client may leave out the oldest blocks.
func TestThinkingInViewComesBack(t *testing.T) {
	resetReasoningSigners(t)
	router, claude := &OpenAIRouter{}, newClaude56("claude-opus-5-6")
	var turns []thinkingStep
	var want []string
	for index := range 5 {
		step := thinkingStep{user: "ok", signature: fmt.Sprintf("sig-%d", index), call: fmt.Sprintf("toolu_%d", index)}
		require.Equal(t, want, claude.answer(t, router, claudeCodeHistory(turns, step.user, true), step))
		turns, want = append(turns, step), append(want, step.signature)
	}
	turns[0].signature, turns[1].signature = "", ""
	require.Equal(t, want[2:], claude.answer(t, router, claudeCodeHistory(turns, "ok", true), thinkingStep{text: "Done."}))
}

// When a block goes missing from between two others, the ones before it go
// too, since the model takes back only an unbroken run.
func TestThinkingBeforeAMissingBlockGoes(t *testing.T) {
	resetReasoningSigners(t)
	router, claude := &OpenAIRouter{}, newClaude56("claude-opus-5-6")
	var turns []thinkingStep
	for index := range 4 {
		step := thinkingStep{user: "ok", signature: fmt.Sprintf("sig-%d", index), call: fmt.Sprintf("toolu_%d", index)}
		claude.answer(t, router, claudeCodeHistory(turns, step.user, true), step)
		turns = append(turns, step)
	}
	turns[1].signature = ""
	require.ErrorContains(t, claude.check(t, []byte(claudeCodeHistory(turns, "ok", true))), "is missing from this request")
	require.Equal(t, []string{"sig-2", "sig-3"}, claude.answer(t, router, claudeCodeHistory(turns, "ok", true), thinkingStep{text: "Done."}))
}

// Two Claude 5.6 models take turns in a session. Neither counts the other's
// thinking, which stays out of earlier turns, and each gets back its own.
func TestEachModelGetsBackItsOwnThinking(t *testing.T) {
	resetReasoningSigners(t)
	router, sonnet, opus := &OpenAIRouter{}, newClaude56("claude-sonnet-5-6"), newClaude56("claude-opus-5-6")
	var turns []thinkingStep
	ask := func(backend *claude56, signature string) []string {
		step := thinkingStep{user: "Next.", signature: signature, text: "Done with " + signature + "."}
		got := backend.answer(t, router, claudeCodeHistory(turns, step.user, true), step)
		turns = append(turns, step)
		return got
	}
	require.Empty(t, ask(sonnet, "sonnet-1"))
	require.Equal(t, []string{"sonnet-1"}, ask(sonnet, "sonnet-2"))
	require.Empty(t, ask(opus, "opus-1"))
	require.Equal(t, []string{"opus-1"}, ask(opus, "opus-2"))
	require.Equal(t, []string{"sonnet-1", "sonnet-2"}, ask(sonnet, "sonnet-3"))
	require.Equal(t, []string{"opus-1", "opus-2"}, ask(opus, "opus-3"))
}

// The record speaks only for what the session knows: blocks from before it
// stay with a block it knows nothing of, and go where the model wrote its
// first block without any in view.
func TestThinkingTheSessionDoesNotKnow(t *testing.T) {
	resetReasoningSigners(t)
	router, claude := &OpenAIRouter{}, newClaude56("claude-opus-5-6")
	turns := []thinkingStep{{user: "Fix it.", signature: "old-1", call: "toolu_1"}, {user: "ok", signature: "old-2", text: "Fixed."}}
	require.Equal(t, []string{"old-1", "old-2"}, claude.answer(t, router, claudeCodeHistory(turns, "Next.", true), thinkingStep{text: "Sure."}))

	step := thinkingStep{user: "Go on.", signature: "sig-1", call: "toolu_2"}
	require.Empty(t, claude.answer(t, router, claudeCodeHistory(turns, step.user, false), step))
	turns = append(turns, step)
	require.Equal(t, []string{"sig-1"}, claude.answer(t, router, claudeCodeHistory(turns, "ok", true), thinkingStep{text: "Done."}))
}

// A backend of another format does not bind its reasoning, so its blocks come
// back as the client sends them.
func TestOnlyAMessagesBackendBindsItsReasoning(t *testing.T) {
	resetReasoningSigners(t)
	router := &OpenAIRouter{}
	ctx := claudeContext(t, llmprotocol.OpenAIResponsesV1, "gpt")
	ctx.TargetFormat = llmprotocol.OpenAIResponsesV1
	ctx.responseGroundingRequest = &llmprotocol.Request{}
	reasoning := func(signature string) llmprotocol.Content {
		return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: signature}
	}
	for _, signature := range []string{"sig-1", "sig-2"} {
		router.recordReasoningSigners(ctx, &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{reasoning(signature)}}}}, "gpt")
	}
	request := llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{reasoning("sig-1"), reasoning("sig-2")}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Next."}}},
	}}
	require.Equal(t, request, router.projectReasoningSigners(ctx, request, "gpt", llmprotocol.OpenAIResponsesV1))
}
